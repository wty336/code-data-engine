"""Stage 3D：多语言流式评测去污（N-gram 倒排 + 语义余弦双信号）。

为什么要流式
------------
语料是 224 万条、向量 224 万 × 384。若构造 ``sample_vecs @ bench_vecs.T``，
矩阵是 224 万 × 1833 ≈ 41 亿个 float32 ≈ 15 GB —— 规范明确禁止。
这里按**分片 → 分块**推进：每个分块只与 1833 条评测向量做乘法
（4096 × 1833 ≈ 750 万 float ≈ 29 MB），峰值内存与语料规模无关。

两条信号
--------
1. **N-gram 精确命中**：评测题的 prompt + canonical solution 切成词级 10-gram，
   建倒排表；文档只要命中任一 10-gram 即视为「可能记忆了题目」。
2. **语义余弦**：评测向量与文档向量的最大余弦 ≥ 阈值。抓的是改写过的版本
   （换变量名、换写法），这是纯 N-gram 抓不到的。

``mode`` 决定两者如何组合：

* ``any``（默认）：任一信号命中即判为污染 —— 召回优先；
* ``both``：两个信号都命中才判 —— 精度优先，报告里用阈值敏感性表对照两者。

评测集
------
`data/benchmarks/*.jsonl`，每行 ``{problem_id, source, lang, prompt, canonical_solution}``：

| 文件 | 条数 | 语言 |
| :--- | ---: | :--- |
| `humaneval_plus.jsonl` | 164 | python |
| `mbpp_plus.jsonl` | 378 | python |
| `livecodebench.jsonl` | 175 | python |
| `humaneval_js.jsonl` / `humaneval_cpp.jsonl` | 161 / 161 | javascript / cpp |
| `mbpp_js.jsonl` / `mbpp_cpp.jsonl` | 397 / 397 | javascript / cpp |

（MultiPL-E 的 js/cpp 版本与 HumanEval/MBPP 同源，只是目标语言不同。）
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from src.scale.ray_embed_score import (
    EMBEDDING_DIM,
    plan_shard_units,
    truncate_for_embedding,
)
from src.scale.semdedup_faiss import normalise_rows
from src.scale.sharded_io import iter_parquet_batches, peak_rss_mb, shard_paths

#: 词级 n-gram 长度。10 是「一句话的实参级片段」，再短会把通用写法误判。
DEFAULT_NGRAM = 10

#: 语义阈值敏感性档位（报告用表格呈现）。
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.80, 0.85, 0.90)

#: 主判定阈值（规范 §3.5 写的 0.85）。
DEFAULT_SEMANTIC_THRESHOLD = 0.85

#: 每个分块的行数；4096 × 1833 ≈ 29 MB 的相似度矩阵，与语料规模无关。
DEFAULT_CHUNK_ROWS = 4096

#: 审计样例条数。
DEFAULT_TOP_K = 20

DECONTAM_MODES = ("any", "both")

DECONTAM_MANIFEST_NAME = "decontam_manifest.json"


@dataclass(frozen=True)
class BenchProblem:
    """One evaluation problem, normalised into a single searchable text."""

    problem_id: str
    source: str
    lang: str
    prompt: str
    canonical_solution: str = ""

    @property
    def text(self) -> str:
        """Prompt plus reference solution: both are memorisation targets."""
        return f"{self.prompt}\n{self.canonical_solution}".strip()


def load_benchmarks(bench_dir: Path, *, langs: Sequence[str] | None = None) -> list[BenchProblem]:
    """Load every ``*.jsonl`` under ``bench_dir`` (deterministic file order)."""
    directory = Path(bench_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory} 不存在（题库应在 data/benchmarks/）")
    wanted = set(langs) if langs else None
    problems: list[BenchProblem] = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                lang = str(row.get("lang") or "")
                if wanted is not None and lang not in wanted:
                    continue
                problems.append(
                    BenchProblem(
                        problem_id=str(row.get("problem_id") or ""),
                        source=str(row.get("source") or path.stem),
                        lang=lang,
                        prompt=str(row.get("prompt") or ""),
                        canonical_solution=str(row.get("canonical_solution") or ""),
                    )
                )
    if not problems:
        raise ValueError(f"{directory} 下没有可用的评测题（或语言过滤后为空）")
    return problems


_WORD_RE = re.compile(r"[a-z0-9_]+")


def ngram_signature(text: str, n: int = DEFAULT_NGRAM) -> set[tuple[str, ...]]:
    """Return the word-level n-grams of ``text`` (lowercased, punctuation dropped)."""
    words = _WORD_RE.findall(text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[index : index + n]) for index in range(len(words) - n + 1)}


def build_ngram_index(
    problems: Sequence[BenchProblem], *, n: int = DEFAULT_NGRAM
) -> dict[tuple[str, ...], set[int]]:
    """Inverted index: n-gram → set of problem positions."""
    index: dict[tuple[str, ...], set[int]] = {}
    for position, problem in enumerate(problems):
        for gram in ngram_signature(problem.text, n=n):
            index.setdefault(gram, set()).add(position)
    return index


def embed_benchmarks(
    problems: Sequence[BenchProblem],
    encoder: Any,
    *,
    batch_size: int = 64,
    max_chars: int = 2048,
) -> np.ndarray:
    """Encode every problem into unit-norm vectors (``(len(problems), dim)``)."""
    texts = [truncate_for_embedding(problem.text, max_chars=max_chars) for problem in problems]
    chunks: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        block = encoder.encode(texts[start : start + batch_size])
        chunks.append(np.asarray(block, dtype=np.float32))
    matrix = np.vstack(chunks) if chunks else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    return normalise_rows(matrix).astype(np.float32, copy=False)


@dataclass
class DecontamConfig:
    """How strict the streaming decontamination is."""

    ngram_n: int = DEFAULT_NGRAM
    semantic_threshold: float = DEFAULT_SEMANTIC_THRESHOLD
    mode: str = "any"
    chunk_rows: int = DEFAULT_CHUNK_ROWS
    top_k: int = DEFAULT_TOP_K
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    max_chars: int = 2048

    def validate(self) -> None:
        """Reject values that would silently disable a signal."""
        if self.mode not in DECONTAM_MODES:
            raise ValueError(f"mode 必须是 {DECONTAM_MODES}，收到 {self.mode!r}")
        if not 0.0 < self.semantic_threshold <= 1.0:
            raise ValueError("semantic_threshold 必须在 (0, 1]")
        if self.ngram_n < 1:
            raise ValueError("ngram_n 必须 ≥ 1")
        if self.chunk_rows < 1:
            raise ValueError("chunk_rows 必须 ≥ 1")
        if any(not 0.0 < value <= 1.0 for value in self.thresholds):
            raise ValueError("thresholds 里的每个值都必须在 (0, 1]")


@dataclass
class DecontamResult:
    """Streaming decontamination numbers, plus audit samples."""

    documents: int = 0
    removed: int = 0
    ngram_hits: int = 0
    semantic_hits: int = 0
    by_lang: dict[str, int] = field(default_factory=dict)
    removed_by_lang: dict[str, int] = field(default_factory=dict)
    removed_by_source: dict[str, int] = field(default_factory=dict)
    threshold_table: dict[str, int] = field(default_factory=dict)
    samples: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    peak_rss_mb: float | None = None
    removed_path: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    problems: int = 0
    #: 在对应向量分片里找不到的文档数（下标对齐失败的证据）。
    missing_vectors: int = 0

    @property
    def retention(self) -> float:
        """Fraction of scanned documents that survived."""
        return round(1.0 - self.removed / self.documents, 6) if self.documents else 1.0

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for report 03."""
        return {
            "stage": "stage3d_decontam",
            "documents": self.documents,
            "removed": self.removed,
            "retention": self.retention,
            "removal_rate": round(self.removed / self.documents, 6) if self.documents else 0.0,
            "ngram_hits": self.ngram_hits,
            "semantic_hits": self.semantic_hits,
            "by_lang": self.by_lang,
            "removed_by_lang": self.removed_by_lang,
            "removed_by_source": self.removed_by_source,
            "threshold_table": self.threshold_table,
            "problems": self.problems,
            "missing_vectors": self.missing_vectors,
            "samples": self.samples,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "docs_per_sec": round(self.documents / self.elapsed_sec, 2) if self.elapsed_sec else None,
            "peak_rss_mb": self.peak_rss_mb,
            "removed_path": self.removed_path,
            "config": self.config,
        }


def _read_embedding_shard(path: Path, dim: int) -> tuple[list[str], np.ndarray]:
    """Read one embedding shard into ``(doc_ids, (rows, dim))``."""
    # 列名是 `embedding`（3A 的 EMBEDDING_ARROW_SCHEMA），dtype 是 float16（省一半磁盘）：
    # 读回后必须先 cast 到 float32 再做点积，否则 4096×1833 的矩阵乘法会走半精度累加。
    table = pq.read_table(path, columns=["doc_id", "embedding"])
    ids = [str(value) for value in table.column("doc_id").to_pylist()]
    vectors = table.column("embedding").combine_chunks()
    if len(ids) == 0:
        return ids, np.zeros((0, dim), dtype=np.float32)
    matrix = (
        vectors.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(len(ids), dim)
    )
    return ids, normalise_rows(matrix).astype(np.float32, copy=False)


def _removed_writer(path: Path | None) -> Any:
    """Open a streaming JSONL writer that commits atomically (tmp → fsync → replace)."""
    if path is None:
        return None
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    handle = target.with_name(target.name + ".tmp").open("w", encoding="utf-8", newline="\n")
    return handle, target


def scan_decontamination(
    corpus_dir: Path,
    emb_dir: Path,
    *,
    problems: Sequence[BenchProblem],
    bench_vectors: np.ndarray,
    config: DecontamConfig | None = None,
    removed_path: Path | None = None,
    limit_docs: int | None = None,
    progress: Any = None,
    allow_partial: bool = False,
) -> DecontamResult:
    """Stream every corpus shard and flag documents that leak benchmark problems.

    ``corpus_dir`` 与 ``emb_dir`` 必须是 1:1 映射的同索引分片（3A 的产物就是）。
    ``removed_path`` 给出时，逐条流式写 ``{doc_id, problem_id, mode, cosine, ngram}``。
    ``corpus_dir`` 与 ``emb_dir`` **必须同索引、同顺序**（3A 对 L2 的产物即是）。
    若语料被过滤过（例如 3B 的 ``scored/`` 行数变少），同一分片里的行序与向量不再对应，
    按下标对齐会静默错配 —— 因此默认在缺失率超过 1% 时**直接报错**，而不是默默跳过。
    确实需要部分对齐时传 ``allow_partial=True``（结果里会记录缺失条数）。
    """
    config = config or DecontamConfig()
    config.validate()
    corpus_dir = Path(corpus_dir)
    emb_dir = Path(emb_dir)
    units = plan_shard_units(corpus_dir)
    if not units:
        raise FileNotFoundError(f"{corpus_dir} 下没有已提交分片")
    if bench_vectors.shape[0] != len(problems):
        raise ValueError(
            f"bench_vectors({bench_vectors.shape[0]}) 与题目数({len(problems)}) 不一致"
        )
    index = build_ngram_index(problems, n=config.ngram_n)
    thresholds = tuple(sorted(set(config.thresholds) | {config.semantic_threshold}))
    result = DecontamResult(
        problems=len(problems),
        config={
            "ngram_n": config.ngram_n,
            "semantic_threshold": config.semantic_threshold,
            "mode": config.mode,
            "chunk_rows": config.chunk_rows,
            "thresholds": list(thresholds),
        },
    )
    writer = _removed_writer(removed_path)
    handle = writer[0] if writer else None
    started = time.perf_counter()
    semantic_counts = {f"{value:.2f}": 0 for value in thresholds}
    missing_vectors = 0
    try:
        stop = False
        for unit in units:
            if stop:
                break
            emb_path, _, _ = shard_paths(emb_dir, unit.output_index)
            if not emb_path.is_file():
                raise FileNotFoundError(
                    f"缺少与 {corpus_dir.name} 分片 {unit.output_index} 对应的向量分片：{emb_path}"
                )
            ids, vectors = _read_embedding_shard(emb_path, EMBEDDING_DIM)
            position_of = {doc_id: position for position, doc_id in enumerate(ids)}
            for batch in iter_parquet_batches(unit.path, batch_size=config.chunk_rows):
                if limit_docs is not None and result.documents >= limit_docs:
                    stop = True
                    break
                texts = [truncate_for_embedding(str(row.get("content") or ""), max_chars=config.max_chars) for row in batch]
                doc_ids = [str(row.get("doc_id") or "") for row in batch]
                langs = [str(row.get("lang") or "") for row in batch]
                result.documents += len(batch)
                for lang in langs:
                    result.by_lang[lang] = result.by_lang.get(lang, 0) + 1

                # N-gram 侧：逐文档求命中集合
                gram_hits: list[set[int]] = []
                for text in texts:
                    hits: set[int] = set()
                    for gram in ngram_signature(text, n=config.ngram_n):
                        hits |= index.get(gram, set())
                    gram_hits.append(hits)

                # 语义侧：只与本分块的向量做乘法（(chunk, 1833)，与语料规模无关）
                rows = np.array(
                    [position_of.get(doc_id, -1) for doc_id in doc_ids], dtype=np.int64
                )
                usable = rows >= 0
                missing_vectors += int((~usable).sum())
                if usable.any():
                    cosines = vectors[rows[usable]] @ bench_vectors.T
                    best = cosines.max(axis=1)
                    best_problem = cosines.argmax(axis=1)
                else:
                    best = np.zeros(0, dtype=np.float32)
                    best_problem = np.zeros(0, dtype=np.int64)
                best_by_row = np.full(len(batch), -np.inf, dtype=np.float32)
                problem_by_row = np.full(len(batch), -1, dtype=np.int64)
                best_by_row[usable] = best
                problem_by_row[usable] = best_problem

                for offset, cosine in enumerate(best_by_row):
                    if math.isfinite(float(cosine)):
                        for value in thresholds:
                            if cosine >= value:
                                semantic_counts[f"{value:.2f}"] += 1

                # 判定
                usable_offsets = np.flatnonzero(usable)
                for offset in usable_offsets:
                    cosine = float(best_by_row[offset])
                    hit_problems = gram_hits[offset]
                    semantic_hit = cosine >= config.semantic_threshold
                    ngram_hit = bool(hit_problems)
                    if ngram_hit:
                        result.ngram_hits += 1
                    if semantic_hit:
                        result.semantic_hits += 1
                    if config.mode == "both":
                        contaminated = semantic_hit and ngram_hit
                    else:
                        contaminated = semantic_hit or ngram_hit
                    if not contaminated:
                        continue
                    # 归因到"最有代表性"的那道题：语义 argmax 有效就用它；
                    # 否则（仅 n-gram 命中）取命中集合里最小的题号，保证结果确定。
                    chosen = int(problem_by_row[offset])
                    if chosen < 0:
                        chosen = min(hit_problems)
                    problem = problems[chosen]
                    lang = langs[offset]
                    result.removed += 1
                    result.removed_by_lang[lang] = result.removed_by_lang.get(lang, 0) + 1
                    result.removed_by_source[problem.source] = (
                        result.removed_by_source.get(problem.source, 0) + 1
                    )
                    record = {
                        "doc_id": doc_ids[offset],
                        "problem_id": problem.problem_id,
                        "source": problem.source,
                        "mode": config.mode,
                        "cosine": round(cosine, 6),
                        "ngram_hit": ngram_hit,
                    }
                    if handle is not None:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    if len(result.samples) < config.top_k:
                        result.samples.append(record)
                    elif cosine > float(result.samples[-1]["cosine"]):
                        result.samples[-1] = record
                        result.samples.sort(key=lambda item: float(item["cosine"]), reverse=True)
            if progress is not None:
                progress(unit.output_index, result.documents, result.removed)
    finally:
        if handle is not None:
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            target = writer[1]
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(target.with_name(target.name + ".tmp"), target)

    if result.documents and missing_vectors and not allow_partial:
        ratio = missing_vectors / result.documents
        if ratio > 0.01:
            raise ValueError(
                f"{missing_vectors:,}/{result.documents:,} ({ratio:.1%}) 文档在向量分片里找不到："
                "corpus_dir 与 emb_dir 不是同索引同顺序（emb 必须对**同一份**语料编码）。"
                "若确认只是子集，请传 allow_partial=True。"
            )
    result.missing_vectors = missing_vectors
    result.threshold_table = dict(sorted(semantic_counts.items()))
    result.elapsed_sec = time.perf_counter() - started
    result.peak_rss_mb = peak_rss_mb()
    if removed_path is not None:
        result.removed_path = str(removed_path)
    return result


def build_parser() -> Any:
    """Return the standalone 3D CLI parser."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 3D：流式评测去污（N-gram 倒排 + 语义余弦，绝不构造全量矩阵）"
    )
    parser.add_argument("--corpus-dir", type=Path, required=True, help="洁净语料分片目录")
    parser.add_argument("--emb-dir", type=Path, required=True, help="与之 1:1 对应的向量目录")
    parser.add_argument("--bench-dir", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--langs", default="python,javascript,cpp")
    parser.add_argument("--mode", choices=DECONTAM_MODES, default="any")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SEMANTIC_THRESHOLD)
    parser.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    parser.add_argument("--limit-docs", type=int, default=None, help="冒烟用行数上限")
    parser.add_argument("--removed-out", type=Path, default=None, help="命中文档 JSONL")
    parser.add_argument("--out", type=Path, required=True, help="结果 JSON")
    parser.add_argument("--embed-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--embed-device", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run 3D from the command line."""
    import json

    from src.scale.ray_embed_score import SentenceTransformerEncoder

    args = build_parser().parse_args(argv)
    langs = [item.strip() for item in args.langs.split(",") if item.strip()]
    problems = load_benchmarks(args.bench_dir, langs=langs)
    encoder = SentenceTransformerEncoder(args.embed_model, device=args.embed_device)
    bench_vectors = embed_benchmarks(problems, encoder)
    result = scan_decontamination(
        args.corpus_dir,
        args.emb_dir,
        problems=problems,
        bench_vectors=bench_vectors,
        config=DecontamConfig(
            ngram_n=args.ngram,
            semantic_threshold=args.threshold,
            mode=args.mode,
            chunk_rows=args.chunk_rows,
            top_k=args.top_k,
        ),
        removed_path=args.removed_out,
        limit_docs=args.limit_docs,
        progress=lambda shard, docs, removed: print(
            f"[3D] shard {shard}: docs={docs:,} removed={removed:,}", flush=True
        ),
    )
    payload = result.summary()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("documents", "removed", "retention",
                                              "ngram_hits", "semantic_hits", "threshold_table")},
                     ensure_ascii=False))
    return 0


__all__ = [
    "DECONTAM_MODES",
    "DEFAULT_NGRAM",
    "DEFAULT_SEMANTIC_THRESHOLD",
    "DEFAULT_THRESHOLDS",
    "BenchProblem",
    "DecontamConfig",
    "DecontamResult",
    "build_ngram_index",
    "embed_benchmarks",
    "load_benchmarks",
    "ngram_signature",
    "scan_decontamination",
]


if __name__ == "__main__":
    raise SystemExit(main())
