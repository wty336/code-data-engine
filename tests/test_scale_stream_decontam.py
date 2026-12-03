"""Stage 3D 流式去污的单测（M3）。

刻意不加载真模型、不连网络：编码器用确定性假编码器，题库用内联的 3 条问题。
真正要锁住的是四条性质：
1. N-gram 命中与语义命中是**两条独立信号**，`any` / `both` 两种组合都要正确；
2. 阈值敏感性表单调（阈值越高，命中越少）；
3. 审计样例按余弦降序；
4. `removed.jsonl` 走 tmp → replace，崩在中间不会留下半个文件。
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.scale.ray_embed_score import EMBEDDING_ARROW_SCHEMA, EMBEDDING_DIM
from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA, hash_content
from src.scale.sharded_io import commit_shard
from src.scale.stream_decontam import (
    BenchProblem,
    DecontamConfig,
    build_ngram_index,
    embed_benchmarks,
    load_benchmarks,
    ngram_signature,
    scan_decontamination,
)


class HashEncoder:
    """Deterministic fake encoder: same text → same unit vector."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def encode(self, texts):
        rows = []
        for text in texts:
            rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
            vector = rng.standard_normal(self.dim).astype(np.float32)
            rows.append(vector / np.linalg.norm(vector))
        return np.vstack(rows)


PROBLEM_TEXT = (
    "def count_pairs(nums, target):\n"
    "    seen = {}\n"
    "    total = 0\n"
    "    for value in nums:\n"
    "        total += seen.get(target - value, 0)\n"
    "        seen[value] = seen.get(value, 0) + 1\n"
    "    return total\n"
)


def _problem() -> BenchProblem:
    return BenchProblem(
        problem_id="he_1",
        source="humaneval_plus",
        lang="python",
        prompt="def count_pairs(nums, target):\n",
        canonical_solution=PROBLEM_TEXT,
    )


def _corpus_row(index: int, content: str, *, lang: str = "python") -> dict:
    return {
        "doc_id": f"{lang}_00000_{index:06d}",
        "lang": lang,
        "content": content,
        "repo_name": "acme/r",
        "repo_path": f"src/m{index}.py",
        "license": "mit",
        "size_bytes": len(content.encode()),
        "content_sha256": hash_content(content),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def _write_corpus(root: Path, shards: list[list[dict]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for index, rows in enumerate(shards):
        commit_shard(root, index, rows, schema=CODE_FILE_RECORD_ARROW_SCHEMA)


def _write_embeddings(root: Path, shards: list[list[dict]], vectors: list[np.ndarray]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    position = 0
    for index, rows in enumerate(shards):
        records = []
        for row in rows:
            records.append(
                {
                    "doc_id": row["doc_id"],
                    "lang": row["lang"],
                    "embedding": vectors[position].astype(np.float16),
                    "quality_score": float("nan"),
                }
            )
            position += 1
        commit_shard(root, index, records, schema=EMBEDDING_ARROW_SCHEMA)


def _encode(texts: list[str]) -> np.ndarray:
    return HashEncoder().encode(texts)


def test_load_benchmarks_reads_jsonl_and_filters_languages(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    bench.mkdir()
    rows = [
        {"problem_id": "a", "source": "he", "lang": "python", "prompt": "p", "canonical_solution": "c"},
        {"problem_id": "b", "source": "mpl", "lang": "cpp", "prompt": "p2", "canonical_solution": "c2"},
    ]
    (bench / "x.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    assert [p.problem_id for p in load_benchmarks(bench)] == ["a", "b"]
    assert [p.problem_id for p in load_benchmarks(bench, langs=["cpp"])] == ["b"]
    with pytest.raises(ValueError):
        load_benchmarks(bench, langs=["rust"])


def test_ngram_signature_requires_enough_words() -> None:
    assert ngram_signature("too short", n=10) == set()
    grams = ngram_signature(" ".join(f"w{i}" for i in range(12)), n=10)
    assert len(grams) == 3


def test_build_ngram_index_maps_gram_to_problem_positions() -> None:
    problems = [_problem()]
    index = build_ngram_index(problems)
    assert index, "10-gram 索引不应为空"
    assert all(positions == {0} for positions in index.values())


def _scan(tmp_path: Path, contents: list[str], *, mode: str, vectors=None):
    problems = [_problem()]
    bench_vectors = embed_benchmarks(problems, HashEncoder())
    rows = [[_corpus_row(index, text)] for index, text in enumerate(contents)]
    _write_corpus(tmp_path / "corpus", rows)
    vectors = vectors if vectors is not None else _encode(contents)
    _write_embeddings(tmp_path / "emb", rows, list(vectors))
    return scan_decontamination(
        tmp_path / "corpus",
        tmp_path / "emb",
        problems=problems,
        bench_vectors=bench_vectors,
        config=DecontamConfig(mode=mode, chunk_rows=8),
        removed_path=tmp_path / "removed.jsonl",
    )


def test_ngram_hit_alone_removes_in_any_mode(tmp_path: Path) -> None:
    """拷贝了题目正文的文档，即使向量不相似，也要被 N-gram 抓到。"""
    unrelated_vector = _encode(["unrelated text"])
    result = _scan(
        tmp_path,
        [PROBLEM_TEXT],
        mode="any",
        vectors=np.vstack([unrelated_vector, _encode([PROBLEM_TEXT])])[:1],
    )
    assert result.ngram_hits == 1
    assert result.removed == 1
    assert result.samples[0]["ngram_hit"] is True


def test_semantic_hit_alone_removes_in_any_mode(tmp_path: Path) -> None:
    """语义命中但无 N-gram 重叠：any 模式应删除，both 模式应保留。"""
    bench_vectors = embed_benchmarks([_problem()], HashEncoder())
    result = _scan(tmp_path, ["totally different code body"], mode="any", vectors=bench_vectors.copy())
    assert result.semantic_hits == 1
    assert result.removed == 1

    both = _scan(tmp_path / "both", ["totally different code body"], mode="both", vectors=bench_vectors.copy())
    assert both.semantic_hits == 1
    assert both.removed == 0, "both 模式要求两个信号同时命中"


def test_threshold_table_is_monotone(tmp_path: Path) -> None:
    result = _scan(tmp_path, ["unrelated"], mode="any")
    table = result.threshold_table
    assert list(table) == ["0.80", "0.85", "0.90"]
    assert table["0.80"] >= table["0.85"] >= table["0.90"]


def test_removed_jsonl_is_written_atomically(tmp_path: Path) -> None:
    result = _scan(tmp_path, [PROBLEM_TEXT], mode="any")
    target = Path(result.removed_path)
    assert target.is_file()
    assert not target.with_name(target.name + ".tmp").exists()
    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == result.removed == 1
    assert set(rows[0]) == {"doc_id", "problem_id", "source", "mode", "cosine", "ngram_hit"}


def test_config_rejects_bad_mode() -> None:
    with pytest.raises(ValueError):
        DecontamConfig(mode="or").validate()


def test_mismatched_embeddings_raise_instead_of_skipping(tmp_path: Path) -> None:
    """语料被过滤而向量没跟着过滤时，按下标对齐会静默错配 —— 必须报错。"""
    problems = [_problem()]
    bench_vectors = embed_benchmarks(problems, HashEncoder())
    rows = [[_corpus_row(index, "body") for index in range(4)]]
    _write_corpus(tmp_path / "corpus", rows)
    # 向量只写了 1 条 → 75% 缺失
    _write_embeddings(tmp_path / "emb", [[_corpus_row(0, "body")]], _encode(["body"]))
    with pytest.raises(ValueError, match="找不到"):
        scan_decontamination(
            tmp_path / "corpus", tmp_path / "emb",
            problems=problems, bench_vectors=bench_vectors, config=DecontamConfig(),
        )
    result = scan_decontamination(
        tmp_path / "corpus", tmp_path / "emb",
        problems=problems, bench_vectors=bench_vectors, config=DecontamConfig(),
        allow_partial=True,
    )
    assert result.missing_vectors == 3
