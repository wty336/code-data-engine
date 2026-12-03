"""L2 外存 MinHash：**datatrove 原生四阶段** + tree-sitter 归一化 tokenizer。

与 `minhash_external.py` 的关系
------------------------------
`minhash_external.py` 是自实现版本（并查集常驻内存），**保留作为回退**：
两者算法等价、结果应高度重合，但本模块用的是 datatrove 的**外存并查集**
（`.dups` → `.remove` 落盘），因此"在受限内存内跑通全量"这句话才站得住。

四阶段（datatrove 标准用法，必须分四次独立执行）
------------------------------------------------
1. `MinhashDedupSignature`：逐文档算签名 → `<output>/<rank>.sigs`
2. `MinhashDedupBuckets`：按 bucket 拆桶找候选对 → `<output>/<rank>.dups`
3. `MinhashDedupCluster`：并查集求连通分量 → `<output>/<rank>.remove`（uint32 索引流）
4. `MinhashDedupFilter`：按索引跳过重复文档（**索引是"每 rank 的文档序号"**，不是 doc_id）

为什么必须自定义 tokenizer
--------------------------
datatrove 默认走 `TextNormConfig`（小写、去标点…）—— 对代码是灾难。而
`load_word_tokenizer()` 明确支持传入 `WordTokenizer` 实例
（"for custom tokenizers"），于是把 M1 已有的 `normalise_tokens`
（标识符→`ID`、字符串→`STR`、数字→`NUM`、丢注释）包一层即可，
**不需要 spacy**，也不需要预先改写文档文本。

L2 必须分语言跑
---------------
tokenizer 依赖具体语法（不同语言的节点类型不同），而 datatrove 的 Signature 阶段
只接受一个 tokenizer，因此按语言各跑一遍完整四阶段。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.scale.minhash_external import DEFAULT_SHINGLE_SIZE, normalise_tokens

#: datatrove 的默认取值（14 buckets × 8 hashes = 112 个哈希）。
#: 规范里的「b=14 个 Band」就来自这里 —— 128 不能整除 14 是误解，真实哈希数是 112。
DEFAULT_NUM_BUCKETS = 14
DEFAULT_HASHES_PER_BUCKET = 8

#: 中间产物子目录。
SIG_DIRNAME = "signatures"
BUCKET_DIRNAME = "buckets"
CLUSTER_DIRNAME = "clusters"

_TOKENIZER_CLASS: Any = None


def _require_datatrove() -> None:
    """Raise a helpful error when the optional dependency is missing."""
    try:
        import datatrove  # noqa: F401
    except ImportError as exc:  # pragma: no cover - 仅缺依赖时触发
        raise RuntimeError(
            "datatrove 未安装。L2 去重需要 `pip install -e \".[scale]\"`。"
        ) from exc


def tokenizer_class() -> Any:
    """Build (and cache) the ``WordTokenizer`` subclass.

    延迟定义：模块顶层 import datatrove 会让只装 `.[dev]` 的 CI 直接红
    （M1 记录 §9 的教训）。
    """
    global _TOKENIZER_CLASS
    if _TOKENIZER_CLASS is not None:
        return _TOKENIZER_CLASS

    from datatrove.utils.word_tokenizers import WordTokenizer

    class TreeSitterWordTokenizer(WordTokenizer):
        """把 datatrove 的分词换成 tree-sitter 语义归一化。

        `word_tokenize` 收到的仍是**原始代码文本**（datatrove 不会先做归一化，
        因为我们把 `TextNormConfig` 全部关掉了），这里一次性完成
        「标识符/字符串/数字替换 + 丢注释 + 切 token」。
        """

        def __init__(self, code_lang: str) -> None:
            super().__init__(code_lang)
            self.code_lang = code_lang

        def word_tokenize(self, text: str) -> list[str]:
            """Return language-normalised code tokens."""
            return normalise_tokens(self.code_lang, text)

        def sent_tokenize(self, text: str) -> list[str]:
            """Treat the whole document as one sentence (unused by MinHash)."""
            return [text]

        def span_tokenize(self, text: str) -> list[tuple[int, int]]:
            """Return character spans of whitespace-split tokens."""
            spans: list[tuple[int, int]] = []
            cursor = 0
            for token in text.split():
                start = text.find(token, cursor)
                spans.append((start, start + len(token)))
                cursor = start + len(token)
            return spans

    _TOKENIZER_CLASS = TreeSitterWordTokenizer
    return _TOKENIZER_CLASS


def make_tokenizer(code_lang: str) -> Any:
    """Instantiate the tree-sitter tokenizer for ``code_lang``."""
    _require_datatrove()
    return tokenizer_class()(code_lang)


def build_minhash_config(
    *,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    hashes_per_bucket: int = DEFAULT_HASHES_PER_BUCKET,
    n_grams: int = DEFAULT_SHINGLE_SIZE,
) -> Any:
    """Build a ``MinhashConfig`` with **all text normalisation disabled**.

    这点很关键：`TextNormConfig` 默认会小写、去标点 —— 对代码是破坏性的。
    """
    _require_datatrove()
    from datatrove.pipeline.dedup import MinhashConfig
    from datatrove.pipeline.dedup.minhash import HashConfig
    from datatrove.utils.text import TextNormConfig

    # 必须显式选 sha1：datatrove 把 **str** 传给 `self._hash_func(" ".join(ngram))`，
    # 而它默认的 `hash_fc="xxhash"` 走 `xxhash.xxh64_intdigest(data)` —— xxhash 4.x
    # 只接受 bytes，于是抛 `TypeError: Strings must be encoded before hashing`（实测踩到）。
    # sha1 分支用的是接受 str 的 `sha1_hash64`。
    hash_config = HashConfig(precision=64, hash_fc="sha1")
    return MinhashConfig(
        n_grams=n_grams,
        num_buckets=num_buckets,
        hashes_per_bucket=hashes_per_bucket,
        hash_config=hash_config,
        norm_config=TextNormConfig(
            lowercase=False,
            norm_whitespace=False,
            remove_punctuation=False,
            norm_unicode_diacritics=False,
            norm_numbers=False,
            norm_weekdays=False,
            norm_monthnames=False,
        ),
    )


@dataclass
class DatatroveMinhashResult:
    """L2（datatrove 版）的结果与观测值。"""

    code_lang: str = ""
    rows_in: int = 0
    rows_kept: int = 0
    shards_out: int = 0
    #: 并查集判定为重复的文档数（来自 `.remove` 的 uint32 记录数）。
    removed_by_cluster: int = 0
    elapsed_sec: float = 0.0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    work_dir: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    #: 本次是否**复用了已有中间产物**（datatrove 的四个阶段都会跳过已完成的输出）。
    #: 为 True 时 `elapsed_sec` 接近 0 —— 那是"没干活"，不是"跑得飞快"。
    reused_existing: bool = False

    @property
    def removed(self) -> int:
        """Documents dropped by MinHash clustering."""
        return max(self.rows_in - self.rows_kept, 0)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for the stage manifest and report 02."""
        return {
            "code_lang": self.code_lang,
            "rows_in": self.rows_in,
            "rows_kept": self.rows_kept,
            "removed": self.removed,
            "removal_rate": round(self.removed / self.rows_in, 6) if self.rows_in else 0.0,
            "shards_out": self.shards_out,
            "removed_by_cluster": self.removed_by_cluster,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "reused_existing": self.reused_existing,
            "stage_seconds": {k: round(v, 2) for k, v in self.stage_seconds.items()},
            "work_dir": self.work_dir,
            "config": self.config,
        }


_LANG_FILTER_CLASS: Any = None


def lang_filter_step(code_lang: str) -> Any:
    """Return a step that keeps only documents whose ``metadata["lang"]`` matches.

    L1 的输出是 python / javascript / cpp **混放**的分片。datatrove 的 Signature 每轮只接受
    一个 tokenizer，所以必须按语言分别跑；若不在这里过滤，每轮会把另外两种语言也塞进当前
    语言的 tree-sitter 语法树（必然整篇报错），而且会把整个语料**重复输出 3 遍**。
    """
    global _LANG_FILTER_CLASS
    if _LANG_FILTER_CLASS is None:
        from datatrove.pipeline.base import PipelineStep

        class LangFilterStep(PipelineStep):
            """Drop documents of other languages before MinHash stages."""

            name = "🌐 - LANG FILTER"
            type = "🔎 - FILTER"

            def __init__(self, wanted: str) -> None:
                super().__init__()
                self.wanted = wanted

            def run(self, data: Any, rank: int = 0, world_size: int = 1) -> Any:
                """Yield only documents of ``wanted`` language."""
                for doc in data:
                    if (doc.metadata or {}).get("lang") == self.wanted:
                        yield doc

        _LANG_FILTER_CLASS = LangFilterStep
    return _LANG_FILTER_CLASS(code_lang)


def _executor(
    pipeline: list[Any],
    *,
    tasks: int,
    workers: int,
    logging_dir: Path,
    start_method: str,
) -> Any:
    """Create a ``LocalPipelineExecutor`` with our house defaults."""
    from datatrove.executor import LocalPipelineExecutor

    logging_dir.mkdir(parents=True, exist_ok=True)
    return LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=tasks,
        workers=workers,
        logging_dir=str(logging_dir),
        start_method=start_method,
    )


def default_start_method() -> str:
    """Return the right multiprocessing start method for this platform."""
    import sys

    return "spawn" if sys.platform == "win32" else "forkserver"


def dedup_minhash_datatrove(
    input_dir: Path,
    output_dir: Path,
    *,
    code_lang: str,
    work_dir: Path | None = None,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    hashes_per_bucket: int = DEFAULT_HASHES_PER_BUCKET,
    n_grams: int = DEFAULT_SHINGLE_SIZE,
    workers: int = 16,
    target_rows: int = 50_000,
    start_method: str | None = None,
    progress: Any = None,
) -> DatatroveMinhashResult:
    """Run datatrove's four MinHash stages for one language.

    ``input_dir`` 是我们的 stage1 分片目录（`part-*/shard_*.parquet` 布局不适用，
    这里要求**顶层的 shard_*.parquet**）；``output_dir`` 是过滤后的分片目录，
    沿用 M1 的 `.done` 原子提交契约。
    """
    _require_datatrove()
    from datatrove.pipeline.dedup import (
        MinhashDedupBuckets,
        MinhashDedupCluster,
        MinhashDedupFilter,
        MinhashDedupSignature,
    )

    from src.scale.sharded_io import load_done_records
    from src.scale.steps import (
        ShardedParquetWriterStep,
        StageShardReader,
        part_dirs,
    )

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    work = Path(work_dir) if work_dir else output_dir / "_datatrove_work"
    sig_dir = work / SIG_DIRNAME
    bucket_dir = work / BUCKET_DIRNAME
    cluster_dir = work / CLUSTER_DIRNAME
    logs = work / "logs"
    for directory in (sig_dir, bucket_dir, cluster_dir, output_dir):
        directory.mkdir(parents=True, exist_ok=True)

    method = start_method or default_start_method()
    config = build_minhash_config(
        num_buckets=num_buckets, hashes_per_bucket=hashes_per_bucket, n_grams=n_grams
    )
    tokenizer = make_tokenizer(code_lang)
    shard_count = max(len(load_done_records(input_dir, verify=False)), 1)

    def _log(message: str) -> None:
        if progress is not None:
            progress(message)

    stage_seconds: dict[str, float] = {}
    started = time.perf_counter()

    _log(f"[L2-dt:{code_lang}] stage 1/4 签名（{shard_count} 分片, {workers} worker）")
    t0 = time.perf_counter()
    _executor(
        [
            StageShardReader(str(input_dir)),
            lang_filter_step(code_lang),
            MinhashDedupSignature(
                output_folder=str(sig_dir), config=config, language=tokenizer
            ),
        ],
        tasks=shard_count,
        workers=min(workers, shard_count),
        logging_dir=logs / "signature",
        start_method=method,
    ).run()
    stage_seconds["signature"] = time.perf_counter() - t0

    _log(f"[L2-dt:{code_lang}] stage 2/4 分桶（{num_buckets} buckets）")
    t0 = time.perf_counter()
    _executor(
        [MinhashDedupBuckets(input_folder=str(sig_dir), output_folder=str(bucket_dir), config=config)],
        tasks=num_buckets,
        workers=min(workers, num_buckets),
        logging_dir=logs / "buckets",
        start_method=method,
    ).run()
    stage_seconds["buckets"] = time.perf_counter() - t0

    _log(f"[L2-dt:{code_lang}] stage 3/4 并查集（外存）")
    t0 = time.perf_counter()
    _executor(
        [
            MinhashDedupCluster(
                input_folder=str(bucket_dir), output_folder=str(cluster_dir), config=config
            )
        ],
        tasks=1,
        workers=1,
        logging_dir=logs / "cluster",
        start_method=method,
    ).run()
    stage_seconds["cluster"] = time.perf_counter() - t0

    _log(f"[L2-dt:{code_lang}] stage 4/4 过滤并写分片")
    t0 = time.perf_counter()
    writer = ShardedParquetWriterStep(output_dir, target_rows=target_rows, resume=False)
    _executor(
        [
            StageShardReader(str(input_dir)),
            lang_filter_step(code_lang),
            MinhashDedupFilter(input_folder=str(cluster_dir)),
            writer,
        ],
        tasks=shard_count,
        workers=min(workers, shard_count),
        logging_dir=logs / "filter",
        start_method=method,
    ).run()
    stage_seconds["filter"] = time.perf_counter() - t0

    # writer 按 rank 写到 part-XXXXX/ 子目录（与 Stage 1 一致），统计要遍历所有 part。
    records = [
        record
        for directory in part_dirs(output_dir)
        for record in load_done_records(directory, verify=False).values()
    ]
    rows_kept = sum(record.rows for record in records)
    # `.remove` 是 uint32 二进制流（每个 4 字节一个被删文档的 rank 内索引），
    # 不能按"文本行数"统计（原实现用 `for _ in path.open("rb")` 统计的是行，完全错）。
    removed_by_cluster = sum(
        path.stat().st_size // 4 for path in cluster_dir.glob("*.remove")
    )
    # rows_in 必须是**本语言**的输入条数：不能把整个混合语言目录加起来。
    # Filter 丢弃的恰好是并查集判定的重复，因此 kept + removed 就是本语言的输入量。
    rows_in = rows_kept + removed_by_cluster

    elapsed = time.perf_counter() - started
    # 四个阶段全部跳过时总耗时通常 < 1 s；用阈值标记出来，避免报告把它当成真实吞吐。
    reused = elapsed < 1.0 and rows_kept > 0
    if reused and progress is not None:
        progress(f"[L2-dt:{code_lang}] 复用已有中间产物（耗时 {elapsed:.2f}s 不具参考价值）")

    return DatatroveMinhashResult(
        code_lang=code_lang,
        rows_in=rows_in,
        rows_kept=rows_kept,
        shards_out=len(records),
        removed_by_cluster=removed_by_cluster,
        elapsed_sec=elapsed,
        stage_seconds=stage_seconds,
        reused_existing=reused,
        work_dir=str(work),
        config={
            "engine": "datatrove",
            "num_buckets": num_buckets,
            "hashes_per_bucket": hashes_per_bucket,
            "num_hashes": num_buckets * hashes_per_bucket,
            "n_grams": n_grams,
            "workers": workers,
        },
    )


__all__ = [
    "DEFAULT_HASHES_PER_BUCKET",
    "DEFAULT_NUM_BUCKETS",
    "DatatroveMinhashResult",
    "build_minhash_config",
    "dedup_minhash_datatrove",
    "default_start_method",
    "lang_filter_step",
    "make_tokenizer",
    "tokenizer_class",
]
