"""DataTrove `PipelineStep` 适配层：把 Stage 0 分片喂进 16 worker 流式清洗（规范 §3.3）。

三个 step 串成一条流水线::

    StageShardReader → CodeCleanerStep → ShardedParquetWriterStep

设计要点
--------
1. **`rank` 就是 task 索引**。DataTrove 的 `LocalPipelineExecutor` 对
   `range(tasks)` 逐个 rank 调度（`get_incomplete_ranks(range(local_tasks))`），
   所以每个 rank 独占一个输出子目录 ``<out>/part-000{rank}/``，分片索引在 rank 内
   从 0 开始。这样既避免了多进程写同一个目录的索引冲突，又让续跑的判定单元与
   DataTrove 的 task 边界严格对齐。

2. **写分片必须走 `commit_shard`**。DataTrove 自带的 writer 会按自己的命名规则
   直接落 Parquet，绕开我们的 `.tmp → fsync → os.replace → .done` 契约；那样
   `kill -9` 之后的分片完整性就无法证明。所以这里自己写一个 writer。

3. **writer 必须是生成器**。`PipelineExecutor._run_for_rank` 的收尾逻辑是
   ``if pipelined_data: deque(pipelined_data, maxlen=0)`` —— 一个**不是生成器**的
   step 会返回 `None`，`if` 判定为假，`run()` 的函数体**根本不会执行**。因此
   writer 把自己写成 pass-through（原样 yield 每个 doc），既保证被 drain，又
   不会吞掉下游。

4. **跨进程统计靠 JSON 文件**。`workers > 1` 时每个 task 在独立进程里跑，父进程
   拿不到子进程里的 Counter。所以每个 rank 结束后把自己的计数写到
   ``<stats>/stats-000{rank}.json``，由驱动脚本合并。

5. **可选依赖不硬绑**。`datatrove` 在模块顶层 try/except 导入：CI 只装 `.[dev]`，
   必须仍能 `import src.scale.steps`。缺依赖时类仍然定义（基类退化为 `object`），
   只在真正 `run()` 时才报错。
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.scale.code_cleaner import (
    DECISION_KEEP,
    DECISION_KEEP_REDACTED,
    DEFAULT_CONFIG,
    CleanerConfig,
    ExclusionSink,
    InMemoryDuplicateGate,
    clean_document,
)
from src.scale.schemas import CodeFileRecord, hash_content
from src.scale.sharded_io import (
    READ_BATCH_SIZE,
    SHARD_TARGET_BYTES,
    SHARD_TARGET_ROWS,
    clean_partial_shards,
    commit_shard,
    iter_parquet_batches,
    load_done_records,
    shard_paths,
)

try:  # pragma: no cover - 依赖是否存在由环境决定
    from datatrove.data import Document
    from datatrove.pipeline.base import PipelineStep

    DATATROVE_AVAILABLE = True
except ImportError:  # pragma: no cover
    Document = None  # type: ignore[assignment,misc]

    class PipelineStep:  # type: ignore[no-redef]
        """占位基类，仅在 datatrove 缺失时使用（CI 环境）。"""

        name: str = "unavailable"
        type: str = "unavailable"

    class _Missing:  # pragma: no cover - 仅在缺依赖时被引用
        pass

    DATATROVE_AVAILABLE = False


#: `CodeFileRecord` 里需要随 `Document.metadata` 一起搬运的列（`content` 走 `text`）。
ROW_META_KEYS: tuple[str, ...] = (
    "lang",
    "repo_name",
    "repo_path",
    "license",
    "size_bytes",
    "content_sha256",
    "ast_metrics_json",
    "quality_score",
    "cluster_id",
)

PART_DIR_PREFIX = "part"
PART_META_NAME = "part.meta.json"
STATS_FILE_PREFIX = "stats"
EXCLUSIONS_FILE_PREFIX = "exclusions"

#: 报告里可归因的淘汰原因白名单（与 `code_cleaner.RULE_LEVELS` 对齐）。
_DROP_KEYS = (
    "generated_marker",
    "vendor_path",
    "license_not_whitelisted",
    "minified_single_line",
    "max_line_len",
    "avg_line_len",
    "alpha_frac",
    "py_stub_only",
    "py_too_short",
    "py_no_effective_code",
    "py_data_dump",
    "cpp_macro_only",
    "cpp_copyright_only",
    "size_too_small",
    "invalid_utf8",
    "base64_heavy",
    "hex_dump_heavy",
    "tree_sitter_error_ratio",
    "exact_duplicate",
    "dup_5gram_ratio",
)


def part_dir_name(rank: int) -> str:
    """Return the output sub-directory name owned by task ``rank``."""
    return f"{PART_DIR_PREFIX}-{rank:05d}"


def part_dirs(output_dir: Path) -> list[Path]:
    """Return every ``part-XXXXX`` directory under ``output_dir``, sorted."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith(f"{PART_DIR_PREFIX}-")
    )


def _require_datatrove() -> None:
    """Raise a pointed error when the optional dependency is missing."""
    if not DATATROVE_AVAILABLE:
        raise RuntimeError(
            "datatrove 未安装。Stage 1 的并行清洗需要 `pip install -e \".[scale]\"`；"
            "CI 只装 `.[dev]`，所以本模块在缺依赖时仍可 import，但无法运行 step。"
        )


# --------------------------------------------------------------------------- #
# 记录 ↔ Document 转换
# --------------------------------------------------------------------------- #
def document_from_row(row: dict[str, Any], *, doc_id: str | None = None) -> Any:
    """Build a DataTrove ``Document`` from a `CodeFileRecord`-shaped row.

    ``quality_score`` 的 NaN 会被换成 ``None``：NaN 不是合法 JSON，而 metadata 可能
    被下游序列化进日志/统计。往返转换时 ``None`` 再变回 NaN（见
    :func:`row_from_document`），因此不丢信息 —— 未打分的语义本来就是"缺失"。
    """
    _require_datatrove()
    metadata: dict[str, Any] = {}
    for key in ROW_META_KEYS:
        if key not in row:
            continue
        value = row[key]
        if key == "quality_score":
            value = (
                None
                if value is None or (isinstance(value, float) and math.isnan(value))
                else float(value)
            )
        metadata[key] = value
    return Document(
        text=str(row["content"]),
        id=str(doc_id or row["doc_id"]),
        metadata=metadata,
    )


def record_from_document(document: Any) -> CodeFileRecord:
    """Rebuild a :class:`CodeFileRecord` from a DataTrove ``Document``."""
    meta = document.metadata or {}
    score = meta.get("quality_score")
    return CodeFileRecord(
        doc_id=str(document.id),
        lang=str(meta.get("lang", "")),
        content=str(document.text),
        repo_name=str(meta.get("repo_name") or ""),
        repo_path=str(meta.get("repo_path") or ""),
        license=str(meta.get("license") or ""),
        size_bytes=int(meta.get("size_bytes") or len(str(document.text).encode("utf-8"))),
        content_sha256=str(meta.get("content_sha256") or ""),
        ast_metrics_json=str(meta.get("ast_metrics_json") or "{}"),
        quality_score=None if score is None else float(score),
        cluster_id=None if meta.get("cluster_id") is None else int(meta["cluster_id"]),
    )


def row_from_document(document: Any) -> dict[str, Any]:
    """Convert a ``Document`` back into a row ready for ``commit_shard``.

    ``size_bytes`` 与 ``content_sha256`` 一律**从最终文本重算**：脱敏改写过 content，
    metadata 里的旧值已经失效，直接搬运会让 L1 去重拿错指纹（见 M1 完成记录 §9）。
    """
    meta = document.metadata or {}
    text = str(document.text)
    score = meta.get("quality_score")
    sha = str(meta.get("content_sha256") or "")
    if not sha:
        sha = hash_content(text)
    return {
        "doc_id": str(document.id),
        "lang": str(meta.get("lang", "")),
        "content": text,
        "repo_name": str(meta.get("repo_name") or ""),
        "repo_path": str(meta.get("repo_path") or ""),
        "license": str(meta.get("license") or ""),
        "size_bytes": len(text.encode("utf-8")),
        "content_sha256": sha,
        "ast_metrics_json": str(meta.get("ast_metrics_json") or "{}"),
        "quality_score": float("nan") if score is None else float(score),
        "cluster_id": None if meta.get("cluster_id") is None else int(meta["cluster_id"]),
    }


# --------------------------------------------------------------------------- #
# Step 1：读 Stage 0 分片
# --------------------------------------------------------------------------- #
class StageShardReader(PipelineStep):
    """Source step：把一个分片目录按 rank 均分给各 task 读取。

    分片分配用步长切片 ``indexes[rank::world_size]``：互不重叠、合起来覆盖全部分片，
    且对同一 ``world_size`` 完全确定 —— 这是续跑能收敛的前提。
    """

    name = "stage_shard_reader"
    type = "source"

    def __init__(
        self,
        input_dir: str | Path,
        *,
        indexes: list[int] | None = None,
        batch_size: int = READ_BATCH_SIZE,
        max_rows: int | None = None,
    ) -> None:
        if DATATROVE_AVAILABLE:
            super().__init__()
        self.input_dir = str(input_dir)
        self.indexes = list(indexes) if indexes is not None else None
        self.batch_size = batch_size
        self.max_rows = max_rows
        self.emitted = 0

    def selected_indexes(self, rank: int, world_size: int) -> list[int]:
        """Return the shard indexes this rank is responsible for."""
        available = (
            sorted(self.indexes)
            if self.indexes is not None
            else sorted(load_done_records(Path(self.input_dir), verify=False))
        )
        return available[rank::world_size]

    def run(self, data: Any = None, rank: int = 0, world_size: int = 1) -> Any:
        _require_datatrove()
        selected = self.selected_indexes(rank, world_size)
        for batch in _iter_rows_by_shard(Path(self.input_dir), selected, self.batch_size):
            for row in batch:
                if self.max_rows is not None and self.emitted >= self.max_rows:
                    return
                self.emitted += 1
                self.stat_update("docs_read")
                yield document_from_row(row)


def _iter_rows_by_shard(
    shard_dir: Path, indexes: list[int], batch_size: int
) -> Any:
    """Yield batches from the given shards in index order."""
    for index in indexes:
        parquet_path, _, _ = shard_paths(shard_dir, index)
        if not parquet_path.is_file():
            continue
        yield from iter_parquet_batches(parquet_path, batch_size=batch_size)


# --------------------------------------------------------------------------- #
# Step 2：清洗
# --------------------------------------------------------------------------- #
class CodeCleanerStep(PipelineStep):
    """Filter step：跑 R1–R6 漏斗，丢弃被淘汰的文档。

    每个 rank 结束时把计数与审计样本落盘（跨进程无法共享内存里的 Counter）。
    """

    name = "code_cleaner"
    type = "filter"

    def __init__(
        self,
        config: CleanerConfig | None = None,
        *,
        stats_dir: str | Path | None = None,
        sink_dir: str | Path | None = None,
        sink_per_rule: int = 20,
        sink_seed: int = 42,
        enable_exact_dedup: bool = False,
    ) -> None:
        if DATATROVE_AVAILABLE:
            super().__init__()
        self.config = config or DEFAULT_CONFIG
        self.stats_dir = str(stats_dir) if stats_dir else None
        self.sink_dir = str(sink_dir) if sink_dir else None
        self.sink_per_rule = sink_per_rule
        self.sink_seed = sink_seed
        self.enable_exact_dedup = enable_exact_dedup
        self.counts: Counter = Counter()

    def _effective_config(self) -> CleanerConfig:
        """Return the config with exact dedup toggled per construction."""
        if self.config.enable_exact_dedup == self.enable_exact_dedup:
            return self.config
        return replace(self.config, enable_exact_dedup=self.enable_exact_dedup)

    def run(self, data: Any, rank: int = 0, world_size: int = 1) -> Any:
        _require_datatrove()
        config = self._effective_config()
        gate = InMemoryDuplicateGate() if self.enable_exact_dedup else None
        sink = (
            ExclusionSink(per_rule=self.sink_per_rule, seed=self.sink_seed)
            if self.sink_dir
            else None
        )
        try:
            for document in data:
                self.counts["docs_in"] += 1
                try:
                    record = record_from_document(document)
                    result = clean_document(
                        record, config=config, sink=sink, gate=gate
                    )
                except Exception:  # noqa: BLE001 - 单条畸形文档不得拖垮整个 task
                    # 例如 metadata 缺 lang（pydantic 校验失败）：计数并跳过，
                    # 绝不让一个畸形文档终止 16 worker 里的整条分片。
                    self.counts["drop:malformed"] += 1
                    self.stat_update("drop_malformed")
                    continue
                if not result.kept:
                    reason = result.rules[0] if result.rules else "unknown"
                    self.counts[f"drop:{reason}"] += 1
                    self.counts[f"lang_dropped:{record.lang}"] += 1
                    self.stat_update(f"drop_{reason}")
                    continue
                for flag in result.flags:
                    self.counts[f"flag:{flag}"] += 1
                    self.stat_update(f"flag_{flag}")
                if result.decision == DECISION_KEEP_REDACTED:
                    self.counts["redacted"] += 1
                    self.stat_update("redacted")
                elif result.decision == DECISION_KEEP:
                    self.counts["kept_clean"] += 1
                self.counts["docs_kept"] += 1
                self.counts[f"lang_kept:{record.lang}"] += 1
                self.stat_update("docs_kept")
                assert result.record is not None
                # 脱敏后的 content / size / hash 必须来自清洗结果，而不是原文档
                row = result.record.model_dump()
                row["quality_score"] = (
                    float("nan") if result.record.quality_score is None else result.record.quality_score
                )
                yield document_from_row(row, doc_id=document.id)
        finally:
            self._flush(rank, sink)

    def _flush(self, rank: int, sink: ExclusionSink | None) -> None:
        """Persist this rank's counters and audit samples."""
        if self.stats_dir:
            path = Path(self.stats_dir) / f"{STATS_FILE_PREFIX}-{rank:05d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"rank": rank, "counts": dict(self.counts)}
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        if sink is not None and self.sink_dir:
            path = Path(self.sink_dir) / f"{EXCLUSIONS_FILE_PREFIX}-{rank:05d}.jsonl"
            sink.write_jsonl(path)


# --------------------------------------------------------------------------- #
# Step 3：原子写分片
# --------------------------------------------------------------------------- #
class ShardedParquetWriterStep(PipelineStep):
    """Disk step：按 ``target_rows`` / ``target_bytes`` 切分片并原子提交。

    Pass-through 生成器：原样 yield 每个 doc。这不是装饰 —— 见模块文档第 3 条，
    非生成器的 `run()` 会在 executor 里被整段跳过。
    """

    name = "sharded_parquet_writer"
    type = "disk"

    def __init__(
        self,
        output_dir: str | Path,
        *,
        target_rows: int = SHARD_TARGET_ROWS,
        target_bytes: int | None = SHARD_TARGET_BYTES,
        resume: bool = True,
        input_fingerprint: str | None = None,
    ) -> None:
        if DATATROVE_AVAILABLE:
            super().__init__()
        if target_rows <= 0:
            raise ValueError(f"target_rows must be positive, got {target_rows}")
        self.output_dir = str(output_dir)
        self.target_rows = target_rows
        self.target_bytes = target_bytes
        self.resume = resume
        # 输入指纹：续跑时用来判断"这个 part 目录还是不是同一次输入"。
        self.input_fingerprint = input_fingerprint

    def _input_matches(self, part_dir: Path) -> bool:
        """Return True when this part dir was produced from the same input."""
        if self.input_fingerprint is None:
            return True  # 未提供指纹时无法校验，保持原有行为
        meta_path = part_dir / PART_META_NAME
        if not meta_path.is_file():
            # 没有元数据却已有分片：无法证明同源，按不匹配处理（输出确定性，重写无害）
            return not any(part_dir.glob("shard_*.parquet"))
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return payload.get("input") == self.input_fingerprint

    def _wipe_part(self, part_dir: Path) -> None:
        """Remove every artefact of a previous run in ``part_dir``."""
        for pattern in ("shard_*.parquet", "shard_*.done", "*.tmp", PART_META_NAME):
            for path in part_dir.glob(pattern):
                path.unlink(missing_ok=True)

    def _write_meta(self, part_dir: Path) -> None:
        """Persist the input fingerprint and shard policy of this part dir."""
        meta_path = part_dir / PART_META_NAME
        payload = {
            "input": self.input_fingerprint,
            "target_rows": self.target_rows,
            "target_bytes": self.target_bytes,
        }
        meta_path.write_text(
            json.dumps(payload, sort_keys=True), encoding="utf-8"
        )

    def run(self, data: Any, rank: int = 0, world_size: int = 1) -> Any:
        _require_datatrove()
        part_dir = Path(self.output_dir) / part_dir_name(rank)
        part_dir.mkdir(parents=True, exist_ok=True)

        # 输入变了就不能沿用旧的 .done —— 分片边界由「行数 + 内容字节」共同决定，
        # 换一份输入后同一个索引对应的行完全不同。若不校验，旧的已完成分片会被跳过，
        # 新输入中本该落进该索引的文档会被静默丢弃（2026-12-03 云端实测踩到）。
        if self.resume and not self._input_matches(part_dir):
            self._wipe_part(part_dir)
            self.stat_update("parts_invalidated")

        done: dict[int, Any] = {}
        if self.resume:
            clean_partial_shards(part_dir)
            done = load_done_records(part_dir)
        self._write_meta(part_dir)

        buffer: list[dict[str, Any]] = []
        buffered_bytes = 0
        index = 0

        def flush() -> None:
            nonlocal buffer, buffered_bytes, index
            if index in done:
                self.stat_update("shards_skipped")
            elif buffer:
                commit_shard(part_dir, index, buffer)
                self.stat_update("shards_written")
                self.stat_update("rows_written", value=len(buffer))
            buffer = []
            buffered_bytes = 0
            index += 1

        for document in data:
            row = row_from_document(document)
            buffer.append(row)
            buffered_bytes += len(row["content"].encode("utf-8"))
            yield document  # pass-through：保证 executor 会 drain 本生成器
            if len(buffer) >= self.target_rows or (
                self.target_bytes is not None and buffered_bytes >= self.target_bytes
            ):
                flush()
        flush()
        return
        yield  # pragma: no cover - 不可达，仅标记这是生成器


# --------------------------------------------------------------------------- #
# 编排与聚合
# --------------------------------------------------------------------------- #
def stage1_pipeline(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    config: CleanerConfig | None = None,
    stats_dir: str | Path | None = None,
    sink_dir: str | Path | None = None,
    sink_per_rule: int = 20,
    enable_exact_dedup: bool = False,
    target_rows: int = SHARD_TARGET_ROWS,
    target_bytes: int | None = SHARD_TARGET_BYTES,
    resume: bool = True,
    input_fingerprint: str | None = None,
) -> list[Any]:
    """Build the three-step Stage 1 pipeline (ready for ``LocalPipelineExecutor``)."""
    _require_datatrove()
    return [
        StageShardReader(input_dir),
        CodeCleanerStep(
            config=config,
            stats_dir=stats_dir,
            sink_dir=sink_dir,
            sink_per_rule=sink_per_rule,
            enable_exact_dedup=enable_exact_dedup,
        ),
        ShardedParquetWriterStep(
            output_dir,
            target_rows=target_rows,
            target_bytes=target_bytes,
            resume=resume,
            input_fingerprint=input_fingerprint,
        ),
    ]


def merge_rank_stats(stats_dir: Path) -> dict[str, Any]:
    """Merge every ``stats-XXXXX.json`` written by the cleaner steps.

    Returns the same shape as :func:`src.scale.code_cleaner.summarise` so the report
    writer does not need to know which path produced it.
    """
    files = sorted(Path(stats_dir).glob(f"{STATS_FILE_PREFIX}-*.json"))
    counts: Counter = Counter()
    per_rule: Counter = Counter()
    per_lang_kept: Counter = Counter()
    per_lang_dropped: Counter = Counter()
    per_flag: Counter = Counter()
    ranks: list[int] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        ranks.append(int(payload.get("rank", -1)))
        for key, value in (payload.get("counts") or {}).items():
            amount = int(value)
            if key.startswith("drop:"):
                rule = key.split(":", 1)[1]
                per_rule[rule] += amount
                counts["docs_dropped"] += amount
            elif key.startswith("lang_kept:"):
                per_lang_kept[key.split(":", 1)[1]] += amount
            elif key.startswith("flag:"):
                per_flag[key.split(":", 1)[1]] += amount
            elif key.startswith("lang_dropped:"):
                per_lang_dropped[key.split(":", 1)[1]] += amount
            else:
                counts[key] += amount

    rows_in = counts["docs_in"]
    kept = counts["docs_kept"]
    dropped = counts["docs_dropped"]
    level_of = _rule_levels()
    per_level: Counter = Counter()
    for rule, value in per_rule.items():
        level = level_of.get(rule)
        if level:
            per_level[level] += value
    return {
        "ranks_seen": sorted(ranks),
        "ranks_total": len(ranks),
        "rows_in": rows_in,
        "rows_kept": kept,
        "rows_dropped": dropped,
        "redacted": counts["redacted"],
        "retention": round(kept / rows_in, 6) if rows_in else 0.0,
        "per_rule": dict(per_rule),
        "per_level": dict(per_level),
        "per_lang_kept": dict(per_lang_kept),
        "per_lang_dropped": dict(per_lang_dropped),
        "per_flag": dict(per_flag),
        "conserved": rows_in == kept + dropped,
    }


def _rule_levels() -> dict[str, str]:
    """Return the rule → level table (imported lazily to keep the module import light)."""
    from src.scale.code_cleaner import RULE_LEVELS

    return RULE_LEVELS


def count_output_rows(output_dir: Path) -> int:
    """Return the row count across every **valid** (``.done``-backed) shard.

    Only shards with a valid ``.done`` are counted: an orphan parquet left behind by a
    killed run is not part of the output and must not inflate the number. Staying
    consistent with ``load_done_records`` is what lets the driver cross-check
    "output rows == kept rows".
    """
    from pyarrow import parquet as _pq

    total = 0
    for directory in part_dirs(output_dir):
        for record in load_done_records(directory).values():
            parquet_path = shard_paths(directory, record.index)[0]
            if parquet_path.is_file():
                total += _pq.ParquetFile(parquet_path).metadata.num_rows
    return total


__all__ = [
    "DATATROVE_AVAILABLE",
    "EXCLUSIONS_FILE_PREFIX",
    "PART_DIR_PREFIX",
    "PART_META_NAME",
    "ROW_META_KEYS",
    "STATS_FILE_PREFIX",
    "CodeCleanerStep",
    "ShardedParquetWriterStep",
    "StageShardReader",
    "count_output_rows",
    "document_from_row",
    "merge_rank_stats",
    "part_dir_name",
    "part_dirs",
    "record_from_document",
    "row_from_document",
    "stage1_pipeline",
]
