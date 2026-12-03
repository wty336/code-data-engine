"""L1 全局精确去重与仓库级截断（PySpark，设计规范 §3.4 L1）。

职责
----
1. 读 Stage 1 清洗后的全部分片，按 `content_sha256` 做**全局精确去重**；
2. 按 `repo_name` 窗口截断（单仓库每语言最多保留 N 个文件），防止超大单体镜像仓库
   主导分布；
3. 在**低内存专项模式**（`driver.memory=6g` + `shuffle.partitions=200`）下采集真实的
   **Shuffle Read/Write Bytes** 与 **Memory/Disk Bytes Spilled**，这是报告 02 的核心证据。

为什么必须用真 Spark
--------------------
这份模块的价值一半在"去重"，另一半在**"低内存下真的发生了 Spill"这份可观测证据**。
本机用 Polars/DuckDB 也能去重，但拿不到 EventLog 里的 `Memory Bytes Spilled` /
`Disk Bytes Spilled`，报告里那句"受控内存下的外存溢写"就没有依据。

输出契约
--------
Spark 自己写 parquet，**不产生我们的 `.done`**。因此这里做一次"收养"：
`adopt_spark_output()` 把 Spark 的 `part-*.parquet` 逐个改名成 `shard_XXXXX.parquet`、
算 SHA-256、最后写 `.done` —— 顺序与 `sharded_io.commit_shard` 完全一致，
下游（L2 / Stage 3）可以继续用 `load_done_records` / `iter_shard_rows` 消费。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.common.repro import sha256_file
from src.scale.schemas import SCHEMA_VERSION
from src.scale.sharded_io import (
    DONE_SUFFIX,
    PARQUET_SUFFIX,
    ShardRecord,
    atomic_write_text,
    load_done_records,
    shard_paths,
)

#: 低内存专项压测的默认设置（规范 §3.4 L1「专项压测模式」）。
DEFAULT_DRIVER_MEMORY = "6g"
DEFAULT_SHUFFLE_PARTITIONS = 200
DEFAULT_EXECUTOR_MEMORY = "2g"

#: 单仓库每语言最多保留的文件数。
#:
#: 规范给的参考值是 500，**实测后已下调为 20**。2026-12-03 在 `bigcode/starcoderdata`
#: 真实分片上统计的文件数/仓库分布是::
#:
#:     python      mean=1.32  p90=2  p99=5   max=143
#:     javascript  mean=1.35  p90=2  p99=6   max=319
#:     cpp         mean=1.97  p90=3  p99=13  max=654
#:
#: 全语料只有 **1 个仓库**超过 500 文件，所以 500 实际上是一条空转规则。取 20 既能拦住
#: 头部超大镜像仓，又只影响不到 1% 的行（p99 远小于 20）。
DEFAULT_REPO_MAX_FILES = 20

#: Spark 输出到我们分片目录时的临时子目录名。
_SPARK_STAGE_DIR = "_spark_out"

_PART_FILE_RE = re.compile(r"^part-\d+.*\.parquet$")


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class SparkDedupConfig:
    """L1 去重配置。默认值即规范 §3.4 的专项压测口径。"""

    master: str = "local[*]"
    driver_memory: str = DEFAULT_DRIVER_MEMORY
    executor_memory: str = DEFAULT_EXECUTOR_MEMORY
    shuffle_partitions: int = DEFAULT_SHUFFLE_PARTITIONS
    repo_max_files: int = DEFAULT_REPO_MAX_FILES
    #: 是否开启精确去重；关掉只做仓库截断（用于分离两个阶段的贡献）。
    enable_exact_dedup: bool = True
    #: 是否开启仓库级截断。
    enable_repo_truncation: bool = True
    #: EventLog 目录；None 表示写到输出目录下的 `_eventlog`。
    eventlog_dir: Path | None = None
    #: 输出分片数（Spark 侧 repartition 数）。
    #:
    #: 2.7 M 文档 × 平均 1.7 KB content ⇒ 每个输出分区若过大，`sortWithinPartitions`
    #: 会在堆内物化整段数据。16 分区时单分区约 170 k 行 ≈ 290 MB，16 个任务并发就顶满 6 GB；
    #: 64 分区把单分区降到约 70 MB，安全得多。
    output_partitions: int = 64
    #: 是否启用 Parquet **向量化读取**。默认关闭。
    #:
    #: 向量化读取器按 `columnarReaderBatchSize` 行（默认 4096）申请**连续**内存：
    #: 4096 × 1.7 KB ≈ 7 MB/批，多个任务并发时在 6 GB 堆内直接
    #: `OutOfMemoryError: Cannot reserve additional contiguous bytes in the vectorized reader`
    #: （实测踩到）。这与去重本身的内存模型无关，属于读取侧的分配策略，
    #: 因此低内存专项压测里把它关掉，让 6 GB 的约束真正作用在 shuffle/聚合上。
    parquet_vectorized_reader: bool = False
    #: 非向量化读取时的批大小（行）。越小峰值越低。
    parquet_batch_size: int = 128
    #: **低内存路径**：只用小列（doc_id/哈希/仓库/语言/大小）做去重与截断决策，
    #: 再按 `doc_id` join 回原始宽表。
    #:
    #: 为什么必须有这条路：`dropDuplicates` / `Window` 会把**整行**（含 `content`，
    #: 平均 1.7 KB）带进 shuffle 与聚合状态。273 万条 ≈ 3.6 GB 的宽行在 6 GB 堆内
    #: 必然 `java.lang.OutOfMemoryError: Java heap space`（2026-12-03 实测两次均挂）。
    #: 决策列只有约 100 B/行（≈270 MB），join 时宽行按 200 分区摊开后每分区仅 ~18 MB。
    low_memory_join: bool = True

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for the stage manifest."""
        return {
            "master": self.master,
            "driver_memory": self.driver_memory,
            "executor_memory": self.executor_memory,
            "shuffle_partitions": self.shuffle_partitions,
            "repo_max_files": self.repo_max_files,
            "enable_exact_dedup": self.enable_exact_dedup,
            "enable_repo_truncation": self.enable_repo_truncation,
            "output_partitions": self.output_partitions,
            "parquet_vectorized_reader": self.parquet_vectorized_reader,
            "parquet_batch_size": self.parquet_batch_size,
            "low_memory_join": self.low_memory_join,
        }


# --------------------------------------------------------------------------- #
# Spill 指标
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SpillMetrics:
    """从 Spark EventLog 汇总出来的执行指标。"""

    shuffle_read_bytes: int = 0
    shuffle_write_bytes: int = 0
    shuffle_records_read: int = 0
    shuffle_records_written: int = 0
    memory_bytes_spilled: int = 0
    disk_bytes_spilled: int = 0
    task_count: int = 0
    input_bytes: int = 0
    output_bytes: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view, with human-readable MB fields added."""
        payload: dict[str, Any] = {
            "shuffle_read_bytes": self.shuffle_read_bytes,
            "shuffle_write_bytes": self.shuffle_write_bytes,
            "shuffle_records_read": self.shuffle_records_read,
            "shuffle_records_written": self.shuffle_records_written,
            "memory_bytes_spilled": self.memory_bytes_spilled,
            "disk_bytes_spilled": self.disk_bytes_spilled,
            "task_count": self.task_count,
            "input_bytes": self.input_bytes,
            "output_bytes": self.output_bytes,
        }
        payload["shuffle_read_mb"] = round(self.shuffle_read_bytes / 1024**2, 2)
        payload["shuffle_write_mb"] = round(self.shuffle_write_bytes / 1024**2, 2)
        payload["memory_spilled_mb"] = round(self.memory_bytes_spilled / 1024**2, 2)
        payload["disk_spilled_mb"] = round(self.disk_bytes_spilled / 1024**2, 2)
        return payload

    @property
    def spilled(self) -> bool:
        """True when Spark actually spilled to memory or disk."""
        return bool(self.memory_bytes_spilled or self.disk_bytes_spilled)


def _int(value: Any) -> int:
    """Best-effort int conversion for EventLog fields."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _iter_event_lines(path: Path) -> Any:
    """Yield raw lines of one Spark EventLog file.

    **Spark 4.x 默认把事件日志写成 zstd 压缩的二进制流**（`events_1_<app>.zstd`），
    不再是 JSON 文本行 —— 按文本读会一条 `TaskEnd` 都找不到（实测 `task_count = 0`）。
    这里优先解压；读不了的文件返回空，绝不让一条日志拖垮整次解析。
    """
    import io

    if path.suffix == ".zstd":
        try:
            import zstandard
        except ImportError:  # pragma: no cover - 缺依赖时降级
            return
        try:
            decompressor = zstandard.ZstdDecompressor()
            with (
                path.open("rb") as raw,
                decompressor.stream_reader(raw, read_across_frames=True) as reader,
            ):
                yield from io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 - 损坏的日志不应中断解析
            return
        return

    if path.suffix in {".crc", ".inprogress"}:
        return
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            yield from handle
    except OSError:
        return


def parse_eventlog(eventlog_dir: Path) -> SpillMetrics:
    """Aggregate spill/shuffle metrics from every Spark EventLog in ``eventlog_dir``.

    EventLog 是逐行 JSON（`{"Event": "SparkListenerTaskEnd", ...}`）。只累加
    ``SparkListenerTaskEnd`` 里 ``Task Metrics`` 的四个关键字段 —— 其余事件对报告无用。

    单条事件解析失败就跳过：EventLog 在被 kill 掉时可能截断出半行，不能因此丢掉
    已经采到的全部指标。
    """
    directory = Path(eventlog_dir)
    shuffle_read = shuffle_write = 0
    records_read = records_written = 0
    mem_spilled = disk_spilled = 0
    tasks = 0
    input_bytes = output_bytes = 0
    if not directory.is_dir():
        return SpillMetrics()

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        try:
            for line in _iter_event_lines(path):
                line = line.strip()
                if not line or "SparkListenerTaskEnd" not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Spark 4 的 v2 日志里 Event 可能是全限定名，用后缀匹配更稳。
                if not str(event.get("Event", "")).endswith("SparkListenerTaskEnd"):
                    continue
                metrics = event.get("Task Metrics") or {}
                tasks += 1
                read = metrics.get("Shuffle Read Metrics") or {}
                write = metrics.get("Shuffle Write Metrics") or {}
                shuffle_read += _int(read.get("Remote Bytes Read")) + _int(
                    read.get("Local Bytes Read")
                )
                records_read += _int(read.get("Total Records Read"))
                shuffle_write += _int(write.get("Shuffle Bytes Written"))
                records_written += _int(write.get("Shuffle Records Written"))
                mem_spilled += _int(metrics.get("Memory Bytes Spilled"))
                disk_spilled += _int(metrics.get("Disk Bytes Spilled"))
                input_bytes += _int(metrics.get("Input Metrics", {}).get("Bytes Read"))
                output_bytes += _int(
                    metrics.get("Output Metrics", {}).get("Bytes Written")
                )
        except OSError:
            continue

    return SpillMetrics(
        shuffle_read_bytes=shuffle_read,
        shuffle_write_bytes=shuffle_write,
        shuffle_records_read=records_read,
        shuffle_records_written=records_written,
        memory_bytes_spilled=mem_spilled,
        disk_bytes_spilled=disk_spilled,
        task_count=tasks,
        input_bytes=input_bytes,
        output_bytes=output_bytes,
    )


# --------------------------------------------------------------------------- #
# Spark 会话
# --------------------------------------------------------------------------- #
def build_session(config: SparkDedupConfig, *, eventlog_dir: Path | None = None) -> Any:
    """Create a :class:`pyspark.sql.SparkSession` configured for the L1 pass.

    ``pyspark`` is imported lazily so the module stays importable on a machine that
    only has the core dependencies (CI). Requires a JDK 17 on ``PATH`` or
    ``JAVA_HOME``.
    """
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise RuntimeError(
            "pyspark 未安装。L1 去重需要 `pip install -e \".[scale]\"` 并提供 JDK 17。"
        ) from exc

    builder = (
        SparkSession.builder.appName("cde-scale-L1-dedup")
        .master(config.master)
        .config("spark.driver.memory", config.driver_memory)
        .config("spark.executor.memory", config.executor_memory)
        .config("spark.sql.shuffle.partitions", str(config.shuffle_partitions))
        .config("spark.sql.adaptive.enabled", "false")
        .config(
            "spark.sql.parquet.enableVectorizedReader",
            "true" if config.parquet_vectorized_reader else "false",
        )
        .config("spark.sql.parquet.columnarReaderBatchSize", str(config.parquet_batch_size))
        .config("spark.ui.enabled", "false")
        # EventLog 是 Spill 指标的唯一来源，必须开
        .config("spark.eventLog.enabled", "true")
    )
    # EventLog 目录必须**总是**显式设置：只打开 `spark.eventLog.enabled` 而不给 dir 时，
    # Spark 会回落到默认的 /tmp/spark-events；该目录不存在时 SparkContext 直接构造失败
    # （FileNotFoundException，实测踩到）。这里统一解析并创建目录。
    target = (
        Path(eventlog_dir).resolve()
        if eventlog_dir is not None
        else Path(tempfile.gettempdir()) / f"spark-events-{os.getpid()}"
    )
    target.mkdir(parents=True, exist_ok=True)
    builder = builder.config("spark.eventLog.dir", target.as_uri())
    return builder.getOrCreate()


# --------------------------------------------------------------------------- #
# 输出收养
# --------------------------------------------------------------------------- #
def adopt_spark_output(spark_out: Path, output_dir: Path) -> list[ShardRecord]:
    """Turn Spark's ``part-*.parquet`` files into our ``shard_XXXXX`` + ``.done`` layout.

    顺序与 `commit_shard` 一致：先落 parquet，再算 SHA-256，最后写 ``.done``。
    Spark 自己的写入是原子的（先写 `_temporary` 再 rename），所以这里改名即可，
    不需要重写文件内容。
    """
    spark_out = Path(spark_out)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parts = sorted(
        path
        for path in spark_out.iterdir()
        if path.is_file() and _PART_FILE_RE.match(path.name)
    )
    records: list[ShardRecord] = []
    for index, part in enumerate(parts):
        parquet_path, _, done_path = shard_paths(output_dir, index)
        shutil.move(str(part), str(parquet_path))
        record = ShardRecord(
            index=index,
            rows=int(part_row_count(parquet_path)),
            size_bytes=parquet_path.stat().st_size,
            sha256=sha256_file(parquet_path),
            schema_version=SCHEMA_VERSION,
            writer="spark-adopted",
        )
        atomic_write_text(done_path, record.to_json() + "\n")
        records.append(record)
    return records


def part_row_count(parquet_path: Path) -> int:
    """Return the row count of a parquet file (metadata only, no scan)."""
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(parquet_path).metadata.num_rows)


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
@dataclass
class DedupResult:
    """L1 去重结果与观测值。"""

    shard_records: list[ShardRecord] = field(default_factory=list)
    rows_in: int = 0
    rows_after_dedup: int = 0
    rows_after_truncation: int = 0
    rows_out: int = 0
    elapsed_sec: float = 0.0
    spill: SpillMetrics = field(default_factory=SpillMetrics)
    eventlog_dir: str | None = None
    note: str = ""

    @property
    def duplicates_removed(self) -> int:
        """Rows dropped by exact dedup."""
        return max(self.rows_in - self.rows_after_dedup, 0)

    @property
    def truncated(self) -> int:
        """Rows dropped by repo-level truncation."""
        return max(self.rows_after_dedup - self.rows_after_truncation, 0)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for the stage manifest and report 02."""
        return {
            "rows_in": self.rows_in,
            "rows_after_dedup": self.rows_after_dedup,
            "rows_after_truncation": self.rows_after_truncation,
            "rows_out": self.rows_out,
            "duplicates_removed": self.duplicates_removed,
            "truncated_by_repo_cap": self.truncated,
            "dedup_removal_rate": round(self.duplicates_removed / self.rows_in, 6)
            if self.rows_in
            else 0.0,
            "truncation_removal_rate": round(self.truncated / self.rows_in, 6)
            if self.rows_in
            else 0.0,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "documents_per_sec": round(self.rows_out / self.elapsed_sec, 1)
            if self.elapsed_sec > 0
            else None,
            "shards_out": len(self.shard_records),
            "spill": self.spill.as_dict(),
            "spill_occurred": self.spill.spilled,
            "eventlog_dir": self.eventlog_dir,
            "note": self.note,
        }


def list_input_parquet(input_dir: Path) -> list[str]:
    """Return the explicit parquet file list of a shard directory.

    Spark 读取目录时会把 `stage_manifest.json`、`.done` 也当成文件尝试解析，因此必须
    显式传文件列表而不是目录路径。

    **同时支持两种布局**：Stage 1 的产出是 ``part-00000/shard_00000.parquet`` 子目录结构，
    而早期/测试产物可能是顶层 ``shard_*.parquet``。只扫顶层会让 L1 直接报"没有 parquet 分片"。
    """
    directory = Path(input_dir)
    candidates = sorted(directory.glob(f"*{PARQUET_SUFFIX}"))
    for part in sorted(directory.glob("part-*")):
        if part.is_dir():
            candidates.extend(sorted(part.glob(f"*{PARQUET_SUFFIX}")))
    return [
        str(path)
        for path in candidates
        if path.is_file() and not path.name.endswith(DONE_SUFFIX)
    ]


def dedup_shards(
    input_dir: Path,
    output_dir: Path,
    *,
    config: SparkDedupConfig | None = None,
    session: Any = None,
) -> DedupResult:
    """Run L1 (exact dedup + repo truncation) and adopt the result into shard layout."""
    config = config or SparkDedupConfig()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list_input_parquet(input_dir)
    if not files:
        raise ValueError(f"{input_dir} 下没有 parquet 分片")

    eventlog_dir = Path(config.eventlog_dir) if config.eventlog_dir else output_dir / "_eventlog"
    own_session = session is None
    spark = session or build_session(config, eventlog_dir=eventlog_dir)

    started = time.perf_counter()
    try:
        from pyspark import StorageLevel
        from pyspark.sql import Window
        from pyspark.sql import functions as F

        frame = spark.read.parquet(*files)
        # rows_in 直接从我们的 .done 元数据求和 —— 省掉一次全表 scan（13 亿字节级）。
        rows_in = sum(
            record.rows for record in load_done_records(input_dir, verify=False).values()
        ) or None
        if rows_in is None:
            rows_in = int(frame.count())

        # ---- L1：精确去重 + 仓库级截断 ----
        # 决策只依赖小列；宽行（content）不参与 shuffle —— 见 low_memory_join 的文档。
        decision_cols = ["doc_id", "content_sha256", "repo_name", "lang", "size_bytes"]
        if config.low_memory_join:
            keys = frame.select(*decision_cols)
        else:
            keys = frame  # 朴素路径：整行进 shuffle（6 GB 下会 OOM，留作对照实验）

        if config.enable_exact_dedup:
            keys = keys.dropDuplicates(["content_sha256"])
        keys = keys.persist(StorageLevel.MEMORY_AND_DISK)
        rows_after_dedup = int(keys.count())

        if config.enable_repo_truncation:
            window = Window.partitionBy("repo_name", "lang").orderBy(
                F.col("size_bytes").desc(), F.col("doc_id").asc()
            )
            keys = (
                keys.withColumn("_rank", F.row_number().over(window))
                .filter(F.col("_rank") <= config.repo_max_files)
                .drop("_rank")
            )

        if config.low_memory_join:
            kept_ids = keys.select("doc_id")
            rows_after_truncation = int(kept_ids.count())
            truncated = frame.join(kept_ids, on="doc_id", how="inner")
            keys.unpersist()
        else:
            truncated = keys
            rows_after_truncation = int(truncated.count())

        # ---- 落盘（先写 Spark 临时目录，再收养） ----
        staging = output_dir / _SPARK_STAGE_DIR
        if staging.exists():
            shutil.rmtree(staging)
        (
            truncated.repartition(config.output_partitions)
            .sortWithinPartitions("doc_id")
            .write.mode("overwrite")
            .parquet(str(staging))
        )
        records = adopt_spark_output(staging, output_dir)
        shutil.rmtree(staging, ignore_errors=True)
        rows_after_truncation = sum(record.rows for record in records)
    finally:
        if own_session:
            spark.stop()

    elapsed = time.perf_counter() - started
    spill = parse_eventlog(eventlog_dir)
    note = "" if spill.spilled else "未观测到 spill（内存充裕或数据量偏小）"
    return DedupResult(
        shard_records=records,
        rows_in=rows_in,
        rows_after_dedup=rows_after_dedup,
        rows_after_truncation=rows_after_truncation,
        rows_out=sum(record.rows for record in records),
        elapsed_sec=elapsed,
        spill=spill,
        eventlog_dir=str(eventlog_dir),
        note=note,
    )


# --------------------------------------------------------------------------- #
# 辅助：仓库文件数分布（用于校准 repo_max_files）
# --------------------------------------------------------------------------- #
def repo_file_count_distribution(
    input_dir: Path, *, sample_fraction: float = 1.0, session: Any = None
) -> dict[str, Any]:
    """Return the repo-level file-count distribution of a shard directory.

    `repo_max_files` 的默认 500 是**规范给的参考值，不是实测值**。上全量前先跑这个，
    看 p50/p90/p99/max 决定是否要调 —— 如果 p99 只有 40，那 500 等于没启用。
    """
    from pyspark.sql import functions as F

    files = list_input_parquet(input_dir)
    if not files:
        raise ValueError(f"{input_dir} 下没有 parquet 分片")
    spark = session or build_session(SparkDedupConfig())
    try:
        frame = spark.read.parquet(*files)
        if sample_fraction < 1.0:
            frame = frame.sample(fraction=sample_fraction, seed=42)
        counts = (
            frame.groupBy("repo_name", "lang").agg(F.count("*").alias("files"))
        )
        quantiles = counts.approxQuantile(
            "files", [0.5, 0.9, 0.99, 1.0], 0.01
        )
        return {
            "repos": int(counts.count()),
            "p50": quantiles[0] if len(quantiles) > 0 else 0,
            "p90": quantiles[1] if len(quantiles) > 1 else 0,
            "p99": quantiles[2] if len(quantiles) > 2 else 0,
            "max": quantiles[3] if len(quantiles) > 3 else 0,
        }
    finally:
        if session is None:
            spark.stop()


__all__ = [
    "DEFAULT_DRIVER_MEMORY",
    "DEFAULT_REPO_MAX_FILES",
    "DEFAULT_SHUFFLE_PARTITIONS",
    "DedupResult",
    "SparkDedupConfig",
    "SpillMetrics",
    "adopt_spark_output",
    "build_session",
    "dedup_shards",
    "list_input_parquet",
    "parse_eventlog",
    "part_row_count",
    "repo_file_count_distribution",
]
