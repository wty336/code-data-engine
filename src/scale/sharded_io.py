"""流式分片读写、原子提交、内容寻址清单与断点续跑（设计规范 §3.2）。

核心承诺只有一条：**任何一个分片要么完整落盘且带 ``.done``，要么完全不存在。**
中间态（写到一半的 ``.tmp``、被原子替换但还没写 ``.done`` 的孤儿 parquet）在下次
启动时一律清理重写。这条承诺让 Stage 0 的 ``kill -9`` 重跑可以收敛到逐字节一致的
输出——这是规范 §1.2 验收项 2 的硬指标。

提交顺序（顺序本身就是契约）::

    rows → shard_XXXXX.parquet.tmp
         → fsync(文件)
         → os.replace(tmp, shard_XXXXX.parquet)     # 原子可见
         → fsync(目录)
         → shard_XXXXX.done                         # 最后一步，缺失即视为未完成

`.done` 里**不写时间戳**：它是内容的事实陈述（行数、字节数、SHA-256、schema 版本），
同一份输入重跑必须产出同一个 `.done`。需要时间的部分全部放进
``stage_manifest.json``（那里的时间戳本来就是不可复现的观测值），两类文件职责分离，
才使得「重跑后逐字节一致」可以被测试断言。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.common.repro import get_git_commit, sha256_file
from src.scale.schemas import (
    CODE_FILE_RECORD_ARROW_SCHEMA,
    SCHEMA_VERSION,
    StageInput,
    StageManifest,
    StageMetrics,
    StageOutput,
    config_hash,
    utc_now_iso,
)

#: 分片文件名前缀与后缀。
SHARD_STEM = "shard"
PARQUET_SUFFIX = ".parquet"
TMP_SUFFIX = ".parquet.tmp"
DONE_SUFFIX = ".done"
STAGE_MANIFEST_NAME = "stage_manifest.json"

#: 单分片目标规模（规范 §3.1：「每片目标 50,000 行或 ~128MB」）。
SHARD_TARGET_ROWS = 50_000
SHARD_TARGET_BYTES = 128 * 1024 * 1024

#: Parquet 压缩算法（规范 §3.1 要求 ``zstd``）。
PARQUET_COMPRESSION = "zstd"

#: 每次 ``write_table`` 的行数。控制内存驻留，同时让 row group 布局可复现。
WRITE_CHUNK_ROWS = 10_000

#: 读取分片时的默认批大小。
READ_BATCH_SIZE = 4_096

_SHARD_NAME_RE = re.compile(rf"^{SHARD_STEM}_(\d{{5,}}){re.escape(PARQUET_SUFFIX)}$")

#: 记录 writer 版本进 `.done`，便于跨 pyarrow 版本时解释「字节为什么变了」。
#: 同一环境内重跑字节必然一致；跨版本不保证，故显式留痕。
WRITER_FINGERPRINT = f"pyarrow-{pa.__version__}"


# --------------------------------------------------------------------------- #
# 路径与命名
# --------------------------------------------------------------------------- #
def shard_name(index: int) -> str:
    """Return the canonical stem for shard ``index``, e.g. ``shard_00007``."""
    if index < 0:
        raise ValueError(f"shard index must be non-negative, got {index}")
    return f"{SHARD_STEM}_{index:05d}"


def shard_paths(shard_dir: Path, index: int) -> tuple[Path, Path, Path]:
    """Return ``(parquet_path, tmp_path, done_path)`` for shard ``index``."""
    stem = shard_name(index)
    directory = Path(shard_dir)
    return (
        directory / f"{stem}{PARQUET_SUFFIX}",
        directory / f"{stem}{TMP_SUFFIX}",
        directory / f"{stem}{DONE_SUFFIX}",
    )


def _index_from_name(name: str) -> int | None:
    """Parse the shard index out of a parquet file name, or return None."""
    match = _SHARD_NAME_RE.match(name)
    return int(match.group(1)) if match else None


# --------------------------------------------------------------------------- #
# 分片提交记录
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShardRecord:
    """A committed shard's content facts, mirrored into its ``.done`` file."""

    index: int
    rows: int
    size_bytes: int
    sha256: str
    schema_version: str = SCHEMA_VERSION
    writer: str = WRITER_FINGERPRINT

    def to_json(self) -> str:
        """Serialise with sorted keys so the same facts always produce the same bytes."""
        return json.dumps(
            {
                "shard_index": self.index,
                "rows": self.rows,
                "size_bytes": self.size_bytes,
                "sha256": self.sha256,
                "schema_version": self.schema_version,
                "writer": self.writer,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> ShardRecord:
        """Rebuild a record from a parsed ``.done`` payload."""
        return cls(
            index=int(payload["shard_index"]),
            rows=int(payload["rows"]),
            size_bytes=int(payload["size_bytes"]),
            sha256=str(payload["sha256"]),
            schema_version=str(payload.get("schema_version", "")),
            writer=str(payload.get("writer", "")),
        )


@dataclass(frozen=True)
class WriteResult:
    """Outcome of :func:`write_shards`."""

    committed: list[ShardRecord] = field(default_factory=list)
    skipped: list[int] = field(default_factory=list)

    @property
    def rows_written(self) -> int:
        """Total rows across newly committed shards."""
        return sum(record.rows for record in self.committed)

    @property
    def shards_written(self) -> int:
        """Number of newly committed shards."""
        return len(self.committed)


# --------------------------------------------------------------------------- #
# 原子写原语
# --------------------------------------------------------------------------- #
def _fsync_file(path: Path) -> None:
    """Best-effort ``fsync`` on ``path``.

    On Windows a read-only handle cannot always be fsynced; that only weakens
    durability on dev boxes, never correctness (the atomic rename still holds).
    The production target is Linux, where this is a real barrier.
    """
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _fsync_dir(directory: Path) -> None:
    """Best-effort ``fsync`` on a directory so a rename is durable (POSIX only)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (tmp + fsync + replace + dir fsync)."""
    tmp_path = path.with_name(path.name + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass
    os.replace(tmp_path, path)
    _fsync_dir(path.parent)


# --------------------------------------------------------------------------- #
# 写分片
# --------------------------------------------------------------------------- #
def _write_parquet_chunked(
    path: Path,
    rows: Iterable[dict[str, Any]],
    schema: pa.Schema,
    chunk_rows: int,
    compression: str,
) -> int:
    """Stream ``rows`` into a Parquet file at ``path``, returning the row count.

    Rows are flushed every ``chunk_rows`` so peak memory stays bounded regardless
    of shard size. Chunk boundaries are a pure function of position, which keeps
    the resulting row groups -- and therefore the file bytes -- reproducible.
    """
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    writer = pq.ParquetWriter(path, schema, compression=compression)
    written = 0
    chunk: list[dict[str, Any]] = []
    try:
        for row in rows:
            chunk.append(row)
            if len(chunk) >= chunk_rows:
                writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
                written += len(chunk)
                chunk = []
        if chunk:
            writer.write_table(pa.Table.from_pylist(chunk, schema=schema))
            written += len(chunk)
    finally:
        writer.close()
    return written


def commit_shard(
    shard_dir: Path,
    index: int,
    rows: Iterable[dict[str, Any]],
    *,
    schema: pa.Schema | None = None,
    compression: str = PARQUET_COMPRESSION,
    chunk_rows: int = WRITE_CHUNK_ROWS,
) -> ShardRecord:
    """Atomically commit shard ``index`` and return its content facts.

    Re-committing an existing index overwrites it; the caller is responsible for
    deciding *whether* to redo a shard (see :func:`load_done_records`).
    """
    shard_dir = Path(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)
    parquet_path, tmp_path, done_path = shard_paths(shard_dir, index)
    active_schema = schema or CODE_FILE_RECORD_ARROW_SCHEMA

    written = _write_parquet_chunked(
        tmp_path, rows, active_schema, chunk_rows, compression
    )
    _fsync_file(tmp_path)
    os.replace(tmp_path, parquet_path)
    _fsync_dir(shard_dir)

    record = ShardRecord(
        index=index,
        rows=written,
        size_bytes=parquet_path.stat().st_size,
        sha256=sha256_file(parquet_path),
    )
    atomic_write_text(done_path, record.to_json() + "\n")
    return record


def plan_shards(
    rows: Iterable[dict[str, Any]],
    *,
    target_rows: int = SHARD_TARGET_ROWS,
    target_bytes: int | None = SHARD_TARGET_BYTES,
) -> Iterator[list[dict[str, Any]]]:
    """Group ``rows`` into shard sized batches.

    A batch closes when it reaches ``target_rows`` **or** when the accumulated
    UTF-8 payload of the ``content`` column reaches ``target_bytes``. Both
    triggers depend only on position and content, never on wall-clock time, so
    the same input always yields the same shard boundaries -- which is exactly
    what makes resume-after-crash converge.
    """
    if target_rows <= 0:
        raise ValueError(f"target_rows must be positive, got {target_rows}")
    if target_bytes is not None and target_bytes <= 0:
        raise ValueError(f"target_bytes must be positive or None, got {target_bytes}")

    buffer: list[dict[str, Any]] = []
    payload_bytes = 0
    for row in rows:
        buffer.append(row)
        content = row.get("content")
        if target_bytes is not None and isinstance(content, str):
            payload_bytes += len(content.encode("utf-8"))
        if len(buffer) >= target_rows or (
            target_bytes is not None and payload_bytes >= target_bytes
        ):
            yield buffer
            buffer = []
            payload_bytes = 0
    if buffer:
        yield buffer


def write_shards(
    rows: Iterable[dict[str, Any]],
    shard_dir: Path,
    *,
    target_rows: int = SHARD_TARGET_ROWS,
    target_bytes: int | None = SHARD_TARGET_BYTES,
    start_index: int = 0,
    resume: bool = False,
    schema: pa.Schema | None = None,
    compression: str = PARQUET_COMPRESSION,
    chunk_rows: int = WRITE_CHUNK_ROWS,
) -> WriteResult:
    """Write ``rows`` as a series of atomically committed shards.

    With ``resume=True`` every index already present in a valid ``.done`` is
    skipped, so a run interrupted by ``kill -9`` reconverges to byte identical
    output on the next attempt. Resume assumes the **same input and config**;
    it reconciles interrupted work, it does not detect input drift (that is what
    ``StageManifest.content_address`` is for).
    """
    shard_dir = Path(shard_dir)
    committed_indexes: dict[int, ShardRecord] = (
        load_done_records(shard_dir) if resume else {}
    )
    result = WriteResult()
    for offset, batch in enumerate(
        plan_shards(rows, target_rows=target_rows, target_bytes=target_bytes)
    ):
        index = start_index + offset
        if index in committed_indexes:
            result.skipped.append(index)
            continue
        result.committed.append(
            commit_shard(
                shard_dir,
                index,
                batch,
                schema=schema,
                compression=compression,
                chunk_rows=chunk_rows,
            )
        )
    return result


# --------------------------------------------------------------------------- #
# 读分片与断点续跑
# --------------------------------------------------------------------------- #
def load_done_records(
    shard_dir: Path, *, verify: bool = True
) -> dict[int, ShardRecord]:
    """Return ``{index: ShardRecord}`` for every **valid** committed shard.

    A shard counts as valid only when its ``.done`` parses, its parquet exists, and
    -- with ``verify=True`` -- the parquet still hashes to the recorded SHA-256.
    Anything failing those checks is left out of the dict, so callers naturally
    treat it as "not done" and rewrite it. That is how silent disk corruption
    becomes a redo instead of a wrong result.
    """
    shard_dir = Path(shard_dir)
    records: dict[int, ShardRecord] = {}
    if not shard_dir.is_dir():
        return records
    for done_path in sorted(shard_dir.glob(f"{SHARD_STEM}_*{DONE_SUFFIX}")):
        try:
            payload = json.loads(done_path.read_text(encoding="utf-8"))
            record = ShardRecord.from_json(payload)
        except (OSError, ValueError, KeyError):
            continue
        parquet_path, _, _ = shard_paths(shard_dir, record.index)
        if not parquet_path.is_file():
            continue
        if verify and sha256_file(parquet_path) != record.sha256:
            continue
        records[record.index] = record
    return records


def clean_partial_shards(shard_dir: Path) -> list[int]:
    """Delete leftover ``.tmp`` files and orphan parquets (no ``.done``).

    Returns the sorted indexes whose parquet was removed. Call this once at the
    start of a resumable run: a crash between ``os.replace`` and the ``.done``
    write leaves a parquet whose completeness cannot be proven, so the safe move
    is to discard it and rewrite (the output is deterministic, so nothing is lost).
    """
    shard_dir = Path(shard_dir)
    if not shard_dir.is_dir():
        return []
    for tmp_path in shard_dir.glob(f"*{TMP_SUFFIX}"):
        tmp_path.unlink(missing_ok=True)
    removed: list[int] = []
    for parquet_path in sorted(shard_dir.glob(f"{SHARD_STEM}_*{PARQUET_SUFFIX}")):
        index = _index_from_name(parquet_path.name)
        if index is None:
            continue
        _, _, done_path = shard_paths(shard_dir, index)
        if not done_path.is_file():
            parquet_path.unlink(missing_ok=True)
            removed.append(index)
    return sorted(removed)


def iter_parquet_batches(
    path: Path, *, batch_size: int = READ_BATCH_SIZE
) -> Iterator[list[dict[str, Any]]]:
    """Yield ``path`` in row batches without ever loading the whole file."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    parquet_file = pq.ParquetFile(Path(path))
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        yield batch.to_pylist()


def read_shard_rows(path: Path) -> list[dict[str, Any]]:
    """Read a whole shard into memory. For tests and small shards only."""
    return list(pq.read_table(Path(path)).to_pylist())


def iter_shard_rows(
    shard_dir: Path,
    *,
    indexes: Iterable[int] | None = None,
    batch_size: int = READ_BATCH_SIZE,
) -> Iterator[dict[str, Any]]:
    """Stream rows from committed shards, skipping anything not marked done."""
    shard_dir = Path(shard_dir)
    selected = (
        sorted(indexes)
        if indexes is not None
        else sorted(load_done_records(shard_dir, verify=False))
    )
    for index in selected:
        parquet_path, _, _ = shard_paths(shard_dir, index)
        if not parquet_path.is_file():
            continue
        for batch in iter_parquet_batches(parquet_path, batch_size=batch_size):
            yield from batch


def count_shard_rows(shard_dir: Path) -> int:
    """Return the total row count across valid committed shards."""
    shard_dir = Path(shard_dir)
    total = 0
    for parquet_path in sorted(shard_dir.glob(f"{SHARD_STEM}_*{PARQUET_SUFFIX}")):
        total += pq.ParquetFile(parquet_path).metadata.num_rows
    return total


# --------------------------------------------------------------------------- #
# 峰值内存
# --------------------------------------------------------------------------- #
def reset_peak_rss() -> bool:
    """Reset the process's peak-RSS counter (Linux only); return whether it worked.

    `VmHWM` 是**单调不减**的高水位线：同一进程里先跑 A 再跑 B，B 读到的"峰值"至少等于 A 的。
    这会让"分阶段峰值内存"变得毫无意义（实测踩到：V1/V2 报了同一个数）。

    Linux ≥4.0 允许通过 `/proc/self/clear_refs` 写入 `5` 重置该计数。
    失败时返回 False，调用方必须自己处理（不能假装测到了）。
    """
    try:
        Path("/proc/self/clear_refs").write_text("5", encoding="ascii")
        return True
    except OSError:
        return False


def peak_rss_mb() -> float | None:
    """Return this process's peak resident set size in MiB, or None if unknown.

    Prefers the stdlib ``resource`` module (Linux/macOS, no extra dependency, so CI
    reports real numbers without installing ``psutil``); falls back to ``psutil``
    when ``resource`` is unavailable (Windows) and finally to ``None``.
    """
    try:
        import resource
    except ImportError:
        resource = None  # type: ignore[assignment]
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
        return round(peak / divisor, 1)
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / (1024 * 1024), 1)


# --------------------------------------------------------------------------- #
# 阶段清单
# --------------------------------------------------------------------------- #
def shard_dir_inputs(shard_dir: Path, *, name: str = "input") -> StageInput:
    """Describe a whole input shard directory as one :class:`StageInput`."""
    shard_dir = Path(shard_dir)
    records = load_done_records(shard_dir)
    return StageInput(
        name=name,
        path=str(shard_dir),
        sha256=shard_set_digest(records),
        rows=sum(record.rows for record in records.values()),
    )


def shard_set_digest(records: dict[int, ShardRecord]) -> str:
    """Return a single digest over a set of shard records (index order insensitive)."""
    payload = "|".join(
        f"{index}:{record.rows}:{record.sha256}"
        for index, record in sorted(records.items())
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def shards_to_outputs(
    records: Iterable[ShardRecord], shard_dir: Path, *, name: str = "output"
) -> list[StageOutput]:
    """Turn committed shard records into :class:`StageOutput` entries."""
    shard_dir = Path(shard_dir)
    return [
        StageOutput(
            name=f"{name}/{shard_name(record.index)}{PARQUET_SUFFIX}",
            path=str(shard_paths(shard_dir, record.index)[0]),
            sha256=record.sha256,
            rows=record.rows,
        )
        for record in sorted(records, key=lambda item: item.index)
    ]


def build_stage_manifest(
    stage: str,
    *,
    config: dict[str, Any],
    elapsed_sec: float,
    inputs: Iterable[StageInput] = (),
    outputs: Iterable[StageOutput] = (),
    rows_in: int | None = None,
    rows_out: int | None = None,
    extra: dict[str, Any] | None = None,
) -> StageManifest:
    """Assemble a :class:`StageManifest` from stage facts and measured metrics."""
    input_list = list(inputs)
    output_list = list(outputs)
    resolved_rows_in = (
        rows_in
        if rows_in is not None
        else sum(item.rows or 0 for item in input_list)
    )
    resolved_rows_out = (
        rows_out
        if rows_out is not None
        else sum(item.rows or 0 for item in output_list)
    )
    docs_per_sec = (
        round(resolved_rows_out / elapsed_sec, 2) if elapsed_sec > 0 else None
    )
    return StageManifest(
        stage=stage,
        schema_version=SCHEMA_VERSION,
        timestamp_utc=utc_now_iso(),
        git_commit=get_git_commit(),
        config_hash=config_hash(config),
        inputs=input_list,
        outputs=output_list,
        metrics=StageMetrics(
            elapsed_sec=round(elapsed_sec, 3),
            peak_rss_mb=peak_rss_mb(),
            docs_per_sec=docs_per_sec,
            rows_in=resolved_rows_in,
            rows_out=resolved_rows_out,
            extra=extra or {},
        ),
    )


def write_stage_manifest(stage_dir: Path, manifest: StageManifest) -> Path:
    """Write ``stage_manifest.json`` into ``stage_dir`` atomically and return its path."""
    stage_dir = Path(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / STAGE_MANIFEST_NAME
    atomic_write_text(path, manifest.to_json() + "\n")
    return path


def read_stage_manifest(path: Path) -> StageManifest:
    """Read a ``stage_manifest.json`` back into a :class:`StageManifest`."""
    return StageManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
