"""Stage 0：多语言分片摄入与幂等容错（设计规范 §3.2）。

职责边界
--------
本模块只做三件事：**发现原始分片 → 逐行转换成 `CodeFileRecord` → 原子提交**。
清洗（Stage 1）、去重（Stage 2）一概不碰。这样 Stage 0 的失败面最小：它要么产出
一条合法的 `CodeFileRecord`，要么明确记一笔"为什么没产出"，不存在"改坏了"的中间态。

设计要点
--------
1. **数据源可注入**。线上用 :class:`HuggingFaceParquetSource` 拉 ``bigcode/starcoderdata``
   （gated，需 ``HF_TOKEN``，支持 ``HF_ENDPOINT`` 镜像）；测试用
   :class:`LocalParquetSource` 读本地目录。转换逻辑只有一份，因此「本地测过的转换」
   与「线上跑的转换」是同一段代码。
2. **分片级失败隔离**（规范 §6.2 第 3 条）。单个分片读取失败只让**这一片**失败并计入
   `IngestResult.failed`，整轮摄入继续。个别奇葩文件永远不该拖垮批处理。
3. **分片级重试**。失败后按指数退避整片重试；因为提交是原子的，重试（甚至重跑整个
   Stage）都不会产生半成品。
4. **脏数据计数器**。空内容、超大文件、异常类型、非 UTF-8 字节、缺失字段全部逐项计数，
   直接进 ``stage_manifest.json`` 的 ``metrics.extra``，供报告 01 的漏斗分母使用。

关于分片粒度的取舍
------------------
Stage 0 采用 **一个输入分片对应一个输出分片**（1:1）。原因是恢复的判定单元必须是
"可独立跳过的工作单元"，而 starcoderdata 的单个 parquet 文件就是天然的工作单元。
副作用是 Stage 0 输出分片通常大于规范 §3.1 的「50,000 行 / ~128MB」建议值——那里
的粒度建议真正生效的地方是 **Stage 1**：DataTrove 会按 ``tasks=N_shards`` 重新切分，
所以 50k/128MB 由 Stage 1 落实，Stage 0 不为它牺牲恢复粒度。
"""

from __future__ import annotations

import os
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pyarrow.parquet as pq

from src.scale.schemas import (
    ALLOWED_LANGUAGES,
    SCHEMA_VERSION,
    StageInput,
    StageManifest,
    hash_content,
    make_doc_id,
    strip_metadata_prefix,
)
from src.scale.sharded_io import (
    ShardRecord,
    build_stage_manifest,
    commit_shard,
    load_done_records,
    shards_to_outputs,
    write_stage_manifest,
)

# --------------------------------------------------------------------------- #
# 数据源规格（规范 §0.1 的实测修正值）
# --------------------------------------------------------------------------- #
DEFAULT_HF_PATH = "bigcode/starcoderdata"
DEFAULT_HF_ENDPOINT = "https://hf-mirror.com"

#: 单条内容上限。超过它的文件不可能是有价值的代码，且会撑爆分片与下游内存。
MAX_CONTENT_BYTES = 2 * 1024 * 1024

#: 单批读取行数。控制内存驻留。
INGEST_BATCH_SIZE = 10_000

#: 分片级重试次数与指数退避基数（秒）。
MAX_ATTEMPTS = 3
BACKOFF_BASE_SEC = 2.0

#: 预检的磁盘余量门槛（规范 §6.2 第 2 条建议 < 30GB 预警）。
MIN_FREE_DISK_GB = 30.0


@dataclass(frozen=True)
class LangSource:
    """一种语言的原始数据源规格。

    ``available_shards`` 只用于报告（"59 片里取了 24 片"），实际取几片由 ``num_shards``
    决定；文件与行数一律以流式读取时的**实测值**为准（规范 §3.2）。
    """

    lang: str
    data_dir: str
    num_shards: int
    available_shards: int

    def __post_init__(self) -> None:
        if self.lang not in ALLOWED_LANGUAGES:
            raise ValueError(f"unsupported language {self.lang!r}")
        if self.num_shards <= 0:
            raise ValueError(f"num_shards must be positive, got {self.num_shards}")
        if self.num_shards > self.available_shards:
            raise ValueError(
                f"{self.lang}: 需要 {self.num_shards} 片但只有 {self.available_shards} 片"
            )


#: 默认三语言子集：Python 24/59（≈9.4GB）+ JS 20/65（≈7.7GB）+ C++ 16/48（≈5.5GB）。
DEFAULT_LANG_SOURCES: tuple[LangSource, ...] = (
    LangSource("python", "python", num_shards=24, available_shards=59),
    LangSource("javascript", "javascript", num_shards=20, available_shards=65),
    LangSource("cpp", "cpp", num_shards=16, available_shards=48),
)


# --------------------------------------------------------------------------- #
# 原始分片与数据源抽象
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SourceShard:
    """一个输入分片（线上是 HF 仓库里的一个 parquet，测试时是本地一个文件）。"""

    lang: str
    index: int
    name: str
    uri: str


class ShardSource(Protocol):
    """数据源协议：能列出分片、能按批读取。"""

    def list_shards(self) -> list[SourceShard]:
        """Return every input shard to ingest, in a deterministic order."""
        ...

    def open_batches(
        self, shard: SourceShard, *, batch_size: int
    ) -> Iterator[list[dict[str, Any]]]:
        """Yield ``shard`` as batches of raw rows."""
        ...


class LocalParquetSource:
    """从本地目录读取原始分片，供离线单测与"已下载"场景使用。

    目录约定与 starcoderdata 一致：``<root>/<data_dir>/*.parquet``。
    """

    def __init__(
        self,
        root: Path,
        *,
        lang_sources: Sequence[LangSource] = DEFAULT_LANG_SOURCES,
        data_dirs: Mapping[str, str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.lang_sources = tuple(lang_sources)
        self.data_dirs = dict(data_dirs or {})

    def list_shards(self) -> list[SourceShard]:
        shards: list[SourceShard] = []
        for spec in self.lang_sources:
            subdir = self.root / self.data_dirs.get(spec.lang, spec.data_dir)
            if not subdir.is_dir():
                continue
            files = sorted(subdir.glob("*.parquet"))[: spec.num_shards]
            for index, path in enumerate(files):
                shards.append(
                    SourceShard(
                        lang=spec.lang, index=index, name=path.name, uri=str(path)
                    )
                )
        return shards

    def open_batches(
        self, shard: SourceShard, *, batch_size: int
    ) -> Iterator[list[dict[str, Any]]]:
        parquet_file = pq.ParquetFile(shard.uri)
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            yield batch.to_pylist()


class HuggingFaceParquetSource:
    """从 ``bigcode/starcoderdata``（或任意同布局数据集）流式拉取分片。

    该数据集是 ``gated: "auto"``，必须在网页接受条款并提供 ``HF_TOKEN``，
    否则返回 401（规范 §0.1）。国内环境建议设置
    ``HF_ENDPOINT=https://hf-mirror.com``。

    ``huggingface_hub`` 与 ``datasets`` 都**懒加载**，使 CI（只装 ``.[dev]``）
    仍能 import 本模块并用 :class:`LocalParquetSource` 跑测试。
    """

    def __init__(
        self,
        *,
        hf_path: str = DEFAULT_HF_PATH,
        lang_sources: Sequence[LangSource] = DEFAULT_LANG_SOURCES,
        token: str | None = None,
        revision: str | None = None,
        cache_dir: Path | None = None,
        endpoint: str | None = None,
    ) -> None:
        self.hf_path = hf_path
        self.lang_sources = tuple(lang_sources)
        self.token = token or _hf_token_from_env()
        self.revision = revision
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.endpoint = endpoint or os.environ.get("HF_ENDPOINT") or DEFAULT_HF_ENDPOINT

    def _hub(self) -> Any:
        """Import ``huggingface_hub`` lazily and pin the endpoint."""
        if self.endpoint:
            os.environ.setdefault("HF_ENDPOINT", self.endpoint)
        try:
            import huggingface_hub
        except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
            raise RuntimeError(
                "huggingface_hub 未安装。线上摄入请执行 `pip install -e \".[scale]\"`，"
                "或先把分片下载到本地再用 LocalParquetSource。"
            ) from exc
        return huggingface_hub

    def list_shards(self) -> list[SourceShard]:
        hub = self._hub()
        files = hub.list_repo_files(
            self.hf_path, repo_type="dataset", revision=self.revision, token=self.token
        )
        by_dir: dict[str, list[str]] = {}
        for path in files:
            by_dir.setdefault(path.rsplit("/", 1)[0] if "/" in path else "", []).append(
                path
            )

        shards: list[SourceShard] = []
        for spec in self.lang_sources:
            candidates = sorted(
                path for path in by_dir.get(spec.data_dir, []) if path.endswith(".parquet")
            )
            selected = candidates[: spec.num_shards]
            if len(selected) < spec.num_shards:
                raise RuntimeError(
                    f"{spec.lang}: 期望 {spec.num_shards} 片，"
                    f"仓库 {self.hf_path}/{spec.data_dir} 下只有 {len(candidates)} 片"
                )
            for index, path in enumerate(selected):
                shards.append(
                    SourceShard(
                        lang=spec.lang,
                        index=index,
                        name=path.rsplit("/", 1)[-1],
                        uri=path,
                    )
                )
        return shards

    def open_batches(
        self, shard: SourceShard, *, batch_size: int
    ) -> Iterator[list[dict[str, Any]]]:
        hub = self._hub()
        local_path = hub.hf_hub_download(
            self.hf_path,
            shard.uri,
            repo_type="dataset",
            revision=self.revision,
            token=self.token,
            cache_dir=str(self.cache_dir) if self.cache_dir else None,
        )
        parquet_file = pq.ParquetFile(local_path)
        for batch in parquet_file.iter_batches(batch_size=batch_size):
            yield batch.to_pylist()


def _hf_token_from_env() -> str | None:
    """Return the HF token from the environment, if any."""
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        value = os.environ.get(key)
        if value and value.strip():
            return value.strip()
    return None


# --------------------------------------------------------------------------- #
# 字段映射与脏数据处理
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FieldMapping:
    """原始列名 → `CodeFileRecord` 字段的映射。

    ``bigcode/starcoderdata`` 的列集合在不同版本间略有出入（例如 license 列名可能是
    ``max_stars_repo_licenses`` 也可能不存在），因此后三个字段都接受**候选列名序列**，
    按顺序取第一个存在的。取不到时留空并计入 ``missing_fields``，让报告能如实说明
    "有多少文档没有溯源路径 / 没有协议声明"，而不是假装字段齐全。
    """

    content: str = "content"
    repo_name: tuple[str, ...] = ("max_stars_repo_name", "repo_name")
    repo_path: tuple[str, ...] = ("max_stars_repo_path", "path")
    license: tuple[str, ...] = ("max_stars_repo_licenses", "license")


DEFAULT_FIELD_MAPPING = FieldMapping()


@dataclass
class IngestStats:
    """摄入过程的逐项计数器（报告 01 的漏斗分母来源）。"""

    rows_read: int = 0
    rows_written: int = 0
    dropped_empty: int = 0
    dropped_oversized: int = 0
    dropped_error: int = 0
    decoded_bytes: int = 0
    coerced_type: int = 0
    missing_fields: Counter = field(default_factory=Counter)
    per_lang: Counter = field(default_factory=Counter)
    #: 剥掉了 <reponame>/<filename>/<gh_stars> 元数据头的文档数（约 36%，非淘汰）。
    stripped_metadata_prefix: int = 0
    attempt_failures: int = 0

    def merge(self, other: IngestStats) -> None:
        """Fold ``other`` into this instance (used to drop failed-attempt stats)."""
        self.rows_read += other.rows_read
        self.rows_written += other.rows_written
        self.dropped_empty += other.dropped_empty
        self.dropped_oversized += other.dropped_oversized
        self.dropped_error += other.dropped_error
        self.decoded_bytes += other.decoded_bytes
        self.coerced_type += other.coerced_type
        self.stripped_metadata_prefix += other.stripped_metadata_prefix
        self.attempt_failures += other.attempt_failures
        self.missing_fields.update(other.missing_fields)
        self.per_lang.update(other.per_lang)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for ``stage_manifest.metrics.extra``."""
        return {
            "rows_read": self.rows_read,
            "rows_written": self.rows_written,
            "dropped_empty": self.dropped_empty,
            "dropped_oversized": self.dropped_oversized,
            "dropped_error": self.dropped_error,
            "decoded_bytes": self.decoded_bytes,
            "coerced_type": self.coerced_type,
            "stripped_metadata_prefix": self.stripped_metadata_prefix,
            "attempt_failures": self.attempt_failures,
            "missing_fields": dict(self.missing_fields),
            "per_lang": dict(self.per_lang),
        }


def _first_value(row: Mapping[str, Any], keys: Sequence[str]) -> tuple[Any, str | None]:
    """Return the first present, non-null value among ``keys`` and the key it came from.

    A **blank string counts as present**: for ``content`` a whitespace-only cell means
    "empty document" (dropped via :attr:`IngestStats.dropped_empty`), not "the column
    is absent", and conflating the two would inflate the ``missing_fields`` line in the
    funnel table. Only an absent key or a ``None`` cell is reported as missing.
    """
    for key in keys:
        if key not in row:
            continue
        value = row[key]
        if value is None:
            continue
        return value, key
    return None, None


def _as_text(value: Any, stats: IngestStats) -> str:
    """Coerce a raw cell into ``str``, counting byte decoding and type coercion.

    ``None`` maps to ``""`` **without** touching :attr:`IngestStats.coerced_type`:
    an absent field is accounted for in ``missing_fields``, so counting it again as a
    type coercion would double count the same badness in the funnel table.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray)):
        stats.decoded_bytes += 1
        return bytes(value).decode("utf-8", errors="replace")
    stats.coerced_type += 1
    return str(value)


def _as_license(value: Any) -> str:
    """Normalise a licence cell, which may arrive as a string or a list of strings."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        for item in value:
            text = str(item).strip()
            if text:
                return text
        return ""
    return str(value).strip()


def convert_row(
    row: Mapping[str, Any],
    *,
    lang: str,
    shard_index: int,
    row_index: int,
    mapping: FieldMapping = DEFAULT_FIELD_MAPPING,
    stats: IngestStats,
    max_content_bytes: int = MAX_CONTENT_BYTES,
) -> dict[str, Any] | None:
    """Convert one raw row into a ``CodeFileRecord``-shaped dict, or None if unusable.

    Returning ``None`` is the *normal* path for junk rows: empty content and absurdly
    large content are counted and skipped, never raised.
    """
    stats.rows_read += 1
    try:
        content, content_key = _first_value(row, (mapping.content,))
        if content_key is None:
            stats.missing_fields[mapping.content] += 1
            stats.dropped_empty += 1
            return None

        text = _as_text(content, stats)
        if not text.strip():
            stats.dropped_empty += 1
            return None

        # 剥掉数据集自带的 <reponame>/<filename>/<gh_stars> 元数据头：它不是代码，
        # 且会让 tree-sitter 整篇判错（实测 JS 因此被 R4 误杀一半）。
        text, stripped_chars = strip_metadata_prefix(text)
        if stripped_chars:
            stats.stripped_metadata_prefix += 1
        if not text.strip():
            stats.dropped_empty += 1
            return None

        payload_size = len(text.encode("utf-8"))
        if payload_size > max_content_bytes:
            stats.dropped_oversized += 1
            return None

        repo_name_value, repo_name_key = _first_value(row, mapping.repo_name)
        if repo_name_key is None:
            stats.missing_fields[mapping.repo_name[0]] += 1
        repo_path_value, repo_path_key = _first_value(row, mapping.repo_path)
        if repo_path_key is None:
            stats.missing_fields[mapping.repo_path[0]] += 1
        license_value, license_key = _first_value(row, mapping.license)
        if license_key is None:
            stats.missing_fields[mapping.license[0]] += 1

        stats.rows_written += 1
        stats.per_lang[lang] += 1
        return {
            "doc_id": make_doc_id(lang, shard_index, row_index),
            "lang": lang,
            "content": text,
            "repo_name": _as_text(repo_name_value, stats).strip(),
            "repo_path": _as_text(repo_path_value, stats).strip(),
            "license": _as_license(license_value).lower(),
            "size_bytes": payload_size,
            "content_sha256": hash_content(text),
            "ast_metrics_json": "{}",
            "quality_score": float("nan"),
            "cluster_id": None,
        }
    except Exception:  # noqa: BLE001 - 单行异常绝不允许拖垮整片
        stats.dropped_error += 1
        return None


# --------------------------------------------------------------------------- #
# 摄入执行
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class IngestShardOutcome:
    """一个分片的结局：committed / skipped / failed。"""

    shard: SourceShard
    global_index: int
    status: str
    rows: int = 0
    attempts: int = 1
    error: str | None = None
    record: ShardRecord | None = None


@dataclass
class IngestResult:
    """整轮摄入的结果。"""

    outcomes: list[IngestShardOutcome] = field(default_factory=list)
    stats: IngestStats = field(default_factory=IngestStats)

    @property
    def committed(self) -> list[IngestShardOutcome]:
        return [item for item in self.outcomes if item.status == "committed"]

    @property
    def skipped(self) -> list[IngestShardOutcome]:
        return [item for item in self.outcomes if item.status == "skipped"]

    @property
    def failed(self) -> list[IngestShardOutcome]:
        return [item for item in self.outcomes if item.status == "failed"]

    @property
    def rows_written(self) -> int:
        return self.stats.rows_written

    def records(self) -> list[ShardRecord]:
        """Return committed shard records (for stage manifest outputs)."""
        return [item.record for item in self.committed if item.record is not None]

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for reports."""
        return {
            "shards_total": len(self.outcomes),
            "shards_committed": len(self.committed),
            "shards_skipped": len(self.skipped),
            "shards_failed": len(self.failed),
            "failed_shards": [
                {"lang": item.shard.lang, "index": item.shard.index, "error": item.error}
                for item in self.failed
            ],
            **self.stats.as_dict(),
        }


def _global_offsets(shards: Sequence[SourceShard]) -> dict[tuple[str, int], int]:
    """Map ``(lang, per-language index)`` to a globally unique output shard index.

    Output file names must not collide across languages, while ``doc_id`` keeps the
    **per-language** index (``python_00007_000042`` reads as "the 8th python shard"),
    which is what a human reading a report expects.
    """
    ordered = [
        shard for lang in ALLOWED_LANGUAGES for shard in shards if shard.lang == lang
    ]
    known = {(shard.lang, shard.index) for shard in ordered}
    ordered.extend(
        shard for shard in shards if (shard.lang, shard.index) not in known
    )
    return {
        (shard.lang, shard.index): position for position, shard in enumerate(ordered)
    }


def _iter_converted_rows(
    source: ShardSource,
    shard: SourceShard,
    *,
    mapping: FieldMapping,
    stats: IngestStats,
    batch_size: int,
    max_content_bytes: int,
    max_rows: int | None,
) -> Iterator[dict[str, Any]]:
    """Yield converted rows for ``shard``, counting junk as it goes."""
    emitted = 0
    for batch in source.open_batches(shard, batch_size=batch_size):
        for row in batch:
            converted = convert_row(
                row,
                lang=shard.lang,
                shard_index=shard.index,
                row_index=emitted,
                mapping=mapping,
                stats=stats,
                max_content_bytes=max_content_bytes,
            )
            if converted is None:
                continue
            yield converted
            emitted += 1
            if max_rows is not None and emitted >= max_rows:
                return


def ingest_shards(
    source: ShardSource,
    output_dir: Path,
    *,
    resume: bool = True,
    mapping: FieldMapping = DEFAULT_FIELD_MAPPING,
    batch_size: int = INGEST_BATCH_SIZE,
    max_content_bytes: int = MAX_CONTENT_BYTES,
    max_rows_per_shard: int | None = None,
    max_attempts: int = MAX_ATTEMPTS,
    backoff_base: float = BACKOFF_BASE_SEC,
    sleep: Callable[[float], None] = time.sleep,
) -> IngestResult:
    """Ingest every shard from ``source`` into ``output_dir``.

    Failures are isolated per shard: a shard that raises after ``max_attempts`` is
    recorded in :attr:`IngestResult.failed` and the run continues with the next one.
    With ``resume=True`` any shard whose ``.done`` is present and valid is skipped
    without being read at all.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shards = source.list_shards()
    offsets = _global_offsets(shards)
    existing = load_done_records(output_dir) if resume else {}

    result = IngestResult()
    for shard in shards:
        global_index = offsets[(shard.lang, shard.index)]
        if global_index in existing:
            record = existing[global_index]
            result.outcomes.append(
                IngestShardOutcome(
                    shard=shard,
                    global_index=global_index,
                    status="skipped",
                    rows=record.rows,
                    record=record,
                )
            )
            continue

        attempt = 0
        last_error: Exception | None = None
        while attempt < max_attempts:
            attempt += 1
            attempt_stats = IngestStats()
            try:
                rows = _iter_converted_rows(
                    source,
                    shard,
                    mapping=mapping,
                    stats=attempt_stats,
                    batch_size=batch_size,
                    max_content_bytes=max_content_bytes,
                    max_rows=max_rows_per_shard,
                )
                record = commit_shard(output_dir, global_index, rows)
            except Exception as exc:  # noqa: BLE001 - 分片级隔离，见模块文档
                last_error = exc
                result.stats.attempt_failures += 1
                if attempt < max_attempts:
                    # 指数退避：base×1, base×2, base×4 …
                    sleep(backoff_base * (2 ** (attempt - 1)))
                continue

            result.stats.merge(attempt_stats)
            result.outcomes.append(
                IngestShardOutcome(
                    shard=shard,
                    global_index=global_index,
                    status="committed",
                    rows=record.rows,
                    attempts=attempt,
                    record=record,
                )
            )
            break
        else:
            result.outcomes.append(
                IngestShardOutcome(
                    shard=shard,
                    global_index=global_index,
                    status="failed",
                    attempts=attempt,
                    error=f"{type(last_error).__name__}: {last_error}",
                )
            )
    return result


def build_ingest_manifest(
    result: IngestResult,
    output_dir: Path,
    *,
    source_description: Mapping[str, Any],
    elapsed_sec: float,
    inputs: Sequence[StageInput] = (),
) -> StageManifest:
    """Assemble the Stage 0 ``stage_manifest.json`` payload."""
    return build_stage_manifest(
        "stage0_ingest",
        config={"schema_version": SCHEMA_VERSION, "source": dict(source_description)},
        elapsed_sec=elapsed_sec,
        inputs=list(inputs),
        outputs=shards_to_outputs(result.records(), output_dir),
        rows_in=result.stats.rows_read,
        rows_out=result.stats.rows_written,
        extra=result.summary(),
    )


def write_ingest_manifest(
    result: IngestResult,
    output_dir: Path,
    *,
    source_description: Mapping[str, Any],
    elapsed_sec: float,
    inputs: Sequence[StageInput] = (),
) -> Path:
    """Build and atomically write the Stage 0 stage manifest."""
    manifest = build_ingest_manifest(
        result,
        output_dir,
        source_description=source_description,
        elapsed_sec=elapsed_sec,
        inputs=inputs,
    )
    return write_stage_manifest(output_dir, manifest)


# --------------------------------------------------------------------------- #
# 预检（Preflight Gate，规范 §6.2 第 2 条）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PreflightIssue:
    """A single preflight finding."""

    level: str
    code: str
    message: str


def disk_free_gb(path: Path) -> float:
    """Return free space in GiB for the filesystem holding ``path``.

    Walks up to the nearest existing ancestor so it can be called before the output
    directory is created.
    """
    target = Path(path).resolve()
    for candidate in (target, *target.parents):
        if candidate.exists():
            usage = shutil.disk_usage(candidate)
            return round(usage.free / (1024**3), 2)
    return 0.0


def preflight_ingest(
    output_dir: Path,
    *,
    min_free_gb: float = MIN_FREE_DISK_GB,
    require_hf_token: bool = False,
) -> list[PreflightIssue]:
    """Check the things that make a two hour ingest fail at minute 90.

    Returns findings instead of raising, so the CLI can print all of them at once.
    A finding with ``level == "error"`` means "do not start".
    """
    issues: list[PreflightIssue] = []
    free_gb = disk_free_gb(output_dir)
    if free_gb < min_free_gb:
        issues.append(
            PreflightIssue(
                level="error",
                code="disk_low",
                message=(
                    f"可用磁盘 {free_gb} GB 低于门槛 {min_free_gb} GB，"
                    f"摄入会被中途写满：{output_dir}"
                ),
            )
        )
    if require_hf_token and _hf_token_from_env() is None:
        issues.append(
            PreflightIssue(
                level="error",
                code="hf_token_missing",
                message=(
                    "bigcode/starcoderdata 为 gated 数据集，未检测到 HF_TOKEN。"
                    "请先在数据集页面接受条款并导出 HF_TOKEN。"
                ),
            )
        )
    endpoint = os.environ.get("HF_ENDPOINT")
    if require_hf_token and not endpoint:
        issues.append(
            PreflightIssue(
                level="warning",
                code="hf_endpoint_unset",
                message=(
                    "未设置 HF_ENDPOINT，国内网络建议 HF_ENDPOINT=https://hf-mirror.com"
                ),
            )
        )
    return issues


def has_blocking_issue(issues: Sequence[PreflightIssue]) -> bool:
    """Return True when any finding forbids starting the run."""
    return any(issue.level == "error" for issue in issues)


__all__ = [
    "DEFAULT_FIELD_MAPPING",
    "DEFAULT_HF_ENDPOINT",
    "DEFAULT_HF_PATH",
    "DEFAULT_LANG_SOURCES",
    "HuggingFaceParquetSource",
    "IngestResult",
    "IngestShardOutcome",
    "IngestStats",
    "LangSource",
    "LocalParquetSource",
    "PreflightIssue",
    "ShardSource",
    "SourceShard",
    "build_ingest_manifest",
    "convert_row",
    "disk_free_gb",
    "has_blocking_issue",
    "ingest_shards",
    "preflight_ingest",
    "write_ingest_manifest",
]
