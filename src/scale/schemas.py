"""统一记录与清单契约：`CodeFileRecord` / `StageManifest`（设计规范 §3.1、§3.2）。

本模块是整条 V2 流水线**唯一的列契约**。Stage 0 摄入、Stage 1 清洗、Stage 2 去重、
Stage 3 打分、Stage 4 打包全部读写这一份 Arrow Schema；任何一处擅自增删列，
下游所有阶段都会静默错位。因此这里做两件事：

1. 把 Parquet 的物理布局钉死成 ``CODE_FILE_RECORD_ARROW_SCHEMA``（列名、顺序、类型、可空性）；
2. 提供一个轻量的 pydantic 模型做**边界校验**。

关于「为什么热路径不用 pydantic 逐行校验」
--------------------------------------------
`CodeFileRecord` 用于测试、单条往返和跨阶段交接这类边界场景。全量 150 万条文档的
清洗热路径不会逐行构造 pydantic 对象（每条几十微秒，累计就是分钟级），而是直接
构造 dict 交给 ``pyarrow.Table.from_pylist(rows, schema=...)`` —— 类型与列集合由
Arrow Schema 在批量层面强制，比逐行校验快两个数量级且同样严格。

关于 `content_sha256` 的归一化
--------------------------------
规范 §3.1 定义它是「**归一化文本**的 SHA-256」，供 L1 全局精确去重使用。归一化规则
必须全流水线唯一，否则同一份代码在不同阶段算出不同指纹，去重就会漏。规则定为：

* 统一换行符（``\\r\\n`` / ``\\r`` → ``\\n``）；
* 逐行去掉行尾空白（这是「格式化改动」最常见的形态）；
* 去掉首尾整体空白。

注意它**不**折叠行内空格（``a  b`` 与 ``a b`` 视为不同内容），因为代码里行内空格
可能是有语义的（对齐的字符串字面量、Makefile 式缩进）。
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, ClassVar

import pyarrow as pa
from pydantic import BaseModel, Field, field_validator

#: 支持的语言。与设计规范 §0.1 的三语言子集一致。
ALLOWED_LANGUAGES: tuple[str, ...] = ("python", "javascript", "cpp")

#: 记录契约版本。列结构发生**破坏性**变更时必须递增，`.done` 与 stage manifest 都会记录它。
SCHEMA_VERSION = "code-file-record/2.0"

#: Parquet 里 `quality_score` 尚未打分时的占位值（规范 §3.1：「初值 NaN」）。
#: 用 NaN 而不是 null，下游 `score < 2.2` 之类的数值筛选会自然排除未打分文档。
UNSCORED = float("nan")

#: 空的特征 JSON。Stage 0 还没做语法分析，但列不允许为 null，故给一个可解析的空对象。
EMPTY_AST_METRICS_JSON = "{}"

#: `CodeFileRecord` 的物理布局，逐列对应规范 §3.1 的表格顺序。
CODE_FILE_RECORD_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("lang", pa.string(), nullable=False),
        pa.field("content", pa.string(), nullable=False),
        pa.field("repo_name", pa.string(), nullable=False),
        pa.field("repo_path", pa.string(), nullable=False),
        pa.field("license", pa.string(), nullable=False),
        pa.field("size_bytes", pa.int32(), nullable=False),
        pa.field("content_sha256", pa.string(), nullable=False),
        pa.field("ast_metrics_json", pa.string(), nullable=False),
        pa.field("quality_score", pa.float32(), nullable=False),
        pa.field("cluster_id", pa.int32(), nullable=True),
    ]
)

#: 列名顺序，供需要逐列比对的测试与报告使用。
COLUMN_NAMES: tuple[str, ...] = tuple(CODE_FILE_RECORD_ARROW_SCHEMA.names)


# --------------------------------------------------------------------------- #
# 哈希与归一化
# --------------------------------------------------------------------------- #
def normalise_content(text: str) -> str:
    """Return ``text`` with line endings unified and line-trailing space removed.

    This is the single normalisation used by :func:`hash_content`; see the module
    docstring for why inline spacing is preserved.
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(line.rstrip() for line in unified.split("\n")).strip()


#: 数据集在部分文件开头插入的仓库元数据标记（The Stack / starcoderdata 的已知产物）。
#:
#: 真实形态有三种，可能同行也可能分行::
#:
#:     <reponame>MTES-MCT/sparte\n<filename>src/a.py\n<gh_stars>0\n<真实代码>
#:     <reponame>olgn/bids-validator<filename>bids-validator/x.js\n<真实代码>
#:
#: 2026-12-03 实测：**约 36% 的文档带这个头**（三语言比例一致）。它不是代码，而且会让
#: tree-sitter 把整份文件包进一个 ERROR 节点（`error_byte_ratio = 1.0`）—— JavaScript
#: 因此被 R4 误杀了一半（python 侥幸通过，因为 `<a>x<b>y` 在 Python 里是合法的链式比较）。
_METADATA_PREFIX_PATTERN = re.compile(
    r"^(?:[ \t]*<(?:reponame|filename|gh_stars)>[^<\n]*[ \t]*(?:\r?\n)?)+",
    re.IGNORECASE,
)

#: 只在开头这么多字节内寻找元数据头，避免把正文里的 `<filename>` 当头部剥掉。
_METADATA_SCAN_BYTES = 1024


def strip_metadata_prefix(text: str, *, max_scan: int = _METADATA_SCAN_BYTES) -> tuple[str, int]:
    """Strip a leading repo-metadata header; return ``(stripped_text, chars_removed)``.

    只匹配**开头**的连续标记，且只在头 ``max_scan`` 个字符内匹配 —— 正文中出现
    ``<filename>`` 之类不合法代码不会被误剥。
    """
    if not text:
        return text, 0
    head = text[:max_scan]
    match = _METADATA_PREFIX_PATTERN.match(head)
    if match is None:
        return text, 0
    remainder = text[match.end() :]
    # 头部后面常跟一个空行，一并吃掉，否则残留的前导换行会影响 R2 的"有效行"统计
    trimmed = remainder.lstrip("\r\n")
    return trimmed, match.end() + (len(remainder) - len(trimmed))


def hash_content(text: str) -> str:
    """Return the SHA-256 of the normalised ``text`` (见模块文档的归一化规则)."""
    return hashlib.sha256(normalise_content(text).encode("utf-8")).hexdigest()


def make_doc_id(lang: str, shard_index: int, row_index: int) -> str:
    """Return the global document id ``{lang}_{shard_idx:05d}_{row_idx:06d}``."""
    if not isinstance(shard_index, int) or shard_index < 0:
        raise ValueError(f"shard_index must be a non-negative int, got {shard_index!r}")
    if not isinstance(row_index, int) or row_index < 0:
        raise ValueError(f"row_index must be a non-negative int, got {row_index!r}")
    return f"{lang}_{shard_index:05d}_{row_index:06d}"


# --------------------------------------------------------------------------- #
# 文件级记录
# --------------------------------------------------------------------------- #
class CodeFileRecord(BaseModel):
    """Stage 0/1 的预训练文件级记录（Parquet 一行）。

    字段与 :data:`CODE_FILE_RECORD_ARROW_SCHEMA` 一一对应。热路径请直接用 dict
    交给 Arrow，本模型用于测试、单条往返与跨阶段交接。
    """

    doc_id: str
    lang: str
    content: str
    repo_name: str = ""
    repo_path: str = ""
    license: str = ""
    size_bytes: int = Field(ge=0)
    content_sha256: str
    ast_metrics_json: str = EMPTY_AST_METRICS_JSON
    quality_score: float | None = None
    cluster_id: int | None = None

    #: 允许的语言集合（ClassVar 让 pydantic 不把它当成字段）。
    languages: ClassVar[tuple[str, ...]] = ALLOWED_LANGUAGES

    @field_validator("lang")
    @classmethod
    def _check_lang(cls, value: str) -> str:
        if value not in ALLOWED_LANGUAGES:
            raise ValueError(
                f"unsupported language {value!r}, expected one of {ALLOWED_LANGUAGES}"
            )
        return value

    @classmethod
    def from_content(
        cls,
        *,
        doc_id: str,
        lang: str,
        content: str,
        repo_name: str = "",
        repo_path: str = "",
        license: str = "",
    ) -> CodeFileRecord:
        """Build a record, deriving ``size_bytes`` and ``content_sha256`` from ``content``."""
        return cls(
            doc_id=doc_id,
            lang=lang,
            content=content,
            repo_name=repo_name,
            repo_path=repo_path,
            license=license,
            size_bytes=len(content.encode("utf-8")),
            content_sha256=hash_content(content),
        )

    def with_content(self, content: str) -> CodeFileRecord:
        """Return a copy holding ``content``, with ``size_bytes`` / hash recomputed.

        Stage 1 会**原地**改写 `content`（PII / 密钥脱敏），此时字节数与指纹必须同步更新，
        否则 L1 去重会拿脱敏前的指纹和脱敏后的内容比对。
        """
        data = self.model_dump()
        data["content"] = content
        data["size_bytes"] = len(content.encode("utf-8"))
        data["content_sha256"] = hash_content(content)
        return CodeFileRecord(**data)

    def verify_consistency(self) -> None:
        """Raise ``ValueError`` if ``size_bytes`` / ``content_sha256`` disagree with ``content``."""
        expected_size = len(self.content.encode("utf-8"))
        if self.size_bytes != expected_size:
            raise ValueError(
                f"{self.doc_id}: size_bytes={self.size_bytes} != actual {expected_size}"
            )
        expected_hash = hash_content(self.content)
        if self.content_sha256 != expected_hash:
            raise ValueError(
                f"{self.doc_id}: content_sha256={self.content_sha256} != actual {expected_hash}"
            )

    def to_arrow_row(self) -> dict[str, Any]:
        """Return a dict suitable for ``pyarrow.Table.from_pylist(..., schema=...)``.

        ``quality_score=None`` 会被写成 NaN（规范 §3.1 的「初值 NaN」），
        因此该列在物理上是 non-nullable float32。
        """
        row = self.model_dump()
        if row["quality_score"] is None:
            row["quality_score"] = UNSCORED
        return row


# --------------------------------------------------------------------------- #
# 阶段清单
# --------------------------------------------------------------------------- #
class StageInput(BaseModel):
    """一路输入分片（或外部数据源）及其内容指纹。"""

    name: str
    path: str | None = None
    sha256: str | None = None
    rows: int | None = None


class StageOutput(BaseModel):
    """一路输出产物及其内容指纹。"""

    name: str
    path: str | None = None
    sha256: str | None = None
    rows: int | None = None


class StageMetrics(BaseModel):
    """阶段性能指标。`peak_rss_mb` / `docs_per_sec` 缺失时允许为 None。"""

    elapsed_sec: float = Field(ge=0.0)
    peak_rss_mb: float | None = Field(default=None, ge=0.0)
    docs_per_sec: float | None = Field(default=None, ge=0.0)
    rows_in: int | None = Field(default=None, ge=0)
    rows_out: int | None = Field(default=None, ge=0)
    extra: dict[str, Any] = Field(default_factory=dict)


class StageManifest(BaseModel):
    """内容寻址的阶段清单（``stage_manifest.json``）。

    同时记录「跑了什么」（stage / git commit / config hash）与「产出了什么」
    （每个输出分片的 SHA-256 与行数），使任意一次运行都可复现、可追责。
    """

    stage: str
    schema_version: str = SCHEMA_VERSION
    timestamp_utc: str
    git_commit: str
    config_hash: str
    inputs: list[StageInput] = Field(default_factory=list)
    outputs: list[StageOutput] = Field(default_factory=list)
    metrics: StageMetrics

    def content_address(self) -> str:
        """Return a digest over ``config_hash`` plus every input/output hash.

        Two runs that saw the same config and the same bytes get the same address,
        regardless of when they ran or how long they took.  This is what makes a
        stage's output "content addressed" rather than merely timestamped.
        """
        payload = {
            "stage": self.stage,
            "schema_version": self.schema_version,
            "config_hash": self.config_hash,
            "inputs": sorted(
                (item.name, item.sha256 or "", item.rows) for item in self.inputs
            ),
            "outputs": sorted(
                (item.name, item.sha256 or "", item.rows) for item in self.outputs
            ),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_json(self) -> str:
        """Serialise deterministically (sorted keys, UTF-8 preserved, 2-space indent)."""
        return json.dumps(self.model_dump(), ensure_ascii=False, indent=2, sort_keys=True)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 seconds precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def config_hash(config: dict[str, Any]) -> str:
    """Return a stable hash of a stage config (key order and whitespace insensitive)."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
