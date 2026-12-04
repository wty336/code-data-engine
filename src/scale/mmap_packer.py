"""Stage 4A：仓库级拼接 → 50% FIM → 外存 Shuffle → uint32 `mmap` 入训分片（规范 §3.6）。

整条链在做什么
--------------
预训练语料不是"一堆单文件",训练时要的是**定长 token 序列**。这个模块把 Stage 3 产出的
1.47M 篇去重去污后的代码，变成 ``train_XXXXX.bin``（``uint32`` 纯 token 流）+
``train_XXXXX.idx``（分片元数据），并记录足以让报告 04 自圆其说的全部计数。

五步流水线
----------
1. **语言配比**：按字节把三语言配到 ``Py 60% / JS 20% / C++ 20%``。配比不用随机数，
   而是对 ``doc_id`` 做 blake2b 得到 ``[0,1)`` 均匀值再与目标比例比较 —— 同一份输入
   重跑必得同一份输出（可复现是验收项）；
2. **仓库级拼接**：同 ``repo_name`` 的文件按 ``repo_path`` 字典序拼成仓库级文档
   （``<|repo_name|>{repo}\\n<|file_sep|>{path}\\n{code}``）。整语料按 repo 分组需要把
   正文放内存，所以先按 ``hash(repo_name)`` 落到外存桶，桶内再分组；
3. **50% FIM**：按 ``doc_id`` 确定性抽签，对命中的**文件**（不是整个仓库文档）按行切成
   ``(prefix, middle, suffix)``，PSM/SPM 各半；
4. **两级 Shuffle**：一级按 ``hash(repo_name)`` 分桶（**为了分组**），桶内把仓库文档拼好后
   再按 ``hash(repo_name + seed)`` 落到二级桶（**为了交错**），训练时按随机顺序消费；
5. **Tokenize + 定长拼接**：逐文件编码再拼接，这样能拿到**精确的分语言 token 数**
   （若先拼接再编码，就只能按字节比例估算）。

为什么是 ``uint32`` 而不是 ``uint16``
-------------------------------------
Qwen 词表 151,936 > 65,535，``uint16`` 装不下。顺序写 ``.bin``、``.idx`` 记录
``num_samples / seq_len / dtype``，下游 ``np.memmap`` 直接按行索引。

关于 Tokenizer 选型（约束 C5）
------------------------------
4A 默认 ``Qwen/Qwen3-4B-Base`` —— **打包的 tokenizer 必须与最终被训练的基座一致**，
否则 token id 与 embedding 对不上。3E 的 bits-per-byte 用 ``Qwen2.5-Coder-1.5B`` 是
另一个目的（度量语言模型的压缩率），两者不要求一致，但报告里必须写清各自用了什么。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
from array import array
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.scale.final_corpus import FINAL_IDS_NAME, iter_final_rows, load_final_ids
from src.scale.sharded_io import atomic_write_text

#: FIM / 仓库 / 文件的分隔标记。沿用 BigCode 的写法，Qwen 词表里它们是普通文本，
#: 训练时由模型自己学出语义；不要求是 special token，这样同一份 bin 也能给别的模型用。
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
REPO_NAME_PREFIX = "<|repo_name|>"
FILE_SEP = "<|file_sep|>"

DEFAULT_SEQ_LEN = 4096
DEFAULT_FIM_RATE = 0.5
DEFAULT_FIM_PSM_RATIO = 0.5
DEFAULT_BUCKETS = 64
#: 一片 20M tokens ≈ 80 MB（uint32）。太小会产生几百个文件，太大则单片峰值内存上升。
DEFAULT_SHARD_TOKENS = 20_000_000
DEFAULT_TOKENIZER = "Qwen/Qwen3-4B-Base"
DEFAULT_LANGUAGE_MIX: dict[str, float] = {
    "python": 0.6,
    "javascript": 0.2,
    "cpp": 0.2,
}

PACK_MANIFEST_NAME = "pack_manifest.json"
PACK_MANIFEST_SCHEMA = "scale-pack-manifest/1.0"
TOKEN_SHARD_SCHEMA = "scale-token-shard/1.0"

#: 一级桶（文档行）的物理布局。
DOC_BUCKET_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("lang", pa.string(), nullable=False),
        pa.field("repo_name", pa.string(), nullable=False),
        pa.field("repo_path", pa.string(), nullable=False),
        pa.field("content", pa.string(), nullable=False),
        pa.field("cluster_id", pa.int32(), nullable=True),
        pa.field("size_bytes", pa.int64(), nullable=False),
    ]
)

#: 二级桶（仓库文档）的物理布局：``files`` 是有序的嵌套列表。
REPO_BUCKET_SCHEMA = pa.schema(
    [
        pa.field("repo_name", pa.string(), nullable=False),
        pa.field(
            "files",
            pa.list_(
                pa.struct(
                    [
                        pa.field("doc_id", pa.string(), nullable=False),
                        pa.field("lang", pa.string(), nullable=False),
                        pa.field("repo_path", pa.string(), nullable=False),
                        pa.field("content", pa.string(), nullable=False),
                        pa.field("size_bytes", pa.int64(), nullable=False),
                    ]
                )
            ),
            nullable=False,
        ),
    ]
)


# --------------------------------------------------------------------------- #
# 确定性哈希
# --------------------------------------------------------------------------- #
def stable_unit(text: str, seed: int = 0) -> float:
    """Map ``text`` to a deterministic value in ``[0, 1)``.

    用 blake2b 而不是 ``hash()``：后者在每个进程里都被随机化（PYTHONHASHSEED），
    多进程打包会让同一篇文档在不同 worker 里得出不同的 FIM 决定。
    """
    digest = hashlib.blake2b(f"{seed}:{text}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def stable_bucket(text: str, buckets: int, seed: int = 0) -> int:
    """Deterministic bucket index for ``text``."""
    if buckets < 1:
        raise ValueError("buckets 必须 ≥ 1")
    return min(buckets - 1, int(stable_unit(text, seed) * buckets))


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class PackerConfig:
    """Everything the packer needs; JSON-serialisable for the manifest."""

    seq_len: int = DEFAULT_SEQ_LEN
    fim_rate: float = DEFAULT_FIM_RATE
    fim_psm_ratio: float = DEFAULT_FIM_PSM_RATIO
    language_mix: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_LANGUAGE_MIX)
    )
    buckets: int = DEFAULT_BUCKETS
    seed: int = 42
    shard_tokens: int = DEFAULT_SHARD_TOKENS
    workers: int = 1
    #: 每个桶最多保留多少条文档（仅冒烟/测试；``None`` = 不限）。
    max_bucket_docs: int | None = None

    def validate(self) -> None:
        if self.seq_len < 1:
            raise ValueError("seq_len 必须 ≥ 1")
        if not 0.0 <= self.fim_rate <= 1.0:
            raise ValueError("fim_rate 必须在 [0, 1]")
        if not 0.0 <= self.fim_psm_ratio <= 1.0:
            raise ValueError("fim_psm_ratio 必须在 [0, 1]")
        if self.buckets < 1:
            raise ValueError("buckets 必须 ≥ 1")
        if self.shard_tokens < self.seq_len:
            raise ValueError("shard_tokens 必须 ≥ seq_len")
        if not self.language_mix:
            raise ValueError("language_mix 不能为空")
        total = sum(self.language_mix.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"language_mix 的权重之和必须为 1，当前 {total}")
        if any(weight < 0 for weight in self.language_mix.values()):
            raise ValueError("language_mix 的权重不能为负")
        if self.workers < 1:
            raise ValueError("workers 必须 ≥ 1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "fim_rate": self.fim_rate,
            "fim_psm_ratio": self.fim_psm_ratio,
            "language_mix": dict(self.language_mix),
            "buckets": self.buckets,
            "seed": self.seed,
            "shard_tokens": self.shard_tokens,
            "workers": self.workers,
            "max_bucket_docs": self.max_bucket_docs,
        }


def parse_language_mix(raw: str) -> dict[str, float]:
    """Parse ``"python=0.6,javascript=0.2,cpp=0.2"`` into a validated dict."""
    mix: dict[str, float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--language-mix 的每一项形如 lang=weight，收到 {item!r}")
        lang, _, weight = item.partition("=")
        lang = lang.strip()
        if not lang:
            raise ValueError(f"--language-mix 的语言名为空：{item!r}")
        mix[lang] = float(weight)
    if not mix:
        raise ValueError("--language-mix 不能为空")
    total = sum(mix.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"--language-mix 的权重之和必须为 1，当前 {total}")
    return mix


# --------------------------------------------------------------------------- #
# FIM
# --------------------------------------------------------------------------- #
@dataclass
class FimOutcome:
    """Result of applying FIM to one file."""

    text: str
    kind: str  #: ``none`` / ``psm`` / ``spm``
    reason: str = ""


def apply_fim(
    content: str,
    *,
    doc_id: str,
    config: PackerConfig,
) -> FimOutcome:
    """Deterministically FIM-transform ``content`` at line boundaries.

    抽签规则：``stable_unit(doc_id, seed) < fim_rate`` 才变换；命中后由另一个均匀值
    决定 PSM 还是 SPM（``< fim_psm_ratio`` 为 PSM）。两个决定都只依赖 ``doc_id``，
    所以同一文档在任何 worker、任何重跑里都是同一种变换。

    行数 < 3 的文件无法切出非空的 prefix/middle/suffix，记 ``reason="too_few_lines"``
    并原样返回 —— 这是**放弃变换**，不是失败，报告里单独计数。
    """
    # 关键：FIM 的抽签必须与"配比抽样"用**不同的命名空间**。
    # 两者都按 doc_id 哈希；若共用 `stable_unit(doc_id, seed)`，被 mix 裁过的语言会发生
    # 条件偏置：cpp 的 keep 比例 0.462 < fim_rate 0.5 ⇒ 幸存的 cpp **全部**被 FIM
    # （实测 100%，整体 64.1% 而非 50%）。加 ":fim" 后两个决定相互独立。
    if (
        config.fim_rate <= 0.0
        or stable_unit(doc_id + ":fim", config.seed) >= config.fim_rate
    ):
        return FimOutcome(text=content, kind="none")

    lines = content.splitlines(keepends=True)
    if len(lines) < 3:
        return FimOutcome(text=content, kind="none", reason="too_few_lines")

    # 中间段取总行数的 1/3，至少 1 行；prefix / suffix 各至少 1 行。
    middle_len = min(max(1, len(lines) // 3), len(lines) - 2)
    span = len(lines) - middle_len
    start = 1 + int(stable_unit(doc_id + ":start", config.seed) * max(1, span - 1))
    start = min(start, span - 1)
    end = start + middle_len

    prefix = "".join(lines[:start])
    middle = "".join(lines[start:end])
    suffix = "".join(lines[end:])
    if not middle.strip():
        return FimOutcome(text=content, kind="none", reason="empty_middle")

    if stable_unit(doc_id + ":style", config.seed) < config.fim_psm_ratio:
        text = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}{middle}"
        return FimOutcome(text=text, kind="psm")
    text = f"{FIM_SUFFIX}{suffix}{FIM_PREFIX}{prefix}{FIM_MIDDLE}{middle}"
    return FimOutcome(text=text, kind="spm")


# --------------------------------------------------------------------------- #
# 仓库级拼接
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RepoPiece:
    """One contiguous slice of a repo-level document, tagged with its language.

    存在的唯一理由：``repo_document``（给人看/给测试比对的字符串）与 ``tokenize_repo``
    （真正进 ``.bin`` 的 token 流）**必须由同一份切分产生**。这两处曾经各写一遍，
    结果 tokenizer 里漏了 ``<|repo_name|>``、EOS 还插到了每个文件后面 —— 而单测只比对
    ``repo_document``，所以完全没发现。现在两边都从 :func:`repo_pieces` 派生。
    """

    lang: str
    text: str
    kind: str  #: ``repo_header`` / ``file``


def repo_pieces(repo_name: str, files: Iterable[dict[str, Any]]) -> list[RepoPiece]:
    """Split a repo document into ``(lang, text)`` pieces.

    格式与规范 §3.6 一致：``<|repo_name|>{repo}\\n<|file_sep|>{path}\\n{code}``。
    仓库头不属于任何一种语言，记在**第一个文件**的语言名下（占比可忽略）。
    """
    files = list(files)
    first_lang = str(files[0].get("lang") or "") if files else ""
    pieces = [
        RepoPiece(lang=first_lang, text=f"{REPO_NAME_PREFIX}{repo_name}\n", kind="repo_header")
    ]
    for row in files:
        path = str(row.get("repo_path") or "")
        text = str(row.get("content") or "")
        if not text.endswith("\n"):
            text += "\n"
        pieces.append(
            RepoPiece(
                lang=str(row.get("lang") or ""),
                text=f"{FILE_SEP}{path}\n{text}",
                kind="file",
            )
        )
    return pieces


def repo_document(repo_name: str, files: Iterable[dict[str, Any]]) -> str:
    """Concatenate one repo's files (already sorted) into a repo-level document."""
    return "".join(piece.text for piece in repo_pieces(repo_name, files))


def group_repo_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group rows by ``repo_name`` and sort each group by ``repo_path``.

    ``repo_name`` 为空的文档（无溯源）各自独立成组：它们没法按仓库排序，混进
    ``""`` 组会让最坏情况退化成一个巨型仓库。
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = str(row.get("repo_name") or "")
        if not key:
            key = f"__detached__/{row.get('doc_id', '')}"
        grouped.setdefault(key, []).append(row)
    for files in grouped.values():
        files.sort(
            key=lambda item: (str(item.get("repo_path") or ""), str(item.get("doc_id")))
        )
    return grouped


# --------------------------------------------------------------------------- #
# Tokenizer（约束 C5）
# --------------------------------------------------------------------------- #
class Encoder(Protocol):
    """Minimal tokenizer surface the packer needs (keeps tests dependency-free)."""

    name: str
    eos_token_id: int

    def encode(self, text: str) -> list[int]: ...


@dataclass
class TokenizerInfo:
    """What actually got loaded, for the manifest and report 04."""

    name: str
    resolved_path: str
    vocab_size: int
    local_files_only: bool
    revision: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "resolved_path": self.resolved_path,
            "vocab_size": self.vocab_size,
            "local_files_only": self.local_files_only,
            "revision": self.revision,
        }


class HFTokenizer:
    """Thin wrapper so ``transformers`` is only imported when actually used."""

    def __init__(self, name: str, *, local_files_only: bool = False) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            name, trust_remote_code=True, local_files_only=local_files_only
        )
        self.name = name
        self.local_files_only = local_files_only
        self.info = TokenizerInfo(
            name=name,
            resolved_path=str(getattr(self._tokenizer, "name_or_path", name)),
            vocab_size=int(getattr(self._tokenizer, "vocab_size", 0) or 0),
            local_files_only=local_files_only,
            revision=getattr(self._tokenizer, "_commit_hash", None),
        )

    @property
    def eos_token_id(self) -> int:
        value = self._tokenizer.eos_token_id
        if value is None:  # pragma: no cover - Qwen 三语料都带 eos
            raise ValueError(f"{self.name} 没有 eos_token_id，无法拼接文档边界")
        return int(value)

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))


def resolve_tokenizer(
    name: str = DEFAULT_TOKENIZER,
    *,
    prefer_local: bool = True,
) -> tuple[Encoder, TokenizerInfo]:
    """Load the tokenizer, preferring the local HF cache.

    ``prefer_local=True`` 先用 ``local_files_only=True`` 尝试：云端机器上 3E 已经拉过
    Qwen 权重，能命中缓存就不必再走一遍网络；命中失败才联网下载。
    """
    # 必须在 transformers 导入之前设置：tokenizers 在**首次构建**时读取该变量。
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if prefer_local:
        try:
            encoder = HFTokenizer(name, local_files_only=True)
            return encoder, encoder.info
        except Exception:  # noqa: BLE001, S110 - 缓存未命中是正常路径，有意静默回退
            pass
    encoder = HFTokenizer(name, local_files_only=False)
    return encoder, encoder.info


# --------------------------------------------------------------------------- #
# 分片写入
# --------------------------------------------------------------------------- #
@dataclass
class ShardInfo:
    file: str
    samples: int
    seq_len: int
    tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": TOKEN_SHARD_SCHEMA,
            "file": self.file,
            "num_samples": self.samples,
            "seq_len": self.seq_len,
            "num_tokens": self.tokens,
            "dtype": "uint32",
        }


class TokenShardWriter:
    """Accumulate token ids and flush fixed-length ``uint32`` shards.

    缓冲区用 ``array("I")`` 而不是 ``list[int]``：``20M`` 个 Python int 是 560 MB，
    ``array("I")`` 只要 80 MB，且 ``tofile`` 可直接落盘、不必再转一次。
    """

    def __init__(self, out_dir: Path, *, seq_len: int, shard_tokens: int) -> None:
        if shard_tokens < seq_len:
            raise ValueError("shard_tokens 必须 ≥ seq_len")
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.seq_len = seq_len
        self.shard_tokens = shard_tokens // seq_len * seq_len
        self._buffer = array("I")
        self._shards: list[ShardInfo] = []
        #: 末尾不足一条序列的 token 被丢弃（打包语义），单独计数供报告解释。
        self.dropped_tail_tokens = 0

    def add_tokens(self, tokens: Iterable[int]) -> None:
        self._buffer.extend(int(value) for value in tokens)
        while len(self._buffer) >= self.shard_tokens:
            self._emit(self.shard_tokens)

    def _emit(self, count: int) -> None:
        chunk = np.frombuffer(self._buffer[:count], dtype=np.uint32)
        stem = f"train_{len(self._shards):05d}"
        name = f"{stem}.bin"
        bin_path = self.out_dir / name
        tmp_bin = bin_path.with_name(name + ".tmp")
        # 写入 + fsync 用同一个可写句柄：Windows 上对只读句柄 fsync 会 EBADF（实测踩到）。
        with tmp_bin.open("wb") as handle:
            chunk.tofile(handle)
            handle.flush()
            os.fsync(handle.fileno())
        # 先 fsync 再改名：崩在中间只会留下 .tmp，不会出现"半截 .bin + 完整 .idx"。
        os.replace(tmp_bin, bin_path)
        info = ShardInfo(
            file=name,
            samples=count // self.seq_len,
            seq_len=self.seq_len,
            tokens=count,
        )
        atomic_write_text(
            self.out_dir / f"{stem}.idx",
            json.dumps(info.as_dict(), ensure_ascii=False, indent=2) + "\n",
        )
        self._shards.append(info)
        del self._buffer[:count]

    def close(self) -> list[ShardInfo]:
        """Flush the remaining whole sequences; record what is dropped.

        末尾不足一条序列的 token 会被丢弃（不能补零，否则等于教模型生成 pad）。
        被丢掉的那几个 token 可能包含**最后一个仓库的 EOS** —— 不影响任何训练样本的
        正确性（文档边界本来就允许落在序列中间），但核对计数时必须用
        ``入盘 tokens + dropped_tail_tokens == 分语言计数之和`` 这个恒等式。
        """
        usable = len(self._buffer) // self.seq_len * self.seq_len
        if usable:
            self._emit(usable)
        self.dropped_tail_tokens = len(self._buffer)
        del self._buffer[:]
        return list(self._shards)

    @property
    def samples(self) -> int:
        return sum(shard.samples for shard in self._shards)

    @property
    def tokens(self) -> int:
        return sum(shard.tokens for shard in self._shards)


def _clear_previous_outputs(out_dir: Path) -> int:
    """Delete a previous pack's manifest and ``train_*`` shards; return shard count.

    为什么必须有这一步：``TokenShardWriter`` 永远从 ``train_00000`` 开始覆写，
    而读取端（``MmapTokenDataset`` / bench）是**扫描目录**拿分片。
    若上一轮产出 12 片、这一轮只产出 10 片，残留的 ``train_00010/11`` 会静默混进训练集，
    而 manifest 只记录 10 片 —— 报告与数据从此对不上（实测可复现：第二轮只写 1 片，
    reader 仍读到 3 片）。

    manifest 也要一起删：否则"清掉分片、崩在写新 manifest 之前"会留下
    一个指向已删除分片的旧 manifest，续跑会命中它并返回不存在的产物。
    """
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return 0
    removed = 0
    manifest = out_dir / PACK_MANIFEST_NAME
    if manifest.is_file():
        try:
            manifest.unlink()
        except OSError:
            pass
    for idx_path in sorted(out_dir.glob("train_*.idx")):
        bin_path = idx_path.with_suffix(".bin")
        for path in (idx_path, bin_path):
            try:
                if path.is_file():
                    path.unlink()
            except OSError:
                pass
        removed += 1
    # 没有 idx 的孤儿 bin 也要清掉（崩在写 idx 之前会产生这种文件）
    for bin_path in sorted(out_dir.glob("train_*.bin")):
        try:
            bin_path.unlink()
        except OSError:
            pass
    return removed


def _assert_token_identity(stats: PackStats) -> None:
    """Enforce ``入盘 tokens + 丢弃尾 == 分语言计数之和``.

    ``TokenShardWriter.close()`` 的 docstring 与 report_writer 都把这条恒等式当结论，
    但过去只有单测在验、运行时不验。口径写在文档里而没写进代码，迟早会漂 ——
    与 M1 的 ``output_rows == rows_kept`` 同一纪律，这里直接失败。
    """
    produced = sum(int(value) for value in stats.tokens_by_lang.values())
    accounted = int(stats.tokens) + int(stats.dropped_tail_tokens)
    if produced != accounted:
        raise RuntimeError(
            f"token 计数不自洽：入盘 {stats.tokens:,} + 丢弃尾 {stats.dropped_tail_tokens:,} "
            f"= {accounted:,}，但分语言计数之和为 {produced:,}（差 {produced - accounted:,}）。"
            "这会让报告里的 token 总量与训练实际读到的数据不一致，故直接失败。"
        )


def _flush_parquet(
    writer: pq.ParquetWriter, rows: list[dict[str, Any]], schema: pa.Schema
) -> None:
    if not rows:
        return
    table = pa.Table.from_pylist(rows, schema=schema)
    writer.write_table(table)
    rows.clear()


# --------------------------------------------------------------------------- #
# 打包主流程
# --------------------------------------------------------------------------- #
@dataclass
class PackStats:
    """Counters the report needs; every subtraction is visible here."""

    docs_read: int = 0
    docs_selected: int = 0
    docs_dropped_by_mix: int = 0
    bytes_by_lang: dict[str, int] = field(default_factory=dict)
    selected_bytes_by_lang: dict[str, int] = field(default_factory=dict)
    tokens_by_lang: dict[str, int] = field(default_factory=dict)
    fim_counts: dict[str, int] = field(default_factory=dict)
    fim_reasons: dict[str, int] = field(default_factory=dict)
    repos: int = 0
    files: int = 0
    seqs: int = 0
    tokens: int = 0
    dropped_tail_tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "docs_read": self.docs_read,
            "docs_selected": self.docs_selected,
            "docs_dropped_by_mix": self.docs_dropped_by_mix,
            "bytes_by_lang": dict(sorted(self.bytes_by_lang.items())),
            "selected_bytes_by_lang": dict(sorted(self.selected_bytes_by_lang.items())),
            "tokens_by_lang": dict(sorted(self.tokens_by_lang.items())),
            "fim_counts": dict(sorted(self.fim_counts.items())),
            "fim_reasons": dict(sorted(self.fim_reasons.items())),
            "repos": self.repos,
            "files": self.files,
            "seqs": self.seqs,
            "tokens": self.tokens,
            "dropped_tail_tokens": self.dropped_tail_tokens,
        }


def _count_bytes_by_lang(
    scored_root: Path,
    final_root: Path,
    langs: list[str],
) -> dict[str, int]:
    """Cheap first pass: total bytes per language, restricted to the final whitelist.

    只投影 ``doc_id / size_bytes`` 两列 —— 不读正文，几秒钟跑完。配比要先知道
    "三语言各有多少字节"才能算每语言的保留比例。
    """
    totals: dict[str, int] = {lang: 0 for lang in langs}
    for lang in langs:
        keep = load_final_ids(Path(final_root) / lang / FINAL_IDS_NAME)
        scored_dir = Path(scored_root) / lang
        for path in sorted(scored_dir.glob("*.parquet")):
            table = pq.read_table(path, columns=["doc_id", "size_bytes"])
            for doc_id, size in zip(
                table.column("doc_id").to_pylist(),
                table.column("size_bytes").to_pylist(),
            ):
                if doc_id in keep:
                    totals[lang] += int(size or 0)
    return totals


def _mix_fractions(totals: dict[str, int], mix: dict[str, float]) -> dict[str, float]:
    """Turn byte totals + target weights into per-language keep fractions.

    设每种语言希望保留 ``R * w_l`` 字节。``R`` 取 ``min_l(total_l / w_l)``，即
    "最吃紧的那门语言全部用上，其余按比例裁"。这样实际配比严格等于 ``w``（按字节），
    且没有任何语言需要凭空造数据。压到 0 的语言会显式出现在返回值的 0 值项里。
    """
    ratios = {
        lang: totals[lang] / weight
        for lang, weight in mix.items()
        if weight > 0 and totals.get(lang, 0) > 0
    }
    if not ratios:
        raise ValueError("三语言都没有可用字节：检查 final/ 是否为空")
    cap = min(ratios.values())
    fractions: dict[str, float] = {}
    for lang, weight in mix.items():
        available = totals.get(lang, 0)
        if weight == 0 or available == 0:
            fractions[lang] = 0.0
        else:
            fractions[lang] = min(1.0, (cap * weight) / available)
    return fractions


def _spill_doc_buckets(
    rows: Iterator[dict[str, Any]],
    *,
    bucket_dir: Path,
    config: PackerConfig,
    fractions: dict[str, float],
    stats: PackStats,
) -> list[Path]:
    """Pass 1: apply mix + FIM, spill docs into ``hash(repo_name)`` buckets."""
    bucket_dir.mkdir(parents=True, exist_ok=True)
    paths = [bucket_dir / f"bucket_{index:05d}.parquet" for index in range(config.buckets)]
    writers = [pq.ParquetWriter(path, DOC_BUCKET_SCHEMA, compression="zstd") for path in paths]
    buffers: list[list[dict[str, Any]]] = [[] for _ in range(config.buckets)]
    try:
        for row in rows:
            lang = str(row.get("lang") or "")
            content = str(row.get("content") or "")
            size = int(row.get("size_bytes") or len(content.encode("utf-8")))
            stats.docs_read += 1
            stats.bytes_by_lang[lang] = stats.bytes_by_lang.get(lang, 0) + size

            fraction = fractions.get(lang, 0.0)
            if fraction <= 0.0 or stable_unit(str(row.get("doc_id")), config.seed) >= fraction:
                stats.docs_dropped_by_mix += 1
                continue
            if (
                config.max_bucket_docs is not None
                and stats.docs_selected >= config.max_bucket_docs
            ):
                stats.docs_dropped_by_mix += 1
                continue

            fim = apply_fim(content, doc_id=str(row.get("doc_id")), config=config)
            stats.fim_counts[fim.kind] = stats.fim_counts.get(fim.kind, 0) + 1
            if fim.reason:
                stats.fim_reasons[fim.reason] = stats.fim_reasons.get(fim.reason, 0) + 1

            repo_name = str(row.get("repo_name") or "")
            index = stable_bucket(
                repo_name or str(row.get("doc_id")), config.buckets, config.seed
            )
            buffers[index].append(
                {
                    "doc_id": str(row.get("doc_id")),
                    "lang": lang,
                    "repo_name": repo_name,
                    "repo_path": str(row.get("repo_path") or ""),
                    "content": fim.text,
                    "cluster_id": row.get("cluster_id"),
                    "size_bytes": size,
                }
            )
            stats.docs_selected += 1
            stats.selected_bytes_by_lang[lang] = (
                stats.selected_bytes_by_lang.get(lang, 0) + size
            )
            if len(buffers[index]) >= 512:
                _flush_parquet(writers[index], buffers[index], DOC_BUCKET_SCHEMA)
    finally:
        for writer, buffer in zip(writers, buffers):
            _flush_parquet(writer, buffer, DOC_BUCKET_SCHEMA)
            writer.close()
    return paths


def _iter_doc_rows(path: Path) -> Iterator[dict[str, Any]]:
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        yield from batch.to_pylist()


def _build_repo_buckets(
    doc_paths: list[Path],
    *,
    out_dir: Path,
    config: PackerConfig,
) -> list[Path]:
    """Pass 2: group each bucket by repo, emit repo documents into shuffled buckets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"bucket_{index:05d}.parquet" for index in range(config.buckets)]
    writers = [pq.ParquetWriter(path, REPO_BUCKET_SCHEMA, compression="zstd") for path in paths]
    buffers: list[list[dict[str, Any]]] = [[] for _ in range(config.buckets)]
    try:
        for doc_path in doc_paths:
            grouped = group_repo_rows(_iter_doc_rows(doc_path))
            for repo_name in sorted(grouped):
                files = grouped[repo_name]
                index = stable_bucket(
                    f"{repo_name}:{config.seed}", config.buckets, config.seed + 1
                )
                buffers[index].append(
                    {
                        "repo_name": repo_name,
                        "files": [
                            {
                                "doc_id": str(item["doc_id"]),
                                "lang": str(item["lang"]),
                                "repo_path": str(item["repo_path"]),
                                "content": str(item["content"]),
                                "size_bytes": int(item["size_bytes"]),
                            }
                            for item in files
                        ],
                    }
                )
                if len(buffers[index]) >= 256:
                    _flush_parquet(writers[index], buffers[index], REPO_BUCKET_SCHEMA)
    finally:
        for writer, buffer in zip(writers, buffers):
            _flush_parquet(writer, buffer, REPO_BUCKET_SCHEMA)
            writer.close()
    return paths


# --------------------------------------------------------------------------- #
# 多进程 tokenize
# --------------------------------------------------------------------------- #
#: 子进程里懒构建的 tokenizer；父进程只持有"要构建哪个"的参数（见 `run_pack`）。
_WORKER_ENCODER: Encoder | None = None


def _init_tokenize_worker(tokenizer_name: str, prefer_local: bool) -> None:
    """Build the tokenizer **inside the child**, from plain strings.

    为什么不在父进程建好再传进来：

    * HuggingFace 的 ``FastTokenizer`` 是 Rust 对象，``fork`` 之后子进程继承的是
      **已经启动过线程池**的运行时 —— 这是 ``TOKENIZERS_PARALLELISM`` 死锁的经典现场；
    * 它本身也不适合跨进程 pickle（体积大、句柄不可序列化）。

    所以父进程只传 ``(name, prefer_local)`` 这两个字符串，子进程自己加载。
    :func:`run_pack` 还会显式用 ``spawn`` 上下文，双保险。
    """
    global _WORKER_ENCODER
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _WORKER_ENCODER = _load_encoder(tokenizer_name, prefer_local=prefer_local)


def _load_encoder(name: str, *, prefer_local: bool) -> Encoder:
    """Load ``name``, trying the local cache first when asked."""
    if prefer_local:
        try:
            return HFTokenizer(name, local_files_only=True)
        except Exception:  # noqa: BLE001, S110 - 缓存未命中是正常路径，有意静默回退
            pass
    return HFTokenizer(name, local_files_only=False)


def set_worker_encoder(encoder: Encoder) -> None:
    """Install the encoder used by :func:`_tokenize_one` in the current process.

    单进程路径与单测都从这里注入；多进程路径反过来，由子进程的 initializer 调用
    :func:`_init_tokenize_worker` 自行构建。
    """
    global _WORKER_ENCODER
    _WORKER_ENCODER = encoder


def tokenize_repo(record: dict[str, Any], encoder: Encoder) -> dict[str, Any]:
    """Tokenize one repo document into a flat id stream, **one EOS per repo**.

    分工与 ``repo_document`` 严格一致（都走 :func:`repo_pieces`）：

    * ``<|repo_name|>{repo}\\n`` 只在仓库开头编码一次；
    * 每个文件是 ``<|file_sep|>{path}\\n{code}``，文件与文件之间**没有** EOS ——
      跨文件上下文正是仓库级打包的意义所在；
    * 整个仓库文档末尾补一个 EOS，作为训练样本的文档终止符。

    逐片编码（而不是整篇编码）是为了拿到**精确的分语言 token 数**：一个仓库可能同时含
    py/js 文件，整篇编码后就只能按字节比例估。片与片的边界都落在 ``\\n`` 上，BPE 跨片
    合并不存在，因此 ``encode(各片) 拼接 == encode(repo_document)``（单测锁定）。
    """
    pieces = repo_pieces(record["repo_name"], record["files"])
    ids: list[int] = []
    counts: dict[str, int] = {}
    for piece in pieces:
        piece_ids = encoder.encode(piece.text)
        ids.extend(piece_ids)
        counts[piece.lang] = counts.get(piece.lang, 0) + len(piece_ids)
    ids.append(int(encoder.eos_token_id))
    last_lang = pieces[-1].lang if pieces else ""
    counts[last_lang] = counts.get(last_lang, 0) + 1
    return {
        "repo_name": record["repo_name"],
        "ids": ids,
        "counts": counts,
        "files": len(record.get("files", [])),
    }


def _tokenize_one(record: dict[str, Any]) -> dict[str, Any]:
    """Picklable worker entry point: uses the process-global encoder."""
    encoder = _WORKER_ENCODER
    if encoder is None:  # pragma: no cover - initializer 保证非空
        raise RuntimeError("tokenize worker 未初始化")
    return tokenize_repo(record, encoder)


def _iter_repo_records(paths: list[Path], *, shuffle: bool, seed: int) -> Iterator[dict[str, Any]]:
    """Yield repo documents, shuffled **within** each bucket as well as across buckets.

    只打乱 64 个桶文件的顺序是不够的：桶内仍是"一级桶按仓库哈希分组 → 桶内按 repo 名
    字典序遍历"的顺序，训练会连续看到名字相邻的仓库。所以这里把**单个桶整体读进内存**
    再按 seed 洗牌（一个桶只有全量的 1/64，几十到一两百 MB，可控），然后才 yield。
    """
    order = list(paths)
    if shuffle:
        random.Random(seed).shuffle(order)
    for path in order:
        records: list[dict[str, Any]] = []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
            records.extend(batch.to_pylist())
        if shuffle:
            # 以"桶名"为种子：同一份输入重跑得到同一顺序，可复现。
            random.Random(f"{seed}:{path.name}").shuffle(records)
        yield from records


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
@dataclass
class PackResult:
    out_dir: Path
    manifest_path: Path
    stats: PackStats
    shards: list[ShardInfo]
    tokenizer: TokenizerInfo | None
    elapsed_sec: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": PACK_MANIFEST_SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "out_dir": str(self.out_dir),
            "tokenizer": self.tokenizer.as_dict() if self.tokenizer else None,
            "stats": self.stats.as_dict(),
            "shards": [shard.as_dict() for shard in self.shards],
            "elapsed_sec": round(self.elapsed_sec, 3),
        }


def run_pack(
    *,
    final_root: Path,
    scored_root: Path,
    out_dir: Path,
    langs: list[str],
    config: PackerConfig | None = None,
    encoder: Encoder | None = None,
    tokenizer_name: str = DEFAULT_TOKENIZER,
    prefer_local_tokenizer: bool = True,
    work_dir: Path | None = None,
    resume: bool = False,
    keep_work: bool = False,
    progress: Callable[[str], None] | None = None,
) -> PackResult:
    """Pack the final corpus into ``uint32`` mmap shards.

    ``encoder`` 参数存在是为了让单测注入一个假 tokenizer（不下载 Qwen 权重、
    不需要 GPU）；生产路径用 ``tokenizer_name`` 走 :func:`resolve_tokenizer`。
    注入 encoder 时只支持 ``workers=1``：多进程的子进程必须自己从
    ``tokenizer_name`` 构建 tokenizer（见 :func:`_init_tokenize_worker`）。

    ``resume=True`` 会比对**配置指纹与输入指纹**再决定是否复用旧产物；不匹配就报错
    而不是静默重打包/静默复用 —— 后者会让报告里的数字与 config 对不上。

    ``keep_work=False`` 时成功后删除 ``work_dir``：两级外存桶是**选中语料的两份完整
    副本**，云端全量时约 20~30 GB，留着没有用处。
    """
    import time

    started = time.perf_counter()
    config = config or PackerConfig()
    config.validate()
    if encoder is not None and config.workers > 1:
        raise ValueError(
            "注入 encoder 的路径只支持 workers=1；多进程请改用 tokenizer_name，"
            "让子进程自行构建（避免 Rust tokenizer 跨 fork/pickle）"
        )
    out_dir = Path(out_dir)
    work_dir = Path(work_dir) if work_dir is not None else out_dir / "_work"
    manifest_path = out_dir / PACK_MANIFEST_NAME
    fingerprint = _input_fingerprint(Path(final_root), langs)

    if resume and manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if payload.get("schema") == PACK_MANIFEST_SCHEMA:
            expected_tokenizer = (
                tokenizer_name if encoder is None else getattr(encoder, "name", "injected")
            )
            _verify_resume(
                payload,
                config=config,
                fingerprint=fingerprint,
                tokenizer_name=expected_tokenizer,
            )
            _notify(progress, f"⏭ 续跑命中：{manifest_path}（配置与输入指纹一致）")
            return _result_from_manifest(payload, manifest_path)
    # 走到这里说明要真的重写：先清掉上一轮的 manifest 与分片。
    # 不清的话，语料变少时残留的高序号分片会被读取端一并扫进来（实测可复现）。
    stale = _clear_previous_outputs(out_dir)
    if stale:
        _notify(progress, f"🧹 清理上一轮遗留分片 {stale} 个（避免旧尾部混进新包）")

    out_dir.mkdir(parents=True, exist_ok=True)
    _notify(progress, "① 统计分语言字节数")
    totals = _count_bytes_by_lang(Path(scored_root), Path(final_root), langs)
    fractions = _mix_fractions(totals, config.language_mix)
    _notify(progress, f"   字节总量 {totals} → 保留比例 {_round(fractions)}")

    stats = PackStats()
    _notify(progress, f"② 配比 + FIM → {config.buckets} 个外存桶")
    doc_paths = _spill_doc_buckets(
        iter_final_rows_multi(Path(scored_root), Path(final_root), langs),
        bucket_dir=work_dir / "buckets_repo",
        config=config,
        fractions=fractions,
        stats=stats,
    )

    _notify(progress, "③ 桶内仓库级拼接 → 二级 Shuffle")
    repo_paths = _build_repo_buckets(doc_paths, out_dir=work_dir / "buckets_shuffled", config=config)

    _notify(progress, "④ Tokenize + 定长拼接")
    tokenizer_info: TokenizerInfo | None = None
    if encoder is None:
        if config.workers <= 1:
            # 单进程：一次加载，既编码又提供 manifest 信息。
            encoder, tokenizer_info = resolve_tokenizer(
                tokenizer_name, prefer_local=prefer_local_tokenizer
            )
        else:
            # 多进程：父进程这份**只**用来记录 manifest（name / 缓存路径 / 词表大小），
            # 真正的编码由子进程自己加载，避免 Rust tokenizer 跨进程。
            _, tokenizer_info = resolve_tokenizer(
                tokenizer_name, prefer_local=prefer_local_tokenizer
            )
    else:
        tokenizer_info = TokenizerInfo(
            name=getattr(encoder, "name", "injected"),
            resolved_path=getattr(encoder, "name", "injected"),
            vocab_size=0,
            local_files_only=False,
        )

    writer = TokenShardWriter(out_dir, seq_len=config.seq_len, shard_tokens=config.shard_tokens)
    records = _iter_repo_records(repo_paths, shuffle=True, seed=config.seed)

    if config.workers <= 1:
        if encoder is None:  # pragma: no cover - 上面已保证非空
            raise RuntimeError("单进程路径缺少 encoder")
        set_worker_encoder(encoder)
        for record in records:
            _absorb(writer, stats, _tokenize_one(record), progress)
    else:
        import multiprocessing as mp

        # 显式 spawn：Linux 默认 fork 会把父进程里已启动线程池的 Rust tokenizer
        # 复制给子进程，是 TOKENIZERS_PARALLELISM 死锁的经典现场。
        ctx = mp.get_context("spawn")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        with ctx.Pool(
            processes=config.workers,
            initializer=_init_tokenize_worker,
            initargs=(tokenizer_name, prefer_local_tokenizer),
        ) as pool:
            for record in pool.imap(_tokenize_one, records, chunksize=8):
                _absorb(writer, stats, record, progress)

    shards = writer.close()
    stats.dropped_tail_tokens = writer.dropped_tail_tokens
    stats.seqs = sum(shard.samples for shard in shards)
    stats.tokens = sum(shard.tokens for shard in shards)
    _assert_token_identity(stats)
    if stats.seqs == 0:
        raise RuntimeError(
            "打包产出 0 条序列：检查 final/ 是否为空、language_mix 是否把比例压到 0"
        )

    result = PackResult(
        out_dir=out_dir,
        manifest_path=manifest_path,
        stats=stats,
        shards=shards,
        tokenizer=tokenizer_info,
        elapsed_sec=time.perf_counter() - started,
    )
    payload = result.as_dict()
    payload["config"] = config.as_dict()
    payload["byte_totals_by_lang"] = totals
    payload["keep_fractions"] = fractions
    payload["input_fingerprint"] = fingerprint
    atomic_write_text(
        manifest_path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    if not keep_work:
        # 两级桶是选中语料的两份完整副本；成功落盘后没有保留价值。
        shutil.rmtree(work_dir, ignore_errors=True)
    _notify(progress, f"✅ {stats.seqs:,} 条序列 / {stats.tokens:,} tokens → {out_dir}")
    return result


def _absorb(
    writer: TokenShardWriter,
    stats: PackStats,
    record: dict[str, Any],
    progress: Callable[[str], None] | None,
) -> None:
    stats.repos += 1
    stats.files += int(record.get("files", 0))
    for lang, count in record["counts"].items():
        stats.tokens_by_lang[lang] = stats.tokens_by_lang.get(lang, 0) + int(count)
    writer.add_tokens(record["ids"])
    if progress is not None and stats.repos % 5000 == 0:
        progress(f"   {stats.repos} 个仓库，{sum(stats.tokens_by_lang.values()):,} tokens")


def _result_from_manifest(payload: dict[str, Any], manifest_path: Path) -> PackResult:
    known = set(PackStats.__dataclass_fields__)
    stats = PackStats(
        **{
            key: (dict(value) if isinstance(value, dict) else value)
            for key, value in payload.get("stats", {}).items()
            if key in known
        }
    )
    shards = [
        ShardInfo(
            file=item["file"],
            samples=int(item["num_samples"]),
            seq_len=int(item["seq_len"]),
            tokens=int(item["num_tokens"]),
        )
        for item in payload.get("shards", [])
    ]
    raw = payload.get("tokenizer")
    tokenizer = TokenizerInfo(**raw) if raw else None
    return PackResult(
        out_dir=Path(payload.get("out_dir", manifest_path.parent)),
        manifest_path=manifest_path,
        stats=stats,
        shards=shards,
        tokenizer=tokenizer,
        elapsed_sec=0.0,
    )


def _input_fingerprint(final_root: Path, langs: list[str]) -> dict[str, Any]:
    """Fingerprint of the inputs a pack actually consumed.

    取 ``final_manifest.json`` 里每语言的 ``kept_digest / removed_digest``：它们正是
    L3 与去污的输入指纹，重跑 finalize 或重跑上游都会变。拿不到就返回 ``{}``，
    此时续跑校验会显式提示"无法校验"，而不是假装通过。
    """
    manifest_path = Path(final_root) / "final_manifest.json"
    if not manifest_path.is_file():
        return {}
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    langs_block = payload.get("langs") or {}
    fingerprint: dict[str, Any] = {
        "final_manifest_schema": payload.get("schema"),
        "langs": {},
    }
    for lang in langs:
        block = langs_block.get(lang) or {}
        fingerprint["langs"][lang] = {
            "kept_digest": block.get("kept_digest"),
            "removed_digest": block.get("removed_digest"),
            "final": block.get("final"),
        }
    fingerprint["totals"] = (payload.get("totals") or {}).get("final")
    return fingerprint


def _verify_resume(
    payload: dict[str, Any],
    *,
    config: PackerConfig,
    fingerprint: dict[str, Any],
    tokenizer_name: str | None = None,
) -> None:
    """Refuse to reuse a pack whose config or inputs differ from the manifest.

    不校验就续跑的两种失败模式都很贵：配置变了却复用旧 bin（报告里的 seq_len/FIM 比例
    与实际数据不符），或者输入变了却复用旧 bin（新语料根本没进包）。
    """
    stored_config = payload.get("config") or {}
    current = config.as_dict()
    diffs = {
        key: (stored_config.get(key), value)
        for key, value in current.items()
        if stored_config.get(key) != value
    }
    if diffs:
        raise ValueError(
            "pack 续跑被拒绝：配置与 manifest 不一致 —— "
            + json.dumps(diffs, ensure_ascii=False)
            + "。确认要重打就加 --no-resume（或删掉 pack_manifest.json）。"
        )
    stored_tokenizer = (payload.get("tokenizer") or {}).get("name")
    if (
        tokenizer_name is not None
        and stored_tokenizer is not None
        and stored_tokenizer != tokenizer_name
    ):
        raise ValueError(
            f"pack 续跑被拒绝：tokenizer 与 manifest 不一致 —— "
            f"manifest={stored_tokenizer!r}，本次={tokenizer_name!r}。"
            "换词表必须重打（不加 --pack-resume）。"
        )
    stored_fp = payload.get("input_fingerprint")
    if not fingerprint:
        raise ValueError(
            "pack 续跑被拒绝：找不到 final/final_manifest.json，无法校验输入是否变化。"
            "先跑 `--stage 4 --only finalize`，或显式重打（不加 --resume）。"
        )
    if stored_fp is not None and stored_fp != fingerprint:
        raise ValueError(
            "pack 续跑被拒绝：final/ 的输入指纹与 manifest 不一致（L3 或去污产物重跑过）。"
            "请重打，否则新语料不会进包。"
        )


def _round(values: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 6) for key, value in values.items()}


def _notify(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)


def iter_final_rows_multi(
    scored_root: Path, final_root: Path, langs: list[str]
) -> Iterator[dict[str, Any]]:
    """Stream every language's final documents (whitelist-filtered, cluster backfilled)."""
    for lang in langs:
        yield from iter_final_rows(
            Path(scored_root) / lang,
            Path(final_root) / lang / FINAL_IDS_NAME,
            expect_complete=True,
        )


# --------------------------------------------------------------------------- #
# mmap 读取
# --------------------------------------------------------------------------- #
def read_pack_manifest(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} 不存在：先跑 mmap_packer 生成打包产物")
    return json.loads(path.read_text(encoding="utf-8"))


def load_shard_indexes(out_dir: Path) -> list[dict[str, Any]]:
    """Read every ``train_*.idx`` in ``out_dir``, ordered by shard number."""
    out_dir = Path(out_dir)
    paths = sorted(out_dir.glob("train_*.idx"))
    if not paths:
        raise FileNotFoundError(f"{out_dir} 下没有 train_*.idx")
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


class MmapTokenDataset:
    """Read-only view over packed ``uint32`` shards; ``.bin`` files are memory-mapped.

    ``__getitem__`` 只解引用 ``seq_len * 4`` 字节，一页内完成；随机读的 IOPS 上限由
    磁盘而非本类决定。``_maps`` 惰性打开：Windows 下 ``DataLoader`` 用 spawn 复制
    Dataset 对象，``np.memmap`` 无法 pickle，所以映射必须延迟到子进程首次访问时建立。
    """

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.indexes = load_shard_indexes(self.out_dir)
        self._verify_manifest()
        self.seq_len = int(self.indexes[0]["seq_len"])
        self._cumulative: list[int] = []
        total = 0
        for item in self.indexes:
            if int(item["seq_len"]) != self.seq_len:
                raise ValueError(
                    f"{item['file']} 的 seq_len 与首片不一致："
                    f"{item['seq_len']} vs {self.seq_len}"
                )
            total += int(item["num_samples"])
            self._cumulative.append(total)
        self._total = total
        self._maps: dict[int, np.memmap] = {}

    def _verify_manifest(self) -> None:
        """Cross-check on-disk shards against ``pack_manifest.json`` when present.

        目录扫描能读到"比 manifest 更多"的分片（旧一轮残留），这时 manifest 的
        tokens/seqs 与实际数据不符。宁可在这里失败，也不要让训练和报告各说各话。
        """
        manifest_path = self.out_dir / PACK_MANIFEST_NAME
        if not manifest_path.is_file():
            return
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        declared = [str(item.get("file")) for item in payload.get("shards") or []]
        on_disk = [str(item.get("file")) for item in self.indexes]
        if declared and declared != on_disk:
            raise ValueError(
                f"{self.out_dir} 的磁盘分片与 {PACK_MANIFEST_NAME} 不一致："
                f"manifest={declared}，磁盘={on_disk}。这是「上一轮残留分片」的典型症状，"
                "请重打（或让 mmap_packer 清理后重跑）。"
            )

    def __len__(self) -> int:
        return self._total

    def _map_for(self, shard: int) -> np.memmap:
        if shard not in self._maps:
            self._maps[shard] = np.memmap(
                self.out_dir / self.indexes[shard]["file"],
                dtype=np.uint32,
                mode="r",
                shape=(int(self.indexes[shard]["num_samples"]), self.seq_len),
            )
        return self._maps[shard]

    def locate(self, index: int) -> tuple[int, int]:
        if index < 0:
            index += self._total
        if not 0 <= index < self._total:
            raise IndexError(f"index {index} 超出 [0, {self._total})")
        lo, hi = 0, len(self._cumulative) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if index < self._cumulative[mid]:
                hi = mid
            else:
                lo = mid + 1
        shard = lo
        base = self._cumulative[shard - 1] if shard else 0
        return shard, index - base

    def __getitem__(self, index: int) -> np.ndarray:
        shard, offset = self.locate(index)
        return np.asarray(self._map_for(shard)[offset], dtype=np.uint32)


__all__ = [
    "DEFAULT_TOKENIZER",
    "FILE_SEP",
    "FIM_MIDDLE",
    "FIM_PREFIX",
    "FIM_SUFFIX",
    "PACK_MANIFEST_NAME",
    "PACK_MANIFEST_SCHEMA",
    "REPO_NAME_PREFIX",
    "Encoder",
    "FimOutcome",
    "MmapTokenDataset",
    "PackResult",
    "PackStats",
    "PackerConfig",
    "RepoPiece",
    "ShardInfo",
    "TokenShardWriter",
    "TokenizerInfo",
    "apply_fim",
    "group_repo_rows",
    "load_shard_indexes",
    "parse_language_mix",
    "read_pack_manifest",
    "repo_document",
    "repo_pieces",
    "resolve_tokenizer",
    "run_pack",
    "set_worker_encoder",
    "stable_bucket",
    "stable_unit",
    "tokenize_repo",
]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="mmap_packer",
        description="Stage 4A：仓库级拼接 → FIM → 外存 Shuffle → uint32 mmap 分片",
    )
    parser.add_argument("--final-root", type=Path, default=Path("data/scale/dedup/final"))
    parser.add_argument("--scored-root", type=Path, default=Path("data/scale/dedup/scored"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/scale/packed"))
    parser.add_argument("--work-dir", type=Path, default=None)
    parser.add_argument("--langs", default="python,javascript,cpp")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--fim-rate", type=float, default=DEFAULT_FIM_RATE)
    parser.add_argument("--fim-psm-ratio", type=float, default=DEFAULT_FIM_PSM_RATIO)
    parser.add_argument(
        "--language-mix",
        default="python=0.6,javascript=0.2,cpp=0.2",
        help="形如 python=0.6,javascript=0.2,cpp=0.2",
    )
    parser.add_argument("--buckets", type=int, default=DEFAULT_BUCKETS)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    langs = [item.strip() for item in args.langs.split(",") if item.strip()]
    config = PackerConfig(
        seq_len=args.seq_len,
        fim_rate=args.fim_rate,
        fim_psm_ratio=args.fim_psm_ratio,
        language_mix=parse_language_mix(args.language_mix),
        buckets=args.buckets,
        seed=args.seed,
        shard_tokens=args.shard_tokens,
        workers=args.workers,
    )
    result = run_pack(
        final_root=args.final_root,
        scored_root=args.scored_root,
        out_dir=args.out_dir,
        langs=langs,
        config=config,
        tokenizer_name=args.tokenizer,
        work_dir=args.work_dir,
        resume=args.resume,
        progress=print,
    )
    print(
        json.dumps(
            {
                "seqs": result.stats.seqs,
                "tokens": result.stats.tokens,
                "shards": len(result.shards),
                "manifest": str(result.manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
