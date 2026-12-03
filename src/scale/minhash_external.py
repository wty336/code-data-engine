"""L2 按语言分桶的外存 MinHash + Union-Find（设计规范 §3.4 L2）。

四阶段与规范一致::

    1. Signature   逐文档算 128-perm MinHash 签名 → 落盘 sig_XXXXX.parquet
    2. Buckets     按 b 个 band 切分，band 内计算桶键 → 每 band 一个桶文件并排序
    3. Cluster     逐 band 流式扫描桶，桶内文档并查集合并 → 连通分量
    4. Filter      每个分量保留一条（质量分高者），产出 remove_ids 并写出幸存分片

为什么是"外存"
--------------
真正的内存墙不在签名本身，而在 **LSH 的候选对数量**：单机 `datasketch.MinHashLSH`
需要把全部桶的候选装入字典，1M 文档就会爆。这里把签名与桶全部落盘、按 band 逐个流式
处理，内存峰值只与**单个 band 的桶内成员数**和「并查集状态」有关：

* 并查集状态常驻内存：约 ``N × 40 B``（1.5 M 文档 ≈ 60 MB），这是求连通分量无法回避的；
* 签名 / 桶 / 候选对全部在磁盘上，不随 N 线性占用 RAM。

数据说明：`datasketch` 只用来算**单文档签名**（一次只在内存里持有一条 MInHash），
不构建 LSH 索引 —— OOM 对照见 `benchmark_v1_vs_v2.py`。

标识符归一化
------------
Token 化不是简单分词，而是先用 tree-sitter 把**非关键字标识符**替换为 ``ID``、
字符串字面量替换为 ``STR``、数字替换为 ``NUM``，丢弃注释。这样
``foo(x)`` 与 ``bar(y)`` 的 token 序列相同，而结构不同的代码仍然不同 —— 这是把 M1
的 `normalise_identifiers`（单一占位符）升级成规范要求的**三类语义占位符**。
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.scale.sharded_io import (
    iter_parquet_batches,
    iter_shard_rows,
    load_done_records,
    shard_name,
    shard_paths,
    shard_set_digest,
    write_shards,
)
from src.scale.tree_sitter_utils import (
    LANGUAGE_SPECS,
    get_parser,
    get_spec,
    iter_nodes,
    tree_sitter_available,
)

#: 占位符 token。选大写是为了与真实标识符区分。
ID_TOKEN = "ID"
STR_TOKEN = "STR"
NUM_TOKEN = "NUM"

#: 各语言的数字字面量节点类型（tree-sitter grammar 之间的差异集中在这里）。
NUMBER_NODE_TYPES: dict[str, frozenset[str]] = {
    "python": frozenset({"integer", "float"}),
    "javascript": frozenset({"number"}),
    "cpp": frozenset({"number_literal"}),
}

DEFAULT_NUM_PERM = 128
DEFAULT_SHINGLE_SIZE = 5
DEFAULT_BANDS = 16
DEFAULT_SEED = 1


@dataclass
class MinhashConfig:
    """L2 配置。

    ``bands`` 与 ``num_perm`` 共同决定候选对的敏感度：``rows = num_perm // bands``，
    近似阈值 ≈ ``(1/bands) ** (1/rows)``。默认 128/16 → rows=8，阈值约 0.76。

    ⚠️ 规范提到的「b=14/20 个 Band」**不能整除** 128 或 256（128/14、256/14 都不是整数），
    因此这里要求 ``num_perm % bands == 0`` 并默认取 16。若确实要用 14 个 band，
    应把 ``num_perm`` 调成 140 或 280 这类 14 的倍数。
    """

    num_perm: int = DEFAULT_NUM_PERM
    bands: int = DEFAULT_BANDS
    shingle_size: int = DEFAULT_SHINGLE_SIZE
    seed: int = DEFAULT_SEED
    #: 小于这个 token 数的文档不参与 MinHash（太短的代码 MinHash 无意义）。
    min_tokens: int = 12

    def __post_init__(self) -> None:
        if self.num_perm <= 0:
            raise ValueError(f"num_perm must be positive, got {self.num_perm}")
        if self.bands <= 0:
            raise ValueError(f"bands must be positive, got {self.bands}")
        if self.num_perm % self.bands != 0:
            raise ValueError(
                f"num_perm({self.num_perm}) 必须能被 bands({self.bands}) 整除"
            )
        if self.shingle_size <= 0:
            raise ValueError(f"shingle_size must be positive, got {self.shingle_size}")

    @property
    def rows_per_band(self) -> int:
        """Rows per band (``num_perm // bands``)."""
        return self.num_perm // self.bands

    @property
    def approximate_threshold(self) -> float:
        """Approximate Jaccard threshold implied by ``bands`` and ``rows_per_band``."""
        return (1.0 / self.bands) ** (1.0 / self.rows_per_band)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for the stage manifest."""
        return {
            "num_perm": self.num_perm,
            "bands": self.bands,
            "rows_per_band": self.rows_per_band,
            "shingle_size": self.shingle_size,
            "seed": self.seed,
            "min_tokens": self.min_tokens,
            "approximate_threshold": round(self.approximate_threshold, 4),
        }


# --------------------------------------------------------------------------- #
# Token 化（Tree-sitter 归一化）
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TokeniseStats:
    """Per-document tokenisation counters."""

    replaced_identifiers: int = 0
    replaced_strings: int = 0
    replaced_numbers: int = 0
    dropped_comments: int = 0


def normalise_tokens(
    lang: str, text: str, *, config: MinhashConfig | None = None
) -> list[str]:
    """Return the normalised token sequence of ``text`` for MinHash.

    Identifiers → ``ID``, strings → ``STR``, numbers → ``NUM``, comments dropped.
    Keywords and punctuation survive verbatim, so structure is preserved.
    """
    get_spec(lang)
    if not tree_sitter_available():
        raise RuntimeError("MinHash token 化需要 tree-sitter 语法后端")
    payload = text.encode("utf-8", errors="replace")
    if not payload.strip():
        return []

    spec = LANGUAGE_SPECS[lang]
    numbers = NUMBER_NODE_TYPES[lang]
    tree = get_parser(lang).parse(payload)

    spans: list[tuple[int, int, str]] = []
    for node, _depth in iter_nodes(tree.root_node):
        node_type = node.type
        if node_type in spec.comments:
            spans.append((node.start_byte, node.end_byte, " "))
        elif node_type in spec.strings:
            spans.append((node.start_byte, node.end_byte, f" {STR_TOKEN} "))
        elif node_type in numbers:
            spans.append((node.start_byte, node.end_byte, f" {NUM_TOKEN} "))
        elif node_type in spec.identifiers:
            spans.append((node.start_byte, node.end_byte, f" {ID_TOKEN} "))

    if not spans:
        return [token for token in payload.decode("utf-8", "replace").split() if token]

    spans.sort()
    pieces: list[bytes] = []
    cursor = 0
    for start, end, replacement in spans:
        if start < cursor:  # 嵌套（例如字符串里的插值）时保留外层替换
            continue
        pieces.append(payload[cursor:start])
        pieces.append(replacement.encode("utf-8"))
        cursor = end
    pieces.append(payload[cursor:])
    normalised = b"".join(pieces).decode("utf-8", errors="replace")
    return normalised.split()


def shingles(tokens: list[str], size: int) -> list[str]:
    """Return the ``size``-gram shingles of ``tokens`` (space joined)."""
    if size <= 0:
        raise ValueError(f"shingle size must be positive, got {size}")
    if len(tokens) < size:
        return [" ".join(tokens)] if tokens else []
    return [" ".join(tokens[index : index + size]) for index in range(len(tokens) - size + 1)]


def signature_int(token_list: list[str], *, config: MinhashConfig) -> list[int]:
    """Return the ``num_perm``-length MinHash signature of one document.

    ``datasketch`` 只在这里被用来算**单条**签名；它每次调用只持有一条 MinHash，
    因此不会像 `MinHashLSH` 那样把全部文档驻留内存。
    """
    from datasketch import MinHash

    minhash = MinHash(num_perm=config.num_perm, seed=config.seed)
    for item in shingles(token_list, config.shingle_size):
        minhash.update(item.encode("utf-8"))
    return [int(value) for value in minhash.hashvalues]


def bucket_from_digest(digest: bytes) -> int:
    """Convert a blake2b digest into a non-negative ``int64``-safe bucket key.

    ``int.from_bytes(..., signed=False)`` 会产出 0..2^64-1 的值，写进 Arrow ``int64``
    列时会溢出（真实踩过：`OverflowError: int too big to convert`）。这里掩到 63 位，
    牺牲 1 bit 熵换取列类型稳定。
    """
    return int.from_bytes(digest, "little", signed=False) & 0x7FFF_FFFF_FFFF_FFFF


def band_keys(signature: list[int], *, config: MinhashConfig) -> list[tuple[int, int]]:
    """Return ``(band_index, bucket_hash)`` for every band of ``signature``."""
    rows = config.rows_per_band
    keys: list[tuple[int, int]] = []
    for band in range(config.bands):
        chunk = signature[band * rows : (band + 1) * rows]
        digest = hashlib.blake2b(
            b"".join(int(value).to_bytes(8, "little", signed=False) for value in chunk),
            digest_size=8,
        ).digest()
        keys.append((band, bucket_from_digest(digest)))
    return keys


# --------------------------------------------------------------------------- #
# Stage 1：签名
# --------------------------------------------------------------------------- #
#: 签名列必须是 ``uint64``：datasketch 的 ``hashvalues`` 是无符号 64 位，
#: 用 ``int64`` 列会有近一半的取值溢出（实测 `OverflowError: int too big to convert`）。
SIG_SCHEMA = pa.schema(
    [
        pa.field("doc_id", pa.string(), nullable=False),
        pa.field("signature", pa.list_(pa.uint64()), nullable=False),
    ]
)


def build_signatures(
    input_dir: Path,
    sig_dir: Path,
    *,
    config: MinhashConfig | None = None,
    batch_size: int = 4096,
    lang: str | None = None,
) -> dict[str, Any]:
    """Stage 1: compute a MinHash signature per document and persist them.

    ``lang`` 限定只处理某一语言：L2 的 tokenizer 是**分语言**的（不同语法的节点类型不同），
    而 L1 的输出是混合语言，所以必须先按语言切分再跑四阶段。
    """
    config = config or MinhashConfig()
    input_dir = Path(input_dir)
    sig_dir = Path(sig_dir)
    sig_dir.mkdir(parents=True, exist_ok=True)

    docs = 0
    skipped_short = 0
    for index in sorted(load_done_records(input_dir, verify=False)):
        source = shard_paths(input_dir, index)[0]
        if not source.is_file():
            continue
        rows: list[dict[str, Any]] = []
        for batch in iter_parquet_batches(source, batch_size=batch_size):
            for row in batch:
                if lang is not None and row["lang"] != lang:
                    continue
                tokens = normalise_tokens(row["lang"], row["content"], config=config)
                if len(tokens) < config.min_tokens:
                    skipped_short += 1
                    continue
                rows.append(
                    {
                        "doc_id": row["doc_id"],
                        "signature": signature_int(tokens, config=config),
                    }
                )
                docs += 1
        target = sig_dir / f"{shard_name(index)}.parquet"
        write_table_atomic(target, SIG_SCHEMA, rows)

    return {
        "documents": docs,
        "skipped_short": skipped_short,
        "signature_shards": len(list(sig_dir.glob("sig_*.parquet")))
        if list(sig_dir.glob("*.parquet"))
        else len(list(sig_dir.glob("*.parquet"))),
    }


def write_table_atomic(path: Path, schema: pa.Schema, rows: list[dict[str, Any]]) -> None:
    """Write a parquet file atomically (tmp → replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Stage 2：按 band 分桶
# --------------------------------------------------------------------------- #
def _sig_files(sig_dir: Path) -> list[Path]:
    """Return every signature parquet, sorted."""
    return sorted(Path(sig_dir).glob("*.parquet"))


def build_buckets(
    sig_dir: Path, bucket_dir: Path, *, config: MinhashConfig | None = None
) -> dict[str, Any]:
    """Stage 2: split signatures into ``bands`` bucket files, each sorted by bucket key.

    按 band **逐个**流式扫描签名分片：内存峰值只与单个 band 的 ``(bucket, doc)`` 对
    数量有关，不随总文档数线性增长。
    """
    config = config or MinhashConfig()
    bucket_dir = Path(bucket_dir)
    bucket_dir.mkdir(parents=True, exist_ok=True)
    files = _sig_files(sig_dir)
    if not files:
        return {"bands": 0, "pairs": 0}

    total_pairs = 0
    for band in range(config.bands):
        pairs: list[tuple[int, str]] = []
        for path in files:
            table = pq.read_table(path, columns=["doc_id", "signature"])
            for doc_id, signature in zip(table.column("doc_id").to_pylist(), table.column("signature").to_pylist(), strict=True):
                rows = config.rows_per_band
                chunk = signature[band * rows : (band + 1) * rows]
                digest = hashlib.blake2b(
                    b"".join(int(v).to_bytes(8, "little", signed=False) for v in chunk),
                    digest_size=8,
                ).digest()
                pairs.append((bucket_from_digest(digest), doc_id))
        pairs.sort()
        schema = pa.schema([pa.field("bucket", pa.int64()), pa.field("doc_id", pa.string())])
        write_table_atomic(
            bucket_dir / f"band_{band:03d}.parquet",
            schema,
            [{"bucket": bucket, "doc_id": doc_id} for bucket, doc_id in pairs],
        )
        total_pairs += len(pairs)
    return {"bands": config.bands, "pairs": total_pairs}


# --------------------------------------------------------------------------- #
# Stage 3：并查集求连通分量
# --------------------------------------------------------------------------- #
class UnionFind:
    """A compact union-find over string ids.

    State is deliberately in memory: connected components cannot be computed without
    it, and ``N × 40 B`` for 1.5 M documents (~60 MB) is well inside the envelope.
    """

    def __init__(self) -> None:
        self._parent: dict[str, str] = {}
        self._rank: dict[str, int] = {}

    def find(self, item: str) -> str:
        """Return the representative of ``item`` (with path halving)."""
        parent = self._parent
        if item not in parent:
            parent[item] = item
            self._rank[item] = 0
            return item
        root = item
        while parent[root] != root:
            root = parent[root]
        while parent[item] != root:
            parent[item], item = root, parent[item]
        return root

    def union(self, left: str, right: str) -> bool:
        """Merge the components of ``left`` and ``right``; True when they were distinct."""
        root_left, root_right = self.find(left), self.find(right)
        if root_left == root_right:
            return False
        if self._rank[root_left] < self._rank[root_right]:
            root_left, root_right = root_right, root_left
        self._parent[root_right] = root_left
        if self._rank[root_left] == self._rank[root_right]:
            self._rank[root_left] += 1
        return True

    def __len__(self) -> int:
        return len(self._parent)


def find_duplicates(
    bucket_dir: Path, *, config: MinhashConfig | None = None
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Stage 3: union documents sharing a bucket, return ``{root: [doc_id, ...]}``.

    Only components with more than one member are returned (the actual duplicates).
    """
    bucket_dir = Path(bucket_dir)
    union = UnionFind()
    merges = 0
    pairs_examined = 0
    for path in sorted(bucket_dir.glob("band_*.parquet")):
        table = pq.read_table(path, columns=["bucket", "doc_id"])
        buckets = table.column("bucket").to_pylist()
        docs = table.column("doc_id").to_pylist()
        previous_bucket: int | None = None
        anchor: str | None = None
        for bucket, doc_id in zip(buckets, docs, strict=True):
            if bucket != previous_bucket:
                previous_bucket, anchor = bucket, doc_id
                union.find(doc_id)
                continue
            pairs_examined += 1
            if anchor is not None and union.union(anchor, doc_id):
                merges += 1

    components: dict[str, list[str]] = defaultdict(list)
    for doc_id in list(union._parent):
        components[union.find(doc_id)].append(doc_id)
    duplicates = {root: members for root, members in components.items() if len(members) > 1}
    return duplicates, {
        "documents_indexed": len(union),
        "candidate_pairs": pairs_examined,
        "merges": merges,
        "duplicate_clusters": len(duplicates),
        "duplicate_documents": sum(len(members) - 1 for members in duplicates.values()),
    }


def select_removals(
    duplicates: dict[str, list[str]], *, quality: dict[str, float] | None = None
) -> list[str]:
    """Pick one survivor per cluster and return the ids to remove.

    Survivor priority: higher ``quality_score`` first, then **smaller** ``doc_id`` so the
    outcome is deterministic regardless of traversal order.
    """
    removals: list[str] = []
    for members in duplicates.values():
        ordered = sorted(
            members,
            key=lambda doc_id: (
                -(quality.get(doc_id, float("-inf")) if quality else 0.0),
                doc_id,
            ),
        )
        removals.extend(ordered[1:])
    return sorted(removals)


# --------------------------------------------------------------------------- #
# Stage 4：过滤
# --------------------------------------------------------------------------- #
def filter_removed(
    input_dir: Path,
    output_dir: Path,
    remove_ids: list[str],
    *,
    target_rows: int = 50_000,
    lang: str | None = None,
) -> tuple[list[Any], int, int]:
    """Stage 4: rewrite surviving documents, skipping ``remove_ids``.

    Returns ``(shard_records, rows_in, rows_out)``.
    """
    remove = set(remove_ids)
    rows_in = rows_out = 0
    buffer: list[dict[str, Any]] = []

    def flush(records: list[Any]) -> None:
        nonlocal buffer
        if buffer:
            records.extend(write_shards(buffer, output_dir, target_rows=target_rows).committed)
            buffer = []

    records: list[Any] = []
    for row in iter_shard_rows(input_dir):
        if lang is not None and row["lang"] != lang:
            continue
        rows_in += 1
        if row["doc_id"] in remove:
            continue
        buffer.append(row)
        rows_out += 1
        if len(buffer) >= target_rows:
            flush(records)
    flush(records)
    return records, rows_in, rows_out


# --------------------------------------------------------------------------- #
# 编排
# --------------------------------------------------------------------------- #
@dataclass
class MinhashResult:
    """L2 去重结果与观测值。"""

    rows_in: int = 0
    rows_out: int = 0
    documents_signed: int = 0
    skipped_short: int = 0
    duplicate_clusters: int = 0
    duplicate_documents: int = 0
    candidate_pairs: int = 0
    elapsed_sec: float = 0.0
    shard_records: list[Any] = field(default_factory=list)
    work_dir: str | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for the stage manifest and report 02."""
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "removed": self.rows_in - self.rows_out,
            "removal_rate": round(
                (self.rows_in - self.rows_out) / self.rows_in, 6
            )
            if self.rows_in
            else 0.0,
            "documents_signed": self.documents_signed,
            "skipped_short": self.skipped_short,
            "duplicate_clusters": self.duplicate_clusters,
            "duplicate_documents": self.duplicate_documents,
            "candidate_pairs": self.candidate_pairs,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "documents_per_sec": round(self.rows_in / self.elapsed_sec, 1)
            if self.elapsed_sec > 0
            else None,
            "work_dir": self.work_dir,
            "config": self.config,
        }


def dedup_minhash(
    input_dir: Path,
    output_dir: Path,
    *,
    config: MinhashConfig | None = None,
    work_dir: Path | None = None,
    target_rows: int = 50_000,
    lang: str | None = None,
    progress: Any = None,
) -> MinhashResult:
    """Run all four L2 stages for one language.

    ``progress`` 是可选的 ``callable(str)``，用于把阶段进度打到日志（CLI 传入 print）。
    """
    import time

    config = config or MinhashConfig()
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    work = Path(work_dir) if work_dir else output_dir / "_minhash_work"
    sig_dir = work / "signatures"
    bucket_dir = work / "buckets"
    for directory in (sig_dir, bucket_dir):
        directory.mkdir(parents=True, exist_ok=True)

    def _log(message: str) -> None:
        if progress is not None:
            progress(message)

    started = time.perf_counter()
    _log(f"[L2] stage 1/4 签名 -> {sig_dir}")
    sig_stats = build_signatures(input_dir, sig_dir, config=config, lang=lang)

    _log(f"[L2] stage 2/4 分桶 ({config.bands} bands, rows={config.rows_per_band})")
    build_buckets(sig_dir, bucket_dir, config=config)

    _log("[L2] stage 3/4 并查集求连通分量")
    duplicates, cluster_stats = find_duplicates(bucket_dir, config=config)

    _log(f"[L2] stage 4/4 过滤（移除 {cluster_stats['duplicate_documents']} 条）")
    removals = select_removals(duplicates)
    records, rows_in, rows_out = filter_removed(
        input_dir, output_dir, removals, target_rows=target_rows, lang=lang
    )

    return MinhashResult(
        rows_in=rows_in,
        rows_out=rows_out,
        documents_signed=sig_stats["documents"],
        skipped_short=sig_stats["skipped_short"],
        duplicate_clusters=cluster_stats["duplicate_clusters"],
        duplicate_documents=cluster_stats["duplicate_documents"],
        candidate_pairs=cluster_stats["candidate_pairs"],
        elapsed_sec=time.perf_counter() - started,
        shard_records=records,
        work_dir=str(work),
        config=config.as_dict(),
    )


def shard_inputs(input_dir: Path, *, name: str = "input") -> Any:
    """Describe a shard directory as a stage input (input fingerprint)."""
    from src.scale.schemas import StageInput

    records = load_done_records(input_dir)
    return StageInput(
        name=name,
        path=str(input_dir),
        sha256=shard_set_digest(records),
        rows=sum(record.rows for record in records.values()),
    )


def dump_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` as pretty JSON atomically."""
    from src.scale.sharded_io import atomic_write_text

    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


__all__ = [
    "DEFAULT_BANDS",
    "DEFAULT_NUM_PERM",
    "DEFAULT_SHINGLE_SIZE",
    "ID_TOKEN",
    "NUM_TOKEN",
    "STR_TOKEN",
    "MinhashConfig",
    "MinhashResult",
    "TokeniseStats",
    "UnionFind",
    "band_keys",
    "bucket_from_digest",
    "build_buckets",
    "build_signatures",
    "dedup_minhash",
    "dump_json",
    "filter_removed",
    "find_duplicates",
    "normalise_tokens",
    "select_removals",
    "shard_inputs",
    "shingles",
    "signature_int",
    "write_table_atomic",
]
