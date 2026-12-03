"""Stage 3A/3B：异构流式 BGE 向量抽取 + 多语言 OOF 质量分类器蒸馏（规范 §3.5）。

为什么这个模块可以先于 M2 结果落地
-----------------------------------
`semdedup_faiss.load_embeddings` 的输入就是本模块产出的向量分片；M2 的 L3 排在其
最后一步，**它本来就在等 3A**。所以 M3A 不是「抢跑」，而是把 M2 的最后一环补上：
服务器上 L1/L2 跑完后，可以直接用 :func:`run_local_embed` 出向量（CPU 路径，先用
V1 的 24,497 条或 L2 幸存池验证），再进 ``--only l3``。全量的 Ray + GPU 路径等
4090 空闲再换。

依赖分层（沿用 M1/M2 的写法，保证 CI 只装 ``.[dev]`` 也是绿的）
--------------------------------------------------------------
* 文本准备、记录构造、质量特征、OOF 蒸馏都是**纯 numpy / sklearn**，本地可跑；
* :class:`SentenceTransformerEncoder` 与 :class:`EmbedActor` 懒加载
  ``sentence_transformers`` / ``torch``；
* :func:`run_ray_embed` 懒加载 ``ray``，本地测试用 ``pytest.importorskip("ray")``。

四个已固化的口径（不要在下游悄悄改）
------------------------------------
1. **输入文本是 ``content`` 的头部，不是 V1 的 ``instruction``**。V1 的 instruction 是
   后训练的问题描述，V2 预训练语料里没有这一列。V1 vs V2 的 L3 回归对比在
   ``benchmark_v1_vs_v2`` 里做（那边才按 instruction 编码），这里不要混。
2. **截断按字符预算**（默认 2,048 字符，约 512 token 的安全上界）。273 万条逐条
   tokenizer 编码是额外的 CPU 阶段，还会与 GPU 抢资源；bge 的 ``max_seq_length``
   本来就会再截一次。需要精确口径时给 :func:`truncate_for_embedding` 传 ``tokenizer``。
3. **向量以 float16 list 落盘**：2.73 M × 384 × 2 B ≈ 2.1 GB，与规范 §3.5 的估算一致；
   :func:`load_vectors` 读回时再升 float32。
4. **向量必须是有限值**。NaN 会让 ``cosine >= threshold`` 恒为 False，去重静默失效
   且不报错 —— 所以在写盘前就抛 :class:`ValueError`，宁可在边界炸掉。

关于分片布局
------------
本地路径（:func:`run_local_embed`）**一个输入分片对应一个输出分片**，索引相同：

* 断点续跑只需看 ``emb_dir/shard_XXXXX.done``，不必从头重新编码；
* 质量打分阶段可以逐分片按 ``doc_id`` join 回 ``ast_metrics_json``，不需要建全量索引；
* 代价是单分片最大到 5 万条（≈40 MB parquet），由 ``chunk_rows`` 控制写入时的内存。

Ray 路径无法保证与输入分片对齐（它会重分区），所以走 :func:`write_embedding_shards`
的通用切分（默认 2,000 行/片）。两条路径产出的文件都被 ``load_embeddings`` 按
``*.parquet`` 读取，下游无差异；文件名沿用 ``sharded_io`` 的 ``shard_XXXXX.parquet``，
而不是规范里示意性的 ``emb_shard_XXXXX.parquet`` —— 只为不重写一套原子提交逻辑。
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.scale.schemas import (
    ALLOWED_LANGUAGES,
    CODE_FILE_RECORD_ARROW_SCHEMA,
    UNSCORED,
)
from src.scale.sharded_io import (
    ShardRecord,
    commit_shard,
    iter_parquet_batches,
    load_done_records,
    peak_rss_mb,
    shard_paths,
    write_shards,
)

__all__ = [
    "AST_FEATURE_KEYS",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL_NAME",
    "EMBEDDING_ARROW_SCHEMA",
    "EMBEDDING_DIM",
    "TEACHER_SYSTEM_PROMPT",
    "EmbedActor",
    "OofReport",
    "QualityModel",
    "QualityScores",
    "SentenceTransformerEncoder",
    "apply_quality_scores",
    "build_feature_matrix",
    "build_quality_features",
    "build_teacher_prompt",
    "calibrate_language_thresholds",
    "cohens_kappa",
    "double_score_agreement",
    "encode_rows",
    "evaluate_quality_by_lang",
    "load_teacher_scores",
    "make_oof_predictions",
    "parse_teacher_score",
    "quality_feature_names",
    "quality_metrics",
    "run_local_embed",
    "run_ray_embed",
    "score_shards",
    "score_teacher_pool",
    "stratified_teacher_sample",
    "summarise_scores",
    "table_to_vectors",
    "train_quality_model",
    "truncate_for_embedding",
    "write_embedding_shards",
]

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
#: BGE-small-en-v1.5 的输出维度。与 V1 `src/curation/dedup.py` 用同一个模型、同一维度，
#: 这样 02 报告的 V1 vs V2 回归才是「比算法」而不是「比模型」（M2 记录 §4 的结论）。
EMBEDDING_DIM = 384

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"

#: 模型自身的最大上下文。截断到字符预算后仍可能超，交给模型内部再截一次。
DEFAULT_MAX_TOKENS = 512

#: 字符预算 ≈ 512 token 的安全上界（代码约 3~4 字符/token，取保守值）。
DEFAULT_MAX_CHARS = 2048

DEFAULT_BATCH_SIZE = 256

#: 每批写入 Parquet 的行数。embedding 行是 384 个 Python float（≈9 KB），
#: 10,000 行就会让 Arrow 转换瞬间吃掉几百 MB，故取小值。
EMBEDDING_CHUNK_ROWS = 1000

#: Ray/流式路径的输出分片行数：2,000 行 ≈ 18 MB 的 Python 浮点对象，峰值可控。
EMBEDDING_SHARD_ROWS = 2000

#: embedding 分片的物理布局。列名/类型与 `semdedup_faiss.load_embeddings` 的读取逻辑对齐。
EMBEDDING_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        ("doc_id", pa.string()),
        ("lang", pa.string()),
        # 用变长 list 而不是 fixed_size_list：pyarrow 的 fixed_size_list 在旧版本上
        # 与 `to_pylist` 的往返行为不一致，变长 list 的兼容性更好，读回时按维度校验。
        ("embedding", pa.list_(pa.float16())),
        ("quality_score", pa.float32()),
    ]
)


# --------------------------------------------------------------------------- #
# 1. 文本准备
# --------------------------------------------------------------------------- #
def truncate_for_embedding(
    content: str,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    tokenizer: Any | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Return the head of ``content`` that goes into the embedding model.

    With ``tokenizer=None`` this is a **character budget**, cut back to the last
    newline in its second half so a half statement is not embedded wholesale.
    Passing a tokenizer switches to true token truncation (used when the report
    needs the "first 512 tokens" wording to be literal).
    """
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    text = content.replace("\r\n", "\n").replace("\r", "\n")
    if tokenizer is not None:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > max_tokens:
            text = tokenizer.decode(ids[:max_tokens])
        return text.strip()

    if len(text) <= max_chars:
        return text.strip()
    head = text[:max_chars]
    newline = head.rfind("\n")
    if newline >= max_chars // 2:
        head = head[:newline]
    return head.rstrip()


# --------------------------------------------------------------------------- #
# 2. 编码器
# --------------------------------------------------------------------------- #
class TextEncoder(Protocol):
    """Minimal encoder interface, mirroring V1's ``TextEncoder`` (kept local)."""

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """`bge-small-en-v1.5` 的默认封装（与 V1 同模型）。

    ``fp16`` **只在 CUDA 上开**：PyTorch 的 CPU half 有部分算子没有实现，会静默
    回退或直接报错，把「精度开关」变成一个不稳定的环境依赖。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        device: str | None = None,
        batch_size: int = 128,
        fp16: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = (
            SentenceTransformer(model_name, device=device)
            if device is not None
            else SentenceTransformer(model_name)
        )
        self._model.max_seq_length = max_tokens
        self._device = device or str(getattr(self._model, "device", "cpu"))
        if fp16 and self._device.startswith("cuda"):
            self._model.half()
        self._batch_size = batch_size

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)


# --------------------------------------------------------------------------- #
# 3. 记录 → 向量（纯 numpy，可离线单测）
# --------------------------------------------------------------------------- #
def _check_vector(vector: Any, doc_id: str, dim: int) -> np.ndarray:
    """Validate one encoder output.

    A wrong dimension means "the model changed" and a NaN means "this vector will
    never be near anything" -- both must fail here, not silently survive into L3.
    """
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    if array.size != dim:
        raise ValueError(
            f"encoder returned a {array.size}-d vector for {doc_id}, expected {dim}; "
            "did the model or its pooling change?"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"encoder returned a non-finite vector for {doc_id}")
    return array


def encode_rows(
    rows: Iterable[dict[str, Any]],
    encoder: TextEncoder,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_chars: int = DEFAULT_MAX_CHARS,
    dim: int = EMBEDDING_DIM,
    quality_scores: dict[str, float] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield embedding records for ``rows`` (``doc_id`` / ``lang`` / ``content``).

    Batching is by ``batch_size`` rows, so a 50,000-row shard never materialises
    all texts at once. ``quality_scores`` lets Stage 3B attach a score that was
    already known (used when re-embedding a scored pool).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    buffer: list[dict[str, Any]] = []

    def flush() -> Iterator[dict[str, Any]]:
        nonlocal buffer
        if not buffer:
            return
        texts = [truncate_for_embedding(row["content"], max_chars=max_chars) for row in buffer]
        vectors = np.asarray(encoder.encode(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(buffer):
            raise ValueError(
                f"encoder returned shape {vectors.shape} for {len(buffer)} texts"
            )
        for row, vector in zip(buffer, vectors, strict=True):
            array = _check_vector(vector, str(row["doc_id"]), dim)
            score = UNSCORED
            if quality_scores is not None:
                score = quality_scores.get(str(row["doc_id"]), UNSCORED)
            yield {
                "doc_id": str(row["doc_id"]),
                "lang": str(row.get("lang") or ""),
                "embedding": array.astype(np.float16).tolist(),
                "quality_score": score,
            }
        buffer = []

    for row in rows:
        buffer.append(row)
        if len(buffer) >= batch_size:
            yield from flush()
    yield from flush()


# --------------------------------------------------------------------------- #
# 4. 分片写出与本地全量路径
# --------------------------------------------------------------------------- #
def write_embedding_shards(
    records: Iterable[dict[str, Any]],
    emb_dir: Path,
    *,
    target_rows: int = EMBEDDING_SHARD_ROWS,
    resume: bool = False,
) -> Any:
    """Write embedding records as atomically committed shards (streaming path)."""
    return write_shards(
        records,
        Path(emb_dir),
        target_rows=target_rows,
        # 行大小几乎恒定（384×2 B + 两个字符串），按行切分即可；按字节切只会让分片数
        # 随 content 长度漂移，报告的复现性变差。
        target_bytes=None,
        resume=resume,
        schema=EMBEDDING_ARROW_SCHEMA,
        chunk_rows=EMBEDDING_CHUNK_ROWS,
    )


def _iter_content_rows(
    parquet_path: Path,
    *,
    languages: set[str] | None = None,
    read_batch_size: int = 4096,
) -> Iterator[dict[str, Any]]:
    """Stream one Stage 1 shard, optionally filtered to ``languages``."""
    for batch in iter_parquet_batches(parquet_path, batch_size=read_batch_size):
        for row in batch:
            if languages is not None and str(row.get("lang")) not in languages:
                continue
            yield row


def run_local_embed(
    stage1_dir: Path,
    emb_dir: Path,
    *,
    encoder: TextEncoder,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_chars: int = DEFAULT_MAX_CHARS,
    languages: Sequence[str] | None = None,
    resume: bool = True,
    limit_rows: int | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Encode every committed Stage 1 shard into **1:1 indexed** embedding shards.

    This is the path M2's L3 uses: it needs no Ray and resumes at shard granularity
    (a ``kill -9`` costs at most the shard in flight, not the whole pool).
    ``languages`` filters rows before encoding — cheap way to try one language first.
    """
    stage1_dir = Path(stage1_dir)
    emb_dir = Path(emb_dir)
    languages_set = set(languages) if languages else None
    if languages_set is not None:
        unknown = languages_set - set(ALLOWED_LANGUAGES)
        if unknown:
            raise ValueError(f"unknown languages {sorted(unknown)}")
    if limit_rows is not None and resume:
        # 只编码一个分片的前 N 行却给它写 `.done`：下次续跑会把残缺分片当成已完成，
        # 剩下的行永久丢失。限制行数只能落在一次性冒烟目录里。
        raise ValueError(
            "limit_rows 与 resume=True 不能组合：残缺分片会被当成已完成；"
            "请给冒烟运行单独一个 emb_dir 并传 resume=False（CLI：--no-resume / --embed-limit-rows）"
        )

    stage_indexes = sorted(load_done_records(stage1_dir, verify=False))
    if not stage_indexes:
        raise FileNotFoundError(f"{stage1_dir} 下没有已提交分片（缺 .done？）")
    already = load_done_records(emb_dir, verify=False) if resume else {}

    started = time.perf_counter()
    written: list[ShardRecord] = []
    skipped: list[int] = []
    rows_encoded = 0
    progress = _progress_bar(show_progress, total=len(stage_indexes), desc="embed")
    try:
        for index in stage_indexes:
            if index in already:
                skipped.append(index)
                continue
            if limit_rows is not None and rows_encoded >= limit_rows:
                break
            parquet_path, _, _ = shard_paths(stage1_dir, index)
            records = encode_rows(
                _iter_content_rows(parquet_path, languages=languages_set),
                encoder,
                batch_size=batch_size,
                max_chars=max_chars,
            )
            remaining = None if limit_rows is None else limit_rows - rows_encoded
            if remaining is not None:
                records = _take(records, remaining)
            record = commit_shard(
                emb_dir,
                index,
                records,
                schema=EMBEDDING_ARROW_SCHEMA,
                chunk_rows=EMBEDDING_CHUNK_ROWS,
            )
            written.append(record)
            rows_encoded += record.rows
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()

    elapsed = time.perf_counter() - started
    return {
        "stage": "stage3a_embed",
        "encoder": type(encoder).__name__,
        "input_dir": str(stage1_dir),
        "output_dir": str(emb_dir),
        "shards_written": len(written),
        "shards_skipped": len(skipped),
        "rows_encoded": rows_encoded,
        "elapsed_sec": round(elapsed, 3),
        "docs_per_sec": round(rows_encoded / elapsed, 2) if elapsed > 0 else None,
        "peak_rss_mb": peak_rss_mb(),
        "layout": "1:1 with stage1 shard indexes",
    }


def _take(iterator: Iterator[dict[str, Any]], count: int) -> Iterator[dict[str, Any]]:
    """Yield at most ``count`` items (avoids importing itertools just for islice)."""
    for index, item in enumerate(iterator):
        if index >= count:
            return
        yield item


def _progress_bar(enabled: bool, *, total: int, desc: str = "shards") -> Any:
    """Return a tqdm bar, or None when disabled / tqdm is missing."""
    if not enabled or total <= 0:
        return None
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm 是主依赖
        return None
    return tqdm(total=total, desc=desc, unit="shard")


# --------------------------------------------------------------------------- #
# 5. Ray Data 路径（云端，懒加载）
# --------------------------------------------------------------------------- #
def _prepare_ray_batch(batch: pa.Table, *, max_chars: int = DEFAULT_MAX_CHARS) -> pa.Table:
    """CPU 侧先截断再交给 GPU：GPU 只该看到真正要编码的字符。"""
    contents = batch.column("content").to_pylist()
    return pa.table(
        {
            "doc_id": batch.column("doc_id"),
            "lang": batch.column("lang"),
            "text": pa.array(
                [truncate_for_embedding(text, max_chars=max_chars) for text in contents],
                type=pa.string(),
            ),
        }
    )


class EmbedActor:
    """Ray GPU Actor：模型只初始化一次，batch 内一次前向。

    Ray 的 ``map_batches`` 会按 ``batch_size`` 送 Python 对象；把模型放进 Actor 的
    ``__init__`` 是唯一能避免「每条文档重建一次模型」的写法。
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        device: str = "cuda",
        fp16: bool = True,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "EmbedActor 需要 CUDA，但 torch.cuda.is_available() 为 False；"
                "要么修驱动，要么用 device='cpu' 走本地路径"
            )
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_tokens
        if fp16 and device.startswith("cuda"):
            self.model.half()

    def __call__(self, batch: pa.Table) -> pa.Table:
        texts = batch.column("text").to_pylist()
        vectors = np.asarray(
            self.model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        half = [row.astype(np.float16).tolist() for row in vectors]
        return pa.table(
            {
                "doc_id": batch.column("doc_id"),
                "lang": batch.column("lang"),
                "embedding": pa.array(half, type=pa.list_(pa.float16())),
            }
        )


def run_ray_embed(
    stage1_dir: Path,
    emb_dir: Path,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_chars: int = DEFAULT_MAX_CHARS,
    gpu: bool = True,
    actors: int = 1,
    gpus_per_actor: int = 1,
    resume: bool = True,
    limit_rows: int | None = None,
) -> dict[str, Any]:
    """Full-pool embedding through Ray Data (cloud path; CPU truncate → GPU encode).

    The GPU stage is a colocated actor pool: ``actors=1, gpus_per_actor=1`` on a single
    4090, which is what the acceptance item asks for (docs/s + backpressure). Ray's
    own ``ds.stats()`` is returned in the summary because the backpressure curve
    belongs to the operator, not to this driver process.
    """
    try:
        import ray
    except ImportError as exc:  # pragma: no cover - 云端才有
        raise RuntimeError(
            "run_ray_embed 需要 Ray：pip install -e '.[scale]'"
        ) from exc

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    started = time.perf_counter()
    dataset = ray.data.read_parquet(str(Path(stage1_dir) / "*.parquet"))
    if limit_rows is not None:
        dataset = dataset.limit(limit_rows)
    dataset = dataset.map_batches(
        _prepare_ray_batch,
        batch_format="pyarrow",
        batch_size=4096,
        fn_kwargs={"max_chars": max_chars},
    )
    actor_kwargs: dict[str, Any] = {
        "model_name": model_name,
        "batch_size": batch_size,
        "device": "cuda" if gpu else "cpu",
        "fp16": gpu,
    }
    dataset = dataset.map_batches(
        EmbedActor,
        batch_format="pyarrow",
        batch_size=batch_size,
        num_gpus=gpus_per_actor if gpu else 0,
        concurrency=actors,
        fn_constructor_kwargs=actor_kwargs,
    )
    records = (
        row
        for table in dataset.iter_batches(batch_format="pyarrow")
        for row in table.to_pylist()
    )
    result = write_embedding_shards(records, Path(emb_dir), resume=resume)
    elapsed = time.perf_counter() - started
    return {
        "stage": "stage3a_embed_ray",
        "input_dir": str(stage1_dir),
        "output_dir": str(emb_dir),
        "shards_written": result.shards_written,
        "shards_skipped": len(result.skipped),
        "rows_encoded": result.rows_written,
        "elapsed_sec": round(elapsed, 3),
        "docs_per_sec": round(result.rows_written / elapsed, 2) if elapsed > 0 else None,
        "peak_rss_mb": peak_rss_mb(),
        "ray_stats": dataset.stats(),
    }


# --------------------------------------------------------------------------- #
# 6. 质量特征工程（Stage 3B）
# --------------------------------------------------------------------------- #
#: 从 `ast_metrics_json` 取出的数值特征。**不重新解析 tree-sitter**：Stage 1 已经
#: 解析过一次并落盘（规范 §3.3 R4），这里重解析等于让 273 万条再付一遍解析开销。
AST_FEATURE_KEYS: tuple[str, ...] = (
    "n_functions",
    "n_classes",
    "n_imports",
    "n_branches",
    "n_identifiers",
    "n_unique_identifiers",
    "n_strings",
    "max_function_lines",
    "mean_function_lines",
    "n_lines",
    "n_bytes",
    "comment_ratio",
    "depth",
    "error_node_ratio",
    "error_byte_ratio",
)

#: 计数型特征取 log1p：函数数从 0 到几百、行长从 1 到几千，原始值会让树模型只会在
#: 极端分片上切分；log 后排序不变但梯度更均匀。
_LOG_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "n_functions",
        "n_classes",
        "n_imports",
        "n_branches",
        "n_identifiers",
        "n_unique_identifiers",
        "n_strings",
        "max_function_lines",
        "n_lines",
        "n_bytes",
    }
)

_DERIVED_FEATURES: tuple[str, ...] = (
    "functions_per_100_lines",
    "identifier_diversity",
    "bytes_per_line",
    "parse_error",
)


def quality_feature_names(dim: int = EMBEDDING_DIM) -> list[str]:
    """Return the full feature name list, in the order :func:`build_quality_features` emits."""
    names = [f"emb_{index:03d}" for index in range(dim)]
    names.extend(AST_FEATURE_KEYS)
    names.extend(_DERIVED_FEATURES)
    names.extend(f"lang_{lang}" for lang in ALLOWED_LANGUAGES)
    return names


def _as_metrics(ast_metrics: Any) -> dict[str, Any]:
    """Accept the stored JSON string, an already-parsed dict, or nothing."""
    if ast_metrics is None or ast_metrics == "":
        return {}
    if isinstance(ast_metrics, str):
        try:
            parsed = json.loads(ast_metrics)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    if isinstance(ast_metrics, dict):
        return ast_metrics
    raise TypeError(f"ast_metrics must be str/dict/None, got {type(ast_metrics).__name__}")


def _number(value: Any) -> float:
    """Coerce a possibly-missing metric to a finite float (0.0 when unusable)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def build_quality_features(
    embedding: Sequence[float] | np.ndarray,
    ast_metrics: Any,
    lang: str,
    *,
    dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Concatenate 384-d embedding + static AST features + language one-hot.

    Missing metrics (``"{}"``, an old schema, a parse error) become zeros rather than
    NaN: the tree model would otherwise route every unparsed document down a single
    branch and call it a feature.
    """
    vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if vector.size != dim:
        raise ValueError(f"embedding has {vector.size} dims, expected {dim}")
    metrics = _as_metrics(ast_metrics)
    static = np.empty(len(AST_FEATURE_KEYS) + len(_DERIVED_FEATURES), dtype=np.float32)
    raw: dict[str, float] = {}
    for position, key in enumerate(AST_FEATURE_KEYS):
        value = _number(metrics.get(key, 0.0))
        raw[key] = value
        static[position] = math.log1p(max(value, 0.0)) if key in _LOG_FEATURE_KEYS else value

    lines = max(raw["n_lines"], 1.0)
    derived_offset = len(AST_FEATURE_KEYS)
    static[derived_offset + 0] = raw["n_functions"] * 100.0 / lines
    static[derived_offset + 1] = (
        raw["n_unique_identifiers"] / raw["n_identifiers"]
        if raw["n_identifiers"] > 0
        else 0.0
    )
    static[derived_offset + 2] = raw["n_bytes"] / lines
    static[derived_offset + 3] = 1.0 if metrics.get("parse_error") else 0.0

    onehot = np.zeros(len(ALLOWED_LANGUAGES), dtype=np.float32)
    if lang in ALLOWED_LANGUAGES:
        onehot[ALLOWED_LANGUAGES.index(lang)] = 1.0
    return np.concatenate([vector, static, onehot])


def build_feature_matrix(
    embeddings: np.ndarray,
    ast_metrics: Sequence[Any],
    langs: Sequence[str],
    *,
    dim: int = EMBEDDING_DIM,
) -> np.ndarray:
    """Row-wise :func:`build_quality_features` over aligned arrays."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != dim:
        raise ValueError(f"embeddings must be (n, {dim}), got {matrix.shape}")
    if not (len(matrix) == len(ast_metrics) == len(langs)):
        raise ValueError(
            f"length mismatch: {len(matrix)} embeddings, "
            f"{len(ast_metrics)} metric rows, {len(langs)} languages"
        )
    rows = [
        build_quality_features(matrix[index], ast_metrics[index], langs[index], dim=dim)
        for index in range(len(matrix))
    ]
    return (
        np.vstack(rows) if rows else np.zeros((0, len(quality_feature_names(dim))), dtype=np.float32)
    )


# --------------------------------------------------------------------------- #
# 7. OOF 蒸馏（Stage 3B）
# --------------------------------------------------------------------------- #
@dataclass
class QualityModel:
    """LightGBM + Ridge ensemble over :func:`quality_feature_names` features."""

    lgbm: Any
    ridge: Any
    feature_names: tuple[str, ...] = ()
    low: float = 0.0
    high: float = 5.0

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict 0–5 quality, clipped to the rubric range."""
        matrix = np.asarray(features, dtype=np.float32)
        blended = 0.5 * (self.lgbm.predict(matrix) + self.ridge.predict(matrix))
        return np.clip(blended, self.low, self.high)


@dataclass
class OofReport:
    """Out-of-fold predictions plus the metrics that go into report 03."""

    predictions: np.ndarray
    folds: int
    per_fold: list[dict[str, float]] = field(default_factory=list)
    per_lang: dict[str, dict[str, float]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary."""
        return {
            "folds": self.folds,
            "per_fold": self.per_fold,
            "per_lang": self.per_lang,
            "prediction_stats": {
                "n": int(self.predictions.size),
                "mean": round(float(np.mean(self.predictions)), 4)
                if self.predictions.size
                else None,
            },
        }


def _new_lgbm(seed: int, n_estimators: int = 300) -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.9,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        verbosity=-1,
    )


def _new_ridge() -> Any:
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Ridge 对量纲敏感（embedding 已归一化，但 log 特征的尺度是 0~10），必须标准化。
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def _splitter(folds: int, groups: np.ndarray | None, seed: int) -> Any:
    from sklearn.model_selection import GroupKFold, KFold

    if groups is None:
        return KFold(n_splits=folds, shuffle=True, random_state=seed)
    unique = np.unique(groups)
    if unique.size < 2:
        raise ValueError(
            f"GroupKFold 需要至少 2 个不同分组，实际只有 {unique.size} 个"
        )
    return GroupKFold(n_splits=min(folds, unique.size))


def make_oof_predictions(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    langs: Sequence[str] | None = None,
    groups: Sequence[str] | None = None,
    folds: int = 5,
    seed: int = 42,
    n_estimators: int = 300,
    high_score: float = 4.0,
) -> OofReport:
    """5-fold out-of-fold predictions, **grouped by repo when ``groups`` is given**.

    同仓库的文件是近重复的：随机 KFold 会让同仓库样本同时出现在训练折和验证折，
    指标虚高（这是 V1 报告里「OOF 无泄漏」那条承诺在多语言语料上的等价物）。
    传入 ``groups=repo_name`` 即按仓库分组切折；仓库缺失时退化为随机 KFold。
    """
    matrix = np.asarray(features, dtype=np.float32)
    target = np.asarray(labels, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(target):
        raise ValueError(
            f"features {matrix.shape} and labels {target.shape} are not aligned"
        )
    if len(matrix) < folds:
        raise ValueError(f"need at least {folds} labelled rows, got {len(matrix)}")
    if not np.all(np.isfinite(target)):
        raise ValueError("labels contain non-finite values")

    group_array: np.ndarray | None = None
    if groups is not None:
        if len(groups) != len(matrix):
            raise ValueError("groups must align with features")
        group_array = np.asarray([str(value) for value in groups])
    splitter = _splitter(folds, group_array, seed)
    fold_count = splitter.get_n_splits(matrix, target, group_array)
    predictions = np.full(len(target), np.nan, dtype=np.float64)
    per_fold: list[dict[str, float]] = []
    for fold, (train_index, test_index) in enumerate(
        splitter.split(matrix, target, group_array)
    ):
        model = _new_lgbm(seed + fold, n_estimators=n_estimators)
        model.fit(matrix[train_index], target[train_index])
        ridge = _new_ridge()
        ridge.fit(matrix[train_index], target[train_index])
        fold_pred = np.clip(
            0.5 * (model.predict(matrix[test_index]) + ridge.predict(matrix[test_index])),
            0.0,
            5.0,
        )
        predictions[test_index] = fold_pred
        metrics = quality_metrics(target[test_index], fold_pred, high_score=high_score)
        metrics["fold"] = float(fold)
        per_fold.append(metrics)

    if np.isnan(predictions).any():  # pragma: no cover - splitter 的契约保证覆盖
        raise RuntimeError("OOF predictions do not cover every row")
    per_lang: dict[str, dict[str, float]] = {}
    if langs is not None:
        per_lang = evaluate_quality_by_lang(
            target, predictions, langs, high_score=high_score
        )
    return OofReport(
        predictions=predictions,
        folds=fold_count,
        per_fold=per_fold,
        per_lang=per_lang,
    )


def train_quality_model(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int = 42,
    n_estimators: int = 300,
    dim: int = EMBEDDING_DIM,
) -> QualityModel:
    """Fit the final ensemble on every labelled row (used for the full-pool scoring)."""
    matrix = np.asarray(features, dtype=np.float32)
    target = np.asarray(labels, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != len(target):
        raise ValueError("features and labels are not aligned")
    if np.isnan(target).any():
        raise ValueError("labels contain NaN")
    return QualityModel(
        lgbm=_new_lgbm(seed, n_estimators=n_estimators).fit(matrix, target),
        ridge=_new_ridge().fit(matrix, target),
        feature_names=tuple(quality_feature_names(dim)),
    )


def quality_metrics(
    labels: Sequence[float],
    predictions: Sequence[float],
    *,
    high_score: float = 4.0,
) -> dict[str, float]:
    """Spearman / MAE / F1 for one slice.

    F1 的「正类」固定为 ``label >= high_score``（默认 4，即「良好以上」），不按分位数
    自适应 —— 自适应阈值会让 F1 看起来更漂亮，却让不同语言、不同批次之间不可比。
    """
    from scipy.stats import spearmanr
    from sklearn.metrics import f1_score

    truth = np.asarray(labels, dtype=np.float32)
    predicted = np.asarray(predictions, dtype=np.float32)
    if truth.size == 0:
        return {"n": 0.0, "spearman": float("nan"), "mae": float("nan"), "f1": float("nan")}
    if truth.size < 2 or np.ptp(truth) == 0 or np.ptp(predicted) == 0:
        spearman = float("nan")
    else:
        spearman = float(spearmanr(truth, predicted).statistic)
    return {
        "n": float(truth.size),
        "spearman": spearman,
        "mae": float(np.mean(np.abs(truth - predicted))),
        "f1": float(
            f1_score(
                truth >= high_score,
                predicted >= high_score,
                zero_division=0,
            )
        ),
    }


def evaluate_quality_by_lang(
    labels: Sequence[float],
    predictions: Sequence[float],
    langs: Sequence[str],
    *,
    high_score: float = 4.0,
) -> dict[str, dict[str, float]]:
    """Group :func:`quality_metrics` by language (spec §1.2 验收 4 要求分语言汇报)."""
    truth = np.asarray(labels, dtype=np.float32)
    predicted = np.asarray(predictions, dtype=np.float32)
    language_array = np.asarray([str(value) for value in langs])
    if not (len(truth) == len(predicted) == len(language_array)):
        raise ValueError("labels, predictions and langs must align")
    report: dict[str, dict[str, float]] = {}
    for lang in ALLOWED_LANGUAGES:
        mask = language_array == lang
        if not mask.any():
            continue
        report[lang] = quality_metrics(truth[mask], predicted[mask], high_score=high_score)
    return report


# --------------------------------------------------------------------------- #
# 8. 教师打分（Stage 3B：2,400 条 + 100 条双打分，D5）
# --------------------------------------------------------------------------- #
TEACHER_SYSTEM_PROMPT = (
    "你是一位资深代码数据工程师，负责为代码预训练语料筛选「有教育价值的代码」。\n"
    "按 0–5 打分：0 无信息（空壳/自动生成/纯配置/损坏）；1 极低（重复模板、日志堆砌）；"
    "2 偏低（简单脚本、缺少上下文）；3 中等（可读实现、含一定逻辑）；"
    "4 良好（结构清晰、有注释、含算法或设计意图）；5 优秀（教科书级实现或完整模块）。\n"
    '只输出 JSON：{"score": <0-5 整数>, "reason": "<一句话>"}'
)

_SCORE_RE = re.compile(
    r'(?:"?score"?|评分|分数)\s*[:：]\s*([0-5])', re.IGNORECASE
)
_BARE_SCORE_RE = re.compile(r"^\s*([0-5])\s*$")


def build_teacher_prompt(
    row: dict[str, Any], *, max_chars: int = 4000
) -> str:
    """Render one document into the teacher prompt (fenced, with repo context)."""
    lang = str(row.get("lang") or "unknown")
    repo = str(row.get("repo_name") or "")
    path = str(row.get("repo_path") or "")
    header = f"语言：{lang}\n仓库：{repo or '未知'}\n路径：{path or '未知'}\n\n"
    body = truncate_for_embedding(str(row.get("content") or ""), max_chars=max_chars)
    return f"{header}```{lang}\n{body}\n```"


def parse_teacher_score(text: str | None) -> int | None:
    """Extract the 0–5 score from a teacher reply (JSON first, then a bare digit)."""
    if not text:
        return None
    match = _SCORE_RE.search(text)
    if match:
        return int(match.group(1))
    match = _BARE_SCORE_RE.match(text)
    if match:
        return int(match.group(1))
    return None


def stratified_teacher_sample(
    rows: Iterable[dict[str, Any]],
    *,
    per_lang: dict[str, int],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Systematic sample over each language pool **sorted by size**.

    Sorting by ``size_bytes`` then taking every ``len/quota``-th row is the cheap
    equivalent of stratifying by size bucket: every size quantile is represented in
    proportion, without having to define bucket edges that the report would then owe
    an explanation for.
    """
    import random

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row.get("lang") or ""), []).append(row)
    picked: list[dict[str, Any]] = []
    for lang, quota in per_lang.items():
        if quota <= 0:
            continue
        pool = sorted(
            grouped.get(lang, []),
            key=lambda row: (int(row.get("size_bytes") or 0), str(row.get("doc_id"))),
        )
        if len(pool) <= quota:
            picked.extend(pool)
            continue
        step = len(pool) / quota
        for index in range(quota):
            picked.append(pool[min(int((index + 0.5) * step), len(pool) - 1)])
    random.Random(seed).shuffle(picked)
    return picked


def load_teacher_scores(path: Path) -> dict[str, int]:
    """Read a teacher-scoring JSONL (``id`` + ``raw_output``) into ``{doc_id: score}``."""
    scores: dict[str, int] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        score = parse_teacher_score(payload.get("raw_output"))
        if score is not None:
            scores[str(payload.get("id"))] = score
    return scores


def score_teacher_pool(
    rows: Sequence[dict[str, Any]],
    *,
    backend: Any,
    output_path: Path,
    concurrency: int = 8,
    max_budget_rmb: float = 25.0,
    prompt_max_chars: int = 4000,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Score ``rows`` with the teacher LLM, resuming from ``output_path``.

    复用 `src/common/async_llm.py` 的 ``AsyncBatchLLMRunner``：断点续传按 ``doc_id``
    去重，预算上限按累计 token 估算（默认 ¥25，规范 §3.5 Stage 3B）。
    """
    from src.common.async_llm import AsyncBatchLLMRunner

    items = [
        {
            "id": str(row["doc_id"]),
            "user_prompt": build_teacher_prompt(row, max_chars=prompt_max_chars),
        }
        for row in rows
    ]
    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=concurrency,
        max_budget_rmb=max_budget_rmb,
    )
    stats = asyncio.run(
        runner.run_batch(
            items,
            Path(output_path),
            TEACHER_SYSTEM_PROMPT,
            id_key="id",
            prompt_key="user_prompt",
            show_progress=show_progress,
        )
    )
    scores = load_teacher_scores(output_path)
    stats["scored"] = len(scores)
    return stats


def cohens_kappa(
    first: Sequence[int], second: Sequence[int], *, weights: str = "quadratic"
) -> float:
    """Cohen's κ between two raters over the 0–5 rubric.

    ``weights="quadratic"``（默认）：0 与 1 的分歧远小于 0 与 5，等权 κ 会把
    「系统性偏移」和「噪声」混为一谈。
    """
    from sklearn.metrics import cohen_kappa_score

    left = np.asarray(first, dtype=int)
    right = np.asarray(second, dtype=int)
    if left.size != right.size:
        raise ValueError("raters must score the same items")
    if left.size == 0:
        return float("nan")
    if np.unique(np.concatenate([left, right])).size < 2:
        return float("nan")
    return float(cohen_kappa_score(left, right, weights=weights))


def double_score_agreement(
    first: dict[str, int], second: dict[str, int]
) -> dict[str, float]:
    """D5：对 100 条双打分算 Cohen's κ / Spearman / 完全一致率。"""
    from scipy.stats import spearmanr

    shared = sorted(set(first) & set(second))
    if not shared:
        raise ValueError("two raters share no doc_id; refusing to report a vacuous kappa")
    left = [first[doc_id] for doc_id in shared]
    right = [second[doc_id] for doc_id in shared]
    return {
        "n": float(len(shared)),
        "cohens_kappa_quadratic": cohens_kappa(left, right),
        "spearman": float(spearmanr(left, right).statistic)
        if len(shared) >= 2
        else float("nan"),
        "exact_agreement": float(np.mean(np.asarray(left) == np.asarray(right))),
    }


# --------------------------------------------------------------------------- #
# 9. 全量打分、阈值校准与回写
# --------------------------------------------------------------------------- #
@dataclass
class QualityScores:
    """Full-pool scores, keyed by ``doc_id`` (2.7 M floats ≈ 22 MB)."""

    scores: dict[str, float] = field(default_factory=dict)
    by_lang: dict[str, list[float]] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return per-language count/quantile stats for report 03."""
        return {"n": len(self.scores), "by_lang": summarise_scores(self.by_lang)}


def table_to_vectors(
    table: pa.Table, *, dim: int = EMBEDDING_DIM
) -> tuple[list[str], list[str], np.ndarray]:
    """Return ``(doc_ids, langs, matrix)`` from one embedding shard.

    ``flatten().to_numpy()`` 直接走 Arrow 的连续缓冲区，比 ``to_pylist()``（把每个
    384 维向量展开成 Python float，≈9 KB/行）快一个数量级、也省一个数量级的内存。
    """
    doc_ids = [str(value) for value in table.column("doc_id").to_pylist()]
    langs = [str(value) for value in table.column("lang").to_pylist()]
    if not doc_ids:
        return doc_ids, langs, np.zeros((0, dim), dtype=np.float32)
    flat = (
        table.column("embedding")
        .combine_chunks()
        .flatten()
        .to_numpy(zero_copy_only=False)
        .astype(np.float32, copy=False)
    )
    if flat.size != len(doc_ids) * dim:
        raise ValueError(
            f"embedding dim mismatch: {flat.size} values for {len(doc_ids)} rows, "
            f"expected {len(doc_ids) * dim}"
        )
    return doc_ids, langs, flat.reshape(len(doc_ids), dim)


def load_vectors(
    emb_dir: Path,
) -> tuple[list[str], list[str], np.ndarray]:
    """Load every embedding shard in ``emb_dir`` into one matrix (test/small-pool use)."""
    doc_ids: list[str] = []
    langs: list[str] = []
    matrices: list[np.ndarray] = []
    for path in sorted(Path(emb_dir).glob("*.parquet")):
        table = pq.read_table(path)
        shard_ids, shard_langs, matrix = table_to_vectors(table)
        doc_ids.extend(shard_ids)
        langs.extend(shard_langs)
        matrices.append(matrix)
    if not matrices:
        raise FileNotFoundError(f"{emb_dir} 下没有 *.parquet")
    return doc_ids, langs, np.vstack(matrices)


def _ast_metrics_for_shard(
    stage1_dir: Path, index: int, wanted: set[str]
) -> dict[str, Any]:
    """Read one Stage 1 shard and return ``{doc_id: ast_metrics_json}`` for ``wanted``."""
    parquet_path, _, _ = shard_paths(stage1_dir, index)
    found: dict[str, Any] = {}
    for batch in iter_parquet_batches(parquet_path, batch_size=4096):
        for row in batch:
            doc_id = str(row.get("doc_id"))
            if doc_id in wanted:
                found[doc_id] = row.get("ast_metrics_json")
    return found


def score_shards(
    stage1_dir: Path,
    emb_dir: Path,
    model: QualityModel,
    *,
    dim: int = EMBEDDING_DIM,
    show_progress: bool = True,
) -> QualityScores:
    """Score the whole pool shard by shard, **requiring 1:1 shard alignment**.

    1:1 is the invariant :func:`run_local_embed` establishes: the embedding shard and
    the Stage 1 shard share an index, so ``ast_metrics_json`` can be joined per shard
    without building a 2.7 M-entry index in memory. Ray-embedded pools break it, so
    this raises instead of silently mis-joining.
    """
    stage1_dir = Path(stage1_dir)
    emb_dir = Path(emb_dir)
    stage_indexes = set(load_done_records(stage1_dir, verify=False))
    emb_indexes = set(load_done_records(emb_dir, verify=False))
    missing = stage_indexes - emb_indexes
    if missing:
        raise ValueError(
            f"embedding 分片缺 {len(missing)} 个（stage1 有 {sorted(stage_indexes)[:3]}…）："
            "Ray 路径不保证 1:1，不能直接做逐分片打分；请用 run_local_embed 重跑"
        )
    scores = QualityScores()
    progress = _progress_bar(show_progress, total=len(stage_indexes), desc="score")
    try:
        for index in sorted(stage_indexes):
            table = pq.read_table(emb_dir / f"shard_{index:05d}.parquet")
            doc_ids, langs, matrix = table_to_vectors(table, dim=dim)
            if not doc_ids:
                continue
            metrics = _ast_metrics_for_shard(stage1_dir, index, set(doc_ids))
            features = build_feature_matrix(
                matrix,
                [metrics.get(doc_id) for doc_id in doc_ids],
                langs,
                dim=dim,
            )
            predictions = model.predict(features)
            for doc_id, lang, score in zip(doc_ids, langs, predictions, strict=True):
                scores.scores[doc_id] = float(score)
                scores.by_lang.setdefault(lang, []).append(float(score))
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()
    return scores


def summarise_scores(by_lang: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    """Per-language count and quantiles (before/after comparison goes in report 03)."""
    report: dict[str, dict[str, float]] = {}
    for lang, values in sorted(by_lang.items()):
        if not values:
            continue
        array = np.asarray(values, dtype=np.float32)
        report[lang] = {
            "n": float(array.size),
            "mean": round(float(array.mean()), 4),
            "p10": round(float(np.quantile(array, 0.10)), 4),
            "p25": round(float(np.quantile(array, 0.25)), 4),
            "p50": round(float(np.quantile(array, 0.50)), 4),
            "p75": round(float(np.quantile(array, 0.75)), 4),
            "p90": round(float(np.quantile(array, 0.90)), 4),
        }
    return report


def calibrate_language_thresholds(
    by_lang: dict[str, list[float]],
    *,
    bottom_quantile: float = 0.25,
    floor: float = 2.2,
) -> dict[str, float]:
    """Per-language absolute threshold from a bottom-quantile rule.

    规范 §3.5 Stage 3B 要「淘汰底部低分分位（如底部 25%），**按语言校准**防单语种过度
    淘汰」。用分位数定阈值而不是一个全局绝对分：三种语言的质量分分布本来就不同（C++
    模板代码天然低分），全局阈值会把整种语言清空。``floor`` 是硬底线，防止某个语言的
    分位阈值低到「什么都能过」。
    """
    if not 0.0 < bottom_quantile < 1.0:
        raise ValueError(f"bottom_quantile must be in (0, 1), got {bottom_quantile}")
    thresholds: dict[str, float] = {}
    for lang, values in by_lang.items():
        if not values:
            continue
        thresholds[lang] = max(floor, float(np.quantile(np.asarray(values), bottom_quantile)))
    return thresholds


def apply_quality_scores(
    stage1_dir: Path,
    out_dir: Path,
    *,
    scores: dict[str, float],
    thresholds: dict[str, float] | None = None,
    resume: bool = True,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Rewrite Stage 1 shards with ``quality_score`` filled and low-score rows dropped.

    Rows the model never saw keep ``NaN`` and are **kept**: an unscored row must not be
    silently deleted because ``NaN < threshold`` happens to be False in numpy but the
    intent is "unknown", not "bad".
    """
    stage1_dir = Path(stage1_dir)
    out_dir = Path(out_dir)
    thresholds = thresholds or {}
    stage_indexes = sorted(load_done_records(stage1_dir, verify=False))
    if not stage_indexes:
        raise FileNotFoundError(f"{stage1_dir} 下没有已提交分片")
    already = load_done_records(out_dir, verify=False) if resume else {}

    started = time.perf_counter()
    rows_in = 0
    rows_out = 0
    dropped: dict[str, int] = {}
    written: list[ShardRecord] = []
    skipped: list[int] = []
    progress = _progress_bar(show_progress, total=len(stage_indexes), desc="apply")
    try:
        for index in stage_indexes:
            if index in already:
                skipped.append(index)
                continue
            parquet_path, _, _ = shard_paths(stage1_dir, index)
            counter = {"in": 0}

            def scored_rows(
                path: Path = parquet_path, bucket: dict[str, int] = counter
            ) -> Iterator[dict[str, Any]]:
                for batch in iter_parquet_batches(path, batch_size=4096):
                    for row in batch:
                        bucket["in"] += 1
                        resolved = _scored_row(row, scores, thresholds)
                        if resolved is None:
                            dropped[str(row.get("lang"))] = (
                                dropped.get(str(row.get("lang")), 0) + 1
                            )
                            continue
                        yield resolved

            record = commit_shard(
                out_dir,
                index,
                scored_rows(),
                schema=CODE_FILE_RECORD_ARROW_SCHEMA,
                chunk_rows=2000,
            )
            written.append(record)
            rows_in += counter["in"]
            rows_out += record.rows
            if progress is not None:
                progress.update(1)
    finally:
        if progress is not None:
            progress.close()

    elapsed = time.perf_counter() - started
    return {
        "stage": "stage3b_apply_scores",
        "input_dir": str(stage1_dir),
        "output_dir": str(out_dir),
        "shards_written": len(written),
        "shards_skipped": len(skipped),
        "rows_in": rows_in,
        "rows_out": rows_out,
        "rows_dropped": rows_in - rows_out,
        "retention": round(rows_out / rows_in, 6) if rows_in else None,
        "dropped_by_lang": dropped,
        "thresholds": dict(sorted(thresholds.items())),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": peak_rss_mb(),
    }


def _scored_row(
    row: dict[str, Any],
    scores: dict[str, float],
    thresholds: dict[str, float],
) -> dict[str, Any] | None:
    """Return the row with its score attached, or None when it falls below the cut."""
    doc_id = str(row.get("doc_id"))
    score = scores.get(doc_id, UNSCORED)
    lang = str(row.get("lang"))
    threshold = thresholds.get(lang)
    if threshold is not None and math.isfinite(score) and score < threshold:
        return None
    updated = dict(row)
    updated["quality_score"] = float(score)
    return updated
