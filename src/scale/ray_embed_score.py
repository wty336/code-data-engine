"""Stage 3A/3B：异构流式 BGE 向量抽取 + 多语言 OOF 质量分类器蒸馏（规范 §3.5）。

为什么这个模块可以先于 M2 结果落地
-----------------------------------
`semdedup_faiss.load_embeddings` 的输入就是本模块产出的向量分片；M2 的 L3 排在其
最后一步，**它本来就在等 3A**。所以 M3A 不是「抢跑」，而是把 M2 的最后一环补上：
服务器上 L2 跑完后，可以直接用 :func:`run_local_embed` 出向量，再进 ``--only l3``。
全量的 Ray + GPU 路径等 4090 空闲再换。

M2 收口后的真实输入（2026-12-03 实测）
--------------------------------------
L1 输出 2,532,038 条 → **L2 幸存池 2,243,656 条**（Py 923,588 / JS 742,939 /
C++ 577,129），落地在 ``data/scale/dedup/l2/<lang>/part-XXXXX/shard_XXXXX.parquet``。
所以 3A 的输入是 **L2 而不是 Stage 1**（对 2.73 M 的池子编码是在为已被删掉的 49 万条
白付算力），而且必须能读 datatrove 的 **part 目录 + 语言目录** 两层嵌套 —— 见下文。

依赖分层（沿用 M1/M2 的写法，保证 CI 只装 ``.[dev]`` 也是绿的）
--------------------------------------------------------------
* 文本准备、记录构造、质量特征、OOF 蒸馏都是**纯 numpy / sklearn**，本地可跑；
* :class:`SentenceTransformerEncoder` 与 :class:`EmbedActor` 懒加载
  ``sentence_transformers`` / ``torch``；
* :func:`run_ray_embed` 懒加载 ``ray``，本地测试用 ``pytest.importorskip("ray")``。

五个已固化的口径（不要在下游悄悄改）
------------------------------------
1. **输入文本是 ``content`` 的头部，不是 V1 的 ``instruction``**。V1 的 instruction 是
   后训练的问题描述，V2 预训练语料里没有这一列。V1 vs V2 的 L3 回归对比在
   ``benchmark_v1_vs_v2`` 里做（那边才按 instruction 编码），这里不要混。
2. **截断按字符预算**（默认 2,048 字符，约 512 token 的安全上界）。224 万条逐条
   tokenizer 编码是额外的 CPU 阶段，还会与 GPU 抢资源；bge 的 ``max_seq_length``
   本来就会再截一次。需要精确口径时给 :func:`truncate_for_embedding` 传 ``tokenizer``。
3. **向量以 float16 list 落盘**：2.24 M × 384 × 2 B ≈ 1.7 GB（M2 记录 §5.3 的幸存池）；
   :func:`load_vectors` 读回时再升 float32。
4. **向量必须是有限值**。NaN 会让 ``cosine >= threshold`` 恒为 False，去重静默失效
   且不报错 —— 所以在写盘前就抛 :class:`ValueError`，宁可在边界炸掉。
5. **输入指纹必须写进 emb 目录并在续跑时校验**。M2 在 steps.py 里踩过一次：输入变了
   却沿用旧的 `.done`，新输入中本该落进该索引的文档被静默丢弃（2026-12-03 云端实测）。
   3A 用 ``embed_manifest.json`` 记录 `(group, input_index, rows, input_sha256)` 的
   全量映射与配置；指纹对不上就报错，绝不"接着跑"。

关于分片布局（M2 收口后修正）
------------------------------
输入可以是三种形态，:func:`discover_shard_groups` 统一处理：

* **扁平**：``dir/shard_XXXXX.parquet``（L1 输出、V1 仓位、测试夹具）；
* **datatrove part 目录**：``l2/python/part-00000/shard_XXXXX.parquet``（M2 的真实产物）；
* **语言目录**：``l2/``（其下每种语言再套 part 目录）。

输出始终是**扁平 + 全局连续索引**（``emb_dir/shard_XXXXX.parquet``），全局索引按
「相对路径字典序 × 组内分片索引」展开，所以对同一份输入、同一配置，索引永远是同一个。
代价：一旦输入分片集变化，旧索引就会指向别的文档 —— 由 manifest 指纹拦住。

**按语言建 emb 目录**（``emb/python``、``emb/javascript``、``emb/cpp``）是推荐用法：
L3 本来就该按语言聚类（规范 §3.5 3C），混在一起会让跨语言模板互撞、也会让
``semdedup`` 的 K 均分到三种分布上。质量分类器则三次打分后合并即可（特征里带语言 one-hot）。

Ray 路径无法保证与输入分片对齐（它会重分区），所以走 :func:`write_embedding_shards`
的通用切分（默认 2,000 行/片），也**不写** 1:1 manifest；因此 3B 的逐分片 join 会
显式拒绝它。两条路径产出的文件都被 ``load_embeddings`` 按 ``*.parquet`` 读取，下游无差异；
文件名沿用 ``sharded_io`` 的 ``shard_XXXXX.parquet``，而不是规范示意性的
``emb_shard_XXXXX.parquet`` —— 只为不重写一套原子提交逻辑。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.scale.schemas import (
    ALLOWED_LANGUAGES,
    CODE_FILE_RECORD_ARROW_SCHEMA,
    UNSCORED,
)
from src.scale.sharded_io import (
    ShardRecord,
    atomic_write_text,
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
    "EMBED_MANIFEST_NAME",
    "QUALITY_MANIFEST_NAME",
    "TEACHER_SYSTEM_PROMPT",
    "EmbedActor",
    "OofReport",
    "QualityModel",
    "QualityScores",
    "QualityTrainingResult",
    "SentenceTransformerEncoder",
    "ShardGroup",
    "ShardUnit",
    "apply_quality_scores",
    "build_feature_matrix",
    "build_quality_features",
    "build_teacher_prompt",
    "calibrate_language_thresholds",
    "cohens_kappa",
    "collect_labelled_features",
    "discover_shard_groups",
    "double_score_agreement",
    "encode_rows",
    "evaluate_quality_by_lang",
    "group_keys",
    "load_quality_scores",
    "load_scored_quality",
    "load_teacher_scores",
    "make_oof_predictions",
    "parse_teacher_score",
    "plan_shard_units",
    "quality_feature_names",
    "quality_metrics",
    "run_local_embed",
    "run_ray_embed",
    "save_quality_scores",
    "score_pool",
    "score_shards",
    "score_teacher_pool",
    "scores_digest",
    "shard_plan_digest",
    "stratified_teacher_sample",
    "stream_teacher_sample",
    "summarise_scores",
    "table_to_vectors",
    "train_quality_model",
    "train_quality_model_from_pool",
    "truncate_for_embedding",
    "write_embed_manifest",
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

#: 1:1 映射清单。与 `sharded_io` 的 `.done` 分工：`.done` 说「这个分片写完了」，
#: manifest 说「这个全局索引对应哪一份输入」。缺了后者，输入一变就会静默错配。
EMBED_MANIFEST_NAME = "embed_manifest.json"
EMBED_MANIFEST_SCHEMA = "stage3a-embed/1"

#: 3B 回写清单：记录输入指纹、阈值与**分数指纹**。只续跑分片而不校验分数，会让
#: 「换了模型重打分、但输出目录没换」变成一半新分一半旧分。
QUALITY_MANIFEST_NAME = "quality_manifest.json"
QUALITY_MANIFEST_SCHEMA = "stage3b-quality/1"

#: datatrove 风格的分片目录前缀（与 `steps.part_dirs` 的 ``part-XXXXX`` 对齐）。
#: 这里只复制字面量而不 import `steps`：3A 不该把清洗模块的整条依赖链拖进来。
PART_DIR_PREFIX = "part-"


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

        self.model_name = model_name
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
    """Stream one input shard, optionally filtered to ``languages``."""
    for batch in iter_parquet_batches(parquet_path, batch_size=read_batch_size):
        for row in batch:
            if languages is not None and str(row.get("lang")) not in languages:
                continue
            yield row


# --------------------------------------------------------------------------- #
# 4b. 输入分片计划与 1:1 映射清单
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShardGroup:
    """One directory that directly holds committed shards.

    ``name`` is the path relative to the root (``""`` for a flat directory,
    ``"python/part-00000"`` for M2's real layout).
    """

    name: str
    directory: Path


@dataclass(frozen=True)
class ShardUnit:
    """One input shard, numbered by its position in the deterministic plan."""

    output_index: int
    group: str
    input_index: int
    path: Path
    rows: int
    sha256: str


def discover_shard_groups(root: Path) -> list[ShardGroup]:
    """Return every directory under ``root`` that holds committed shards.

    Handles the three shapes the pipeline actually produces (flat, datatrove
    ``part-XXXXX``, and language directories above those) without asking the caller
    to remember which one it has. Deterministic order matters: it defines the global
    output indexes, and therefore what "resume from index N" means.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    # 根本身有分片 ⇒ 扁平布局。此时子目录里的分片必然属于另一次运行，不能混进同一个计划。
    if load_done_records(root, verify=False):
        return [ShardGroup(name="", directory=root)]
    groups: list[ShardGroup] = []
    # 排序键必须是 POSIX 相对路径：分组名会进 `input_digest`，而 `str(path)` 在 Windows
    # 用 `\\`(92)、Linux 用 `/`(47) —— 只要布局里出现 `a/b` 与 `a-c` 这类名字，
    # 两台机器就会给出不同的 output_index（实测踩到的同一类跨机指纹问题）。
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: path.relative_to(root).as_posix(),
    ):
        if load_done_records(directory, verify=False):
            # POSIX 风格相对路径：manifest 可能在 Linux 云端写、Windows 本地读，
            # 用 os.sep 会让同一份输入在两台机器上算出不同的分组名与指纹。
            groups.append(
                ShardGroup(
                    name=directory.relative_to(root).as_posix(),
                    directory=directory,
                )
            )
    return groups


def plan_shard_units(root: Path) -> list[ShardUnit]:
    """Flatten ``root``'s shards into a deterministic ``(global index → shard)`` plan."""
    units: list[ShardUnit] = []
    for group in discover_shard_groups(root):
        records = load_done_records(group.directory, verify=False)
        for input_index in sorted(records):
            record = records[input_index]
            parquet_path, _, _ = shard_paths(group.directory, input_index)
            units.append(
                ShardUnit(
                    output_index=len(units),
                    group=group.name,
                    input_index=input_index,
                    path=parquet_path,
                    rows=record.rows,
                    sha256=record.sha256,
                )
            )
    return units


def shard_plan_digest(units: Sequence[ShardUnit]) -> str:
    """Digest over ``(group, index, rows, sha256)`` for every planned shard.

    ``sha256`` comes from each `.done`, which was computed when the shard was
    committed -- so the digest costs no extra IO.
    """
    payload = [
        [unit.group, unit.input_index, unit.rows, unit.sha256] for unit in units
    ]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_embed_manifest(
    emb_dir: Path,
    *,
    units: Sequence[ShardUnit],
    config: dict[str, Any],
) -> Path:
    """Persist the 1:1 mapping **before** writing shards, so a crash cannot orphan them.

    If the manifest were written last, a `kill -9` between the first shard and the
    manifest would leave shards whose indexes nobody can vouch for -- the next resume
    would have to guess.
    """
    emb_dir = Path(emb_dir)
    emb_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": EMBED_MANIFEST_SCHEMA,
        "input_digest": shard_plan_digest(units),
        "config": config,
        "mapping": [
            {
                "output_index": unit.output_index,
                "group": unit.group,
                "input_index": unit.input_index,
                "rows": unit.rows,
                "input_sha256": unit.sha256,
            }
            for unit in units
        ],
    }
    path = emb_dir / EMBED_MANIFEST_NAME
    atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    return path


def read_embed_manifest(emb_dir: Path) -> dict[str, Any] | None:
    """Read ``embed_manifest.json`` if present, else ``None``."""
    path = Path(emb_dir) / EMBED_MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} 不是合法 JSON：{exc}") from exc
    if payload.get("schema") != EMBED_MANIFEST_SCHEMA:
        raise ValueError(
            f"{path} 的 schema {payload.get('schema')!r} != {EMBED_MANIFEST_SCHEMA!r}；"
            "是别的版本写的，不能续跑"
        )
    return payload


def _normalise_languages(languages: Sequence[str] | None) -> list[str] | None:
    """Canonicalise language filter: empty or covering all allowed languages → ``None``.

    CLI 默认 ``--langs python,javascript,cpp``，而 Python 调用常省略（``None``）。
    对固定只包含 ``ALLOWED_LANGUAGES`` 的语料而言两者完全等价；归一化进 manifest
    配置指纹后，混用带与不带 ``--langs`` 续跑不会误判为配置漂移。
    """
    if not languages:
        return None
    selected = {str(lang) for lang in languages}
    unknown = selected - set(ALLOWED_LANGUAGES)
    if unknown:
        raise ValueError(f"unknown languages {sorted(unknown)}")
    if selected == set(ALLOWED_LANGUAGES):
        return None
    return sorted(selected)


def _normalise_manifest_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``config`` with full-language lists collapsed to ``None``.

    这样之前冒烟已经写进 ``embed_manifest.json`` 的 ``["cpp", "javascript", "python"]``
    也能与归一化后的 ``None`` 无痛续跑。
    """
    normalised = dict(config)
    langs = normalised.get("languages")
    if isinstance(langs, (list, tuple, set)):
        selected = {str(item) for item in langs}
        normalised["languages"] = (
            None
            if not selected or selected == set(ALLOWED_LANGUAGES)
            else sorted(selected)
        )
    return normalised


def _check_embed_manifest(
    emb_dir: Path,
    units: Sequence[ShardUnit],
    config: dict[str, Any],
) -> None:
    """Refuse to continue when the input shard set or the encoding config drifted.

    M2's `steps.py` lost documents exactly this way: an input shard set changed while
    the old `.done` files still looked valid, so new rows that should have landed in an
    existing index were skipped as "already done". The manifest makes that impossible.
    """
    manifest = read_embed_manifest(emb_dir)
    if manifest is None:
        if load_done_records(emb_dir, verify=False):
            raise ValueError(
                f"{emb_dir} 里已有分片但没有 {EMBED_MANIFEST_NAME}：无法证明这些索引对应"
                "当前输入（旧版本或 Ray 路径的产物）。请换一个 emb 目录，或删掉旧分片重跑。"
            )
        return
    digest = shard_plan_digest(units)
    if manifest["input_digest"] != digest:
        raise ValueError(
            f"{emb_dir} 的输入指纹与当前输入不一致（manifest={manifest['input_digest'][:12]}…，"
            f"现输入={digest[:12]}…）：输入分片集已变，旧 .done 的索引指向的是别的文档。"
            "续跑会静默错配 —— 请换一个 emb 目录重跑。"
        )
    if _normalise_manifest_config(manifest["config"]) != _normalise_manifest_config(config):
        raise ValueError(
            f"{emb_dir} 的编码配置与本次不同：manifest={manifest['config']}，"
            f"本次={config}。换模型/截断长度必须重算全部向量（否则同一份语料会有两种语义）。"
        )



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
    """Encode every committed input shard into **1:1 mapped** embedding shards.

    This is the path M2's L3 uses: it needs no Ray and resumes at shard granularity
    (a ``kill -9`` costs at most the shard in flight, not the whole pool).
    ``languages`` filters rows before encoding — cheap way to try one language first.

    Input may be flat, a datatrove ``part-XXXXX`` directory, or a language directory
    above those (M2's real layout); see :func:`discover_shard_groups`. Output is always
    flat with globally consecutive indexes, and the mapping is written to
    ``embed_manifest.json`` **before** the first shard.
    """
    stage1_dir = Path(stage1_dir)
    emb_dir = Path(emb_dir)
    norm_langs = _normalise_languages(languages)
    languages_set = set(norm_langs) if norm_langs else None
    if limit_rows is not None and resume:
        # 只编码一个分片的前 N 行却给它写 `.done`：下次续跑会把残缺分片当成已完成，
        # 剩下的行永久丢失。限制行数只能落在一次性冒烟目录里。
        raise ValueError(
            "limit_rows 与 resume=True 不能组合：残缺分片会被当成已完成；"
            "请给冒烟运行单独一个 emb_dir 并传 resume=False（CLI：--no-resume / --embed-limit-rows）"
        )

    units = plan_shard_units(stage1_dir)
    if not units:
        raise FileNotFoundError(
            f"{stage1_dir} 下没有已提交分片（缺 .done？）；"
            "M2 的 L2 产物在 l2/<lang>/part-XXXXX/ 下，给 --stage1-dir 指到具体语言目录或它的上层均可"
        )
    config = {
        "encoder": getattr(encoder, "model_name", type(encoder).__name__),
        "dim": EMBEDDING_DIM,
        "max_chars": max_chars,
        # 语言过滤会改变每个分片的行数，必须进指纹：换语言子集不能沿用旧分片；
        # 覆盖全三门语言时与 None 等价，统一记为 None。
        "languages": norm_langs,
    }
    _check_embed_manifest(emb_dir, units, config)
    if not resume or not (emb_dir / EMBED_MANIFEST_NAME).is_file():
        write_embed_manifest(emb_dir, units=units, config=config)

    already = load_done_records(emb_dir, verify=False) if resume else {}
    started = time.perf_counter()
    written: list[ShardRecord] = []
    skipped: list[int] = []
    rows_encoded = 0
    progress = _progress_bar(show_progress, total=len(units), desc="embed")
    try:
        for unit in units:
            if unit.output_index in already:
                skipped.append(unit.output_index)
                continue
            if limit_rows is not None and rows_encoded >= limit_rows:
                break
            records = encode_rows(
                _iter_content_rows(unit.path, languages=languages_set),
                encoder,
                batch_size=batch_size,
                max_chars=max_chars,
            )
            remaining = None if limit_rows is None else limit_rows - rows_encoded
            if remaining is not None:
                records = _take(records, remaining)
            # languages 过滤后可能 0 行：仍然写一个空分片，否则 1:1 映射就断了。
            record = commit_shard(
                emb_dir,
                unit.output_index,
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
    # 与 M2 的 `reused_existing` 同一纪律：全部命中 .done 时耗时接近 0，那是"没干活"，
    # 不是吞吐；docs_per_sec 必须报 None 而不是 0 或一个漂亮的小数。
    reused = not written and bool(skipped)
    # 续跑时 `rows_encoded` 只算本次新写的分片；磁盘上已有多少必须单独给出，
    # 否则"全续跑"会报 rows_encoded=0 而与目录里的实际条数矛盾。
    rows_on_disk = sum(
        record.rows for record in load_done_records(emb_dir, verify=False).values()
    )
    return {
        "stage": "stage3a_embed",
        "encoder": config["encoder"],
        "input_dir": str(stage1_dir),
        "output_dir": str(emb_dir),
        "input_groups": len({unit.group for unit in units}),
        "shards_planned": len(units),
        "shards_written": len(written),
        "shards_skipped": len(skipped),
        "rows_encoded": rows_encoded,
        "rows_on_disk": rows_on_disk,
        "elapsed_sec": round(elapsed, 3),
        "docs_per_sec": None if reused else round(rows_encoded / elapsed, 2)
        if elapsed > 0
        else None,
        "reused_existing": reused,
        "peak_rss_mb": peak_rss_mb(),
        "layout": "flat output, global index = order of (group, input shard)",
        "manifest": str(emb_dir / EMBED_MANIFEST_NAME),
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
def _prepare_ray_batch(
    batch: pa.Table,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    languages: Sequence[str] | None = None,
) -> pa.Table:
    """CPU 侧先过滤语言、再截断，然后交给 GPU。

    语言过滤必须在进 GPU 之前做：``--langs python`` 在本地路径里是行过滤，Ray 路径若
    不传就会**静默失效**，把三种语言一起编码进一个按 Python 建的 emb 目录。
    """
    if languages:
        mask = pc.is_in(
            batch.column("lang"),
            value_set=pa.array(sorted(languages), type=pa.string()),
        )
        batch = batch.filter(mask)
    if batch.num_rows == 0:
        return pa.table(
            {
                "doc_id": pa.array([], type=pa.string()),
                "lang": pa.array([], type=pa.string()),
                "text": pa.array([], type=pa.string()),
            }
        )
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
    languages: Sequence[str] | None = None,
    resume: bool = True,
    limit_rows: int | None = None,
) -> dict[str, Any]:
    """Full-pool embedding through Ray Data (cloud path; CPU truncate → GPU encode).

    The GPU stage is a colocated actor pool: ``actors=1, gpus_per_actor=1`` on a single
    4090, which is what the acceptance item asks for (docs/s + backpressure). Ray's
    own ``ds.stats()`` is returned in the summary because the backpressure curve
    belongs to the operator, not to this driver process.

    Input is read through :func:`plan_shard_units`, so M2's nested
    ``l2/<lang>/part-XXXXX/`` layout works exactly like the flat one; ``languages``
    filters rows **inside** the CPU stage (see :func:`_prepare_ray_batch`). Note that
    ``resume=True`` only skips writing already-committed output shards (after Ray
    inference finishes); use :func:`run_local_embed` for zero-recompute shard resume.
    """
    try:
        import ray
    except ImportError as exc:  # pragma: no cover - 云端才有
        raise RuntimeError(
            "run_ray_embed 需要 Ray：pip install -e '.[scale]'"
        ) from exc

    norm_langs = _normalise_languages(languages)
    if limit_rows is not None and resume:
        raise ValueError(
            "limit_rows 与 resume=True 不能组合：残缺分片会被当成已完成；"
            "请给冒烟运行单独一个 emb_dir 并传 resume=False（CLI：--no-resume / --embed-limit-rows）"
        )
    units = plan_shard_units(Path(stage1_dir))
    if not units:
        raise ValueError(f"{stage1_dir} 下没有已提交分片（缺 .done？）")
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    started = time.perf_counter()
    dataset = ray.data.read_parquet([str(unit.path) for unit in units])
    dataset = dataset.map_batches(
        _prepare_ray_batch,
        batch_format="pyarrow",
        batch_size=4096,
        fn_kwargs={
            "max_chars": max_chars,
            "languages": norm_langs,
        },
    )
    # 限行必须在语言过滤之后：否则 l2/ 按字母序先读 cpp，--langs python --limit-rows 500 会出 0 条。
    if limit_rows is not None:
        dataset = dataset.limit(limit_rows)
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
    reused = result.shards_written == 0 and bool(result.skipped)
    rows_on_disk = sum(
        record.rows for record in load_done_records(Path(emb_dir), verify=False).values()
    )
    return {
        "stage": "stage3a_embed_ray",
        "input_dir": str(stage1_dir),
        "output_dir": str(emb_dir),
        "shards_written": result.shards_written,
        "shards_skipped": len(result.skipped),
        "rows_encoded": result.rows_written,
        "rows_on_disk": rows_on_disk,
        "reused_existing": reused,
        "elapsed_sec": round(elapsed, 3),
        "docs_per_sec": None
        if reused or elapsed <= 0
        else round(result.rows_written / elapsed, 2),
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


def stream_teacher_sample(
    shard_root: Path,
    *,
    per_lang: dict[str, int],
    seed: int = 42,
    read_batch_size: int = 4096,
) -> list[dict[str, Any]]:
    """Two-pass streaming teacher sample over a (possibly nested) shard root.

    为什么不能 `list(iter_shard_rows(root))`：M2 的 L2 产物是
    ``l2/<lang>/part-XXXXX/shard_XXXXX.parquet``，顶层没有 ``.done``，
    ``iter_shard_rows`` 会直接返回 ``[]``；即便指到语言子目录，把 2.24 M 条
    正文（≈3.8 GB）一次读进内存再抽 2,400 条也是白白吃满内存。

    这里两遍流式：

    1. 只投影 ``doc_id``/``lang``/``size_bytes`` 三列，按语言记录 (size, id)；
    2. 按体积排序后等距抽（与 :func:`stratified_teacher_sample` 同一抽样口径），
       再流式扫一遍整行，只保留被选中的 doc_id。

    代价是两遍 IO，但第二遍只回捞 2,400 条；返回值是**完整行 dict**，可直接喂给
    :func:`build_teacher_prompt` / :func:`score_teacher_pool`。
    """
    import random

    root = Path(shard_root)
    units = plan_shard_units(root)
    if not units:
        raise FileNotFoundError(f"{root} 下没有已提交分片（缺 .done？）")

    metadata: dict[str, list[tuple[int, str]]] = {}
    for unit in units:
        parquet_file = pq.ParquetFile(unit.path)
        for batch in parquet_file.iter_batches(
            batch_size=read_batch_size,
            # 列投影：这一步不读 content，2.24 M 行也只碰三个小列。
            columns=["doc_id", "lang", "size_bytes"],
        ):
            for row in batch.to_pylist():
                lang = str(row.get("lang") or "")
                if lang not in per_lang:
                    continue
                metadata.setdefault(lang, []).append(
                    (int(row.get("size_bytes") or 0), str(row.get("doc_id")))
                )

    selected: dict[str, set[str]] = {}
    for lang, quota in per_lang.items():
        pool = sorted(metadata.get(lang, []))
        if quota <= 0 or not pool:
            continue
        if len(pool) <= quota:
            selected[lang] = {doc_id for _, doc_id in pool}
            continue
        step = len(pool) / quota
        selected[lang] = {
            pool[min(int((index + 0.5) * step), len(pool) - 1)][1]
            for index in range(quota)
        }

    wanted = set().union(*selected.values()) if selected else set()
    picked: list[dict[str, Any]] = []
    for unit in units:
        if not wanted:
            break
        for batch in iter_parquet_batches(unit.path, batch_size=read_batch_size):
            for row in batch:
                if str(row.get("doc_id")) in wanted:
                    picked.append(row)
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


def _ast_metrics_for_parquet(parquet_path: Path, wanted: set[str]) -> dict[str, Any]:
    """Return ``{doc_id: ast_metrics_json}`` for the ``wanted`` ids in one shard."""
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
    """Score the whole pool shard by shard, **requiring the 1:1 manifest**.

    ``stage1_dir`` may be any shape :func:`discover_shard_groups` understands (M2's
    ``l2/<lang>/part-XXXXX`` included); ``emb_dir`` must be a :func:`run_local_embed`
    output whose manifest digest matches the current input. That lets
    ``ast_metrics_json`` be joined per shard without building a 2.24 M-entry index in
    memory. Ray-embedded pools carry no manifest, so they are refused rather than
    silently mis-joined.
    """
    stage1_dir = Path(stage1_dir)
    emb_dir = Path(emb_dir)
    units = plan_shard_units(stage1_dir)
    if not units:
        raise FileNotFoundError(f"{stage1_dir} 下没有已提交分片")
    manifest = read_embed_manifest(emb_dir)
    if manifest is None:
        raise ValueError(
            f"{emb_dir} 缺 {EMBED_MANIFEST_NAME}：Ray 路径不保证 1:1，无法逐分片 join。"
            "请用 run_local_embed 重新产出向量（它会在写分片前先落 manifest）。"
        )
    digest = shard_plan_digest(units)
    if manifest["input_digest"] != digest:
        raise ValueError(
            f"{emb_dir} 的输入指纹与当前输入不一致：embedding 是为另一份分片集算的，"
            "逐分片 join 会取到错的 ast_metrics_json。请重跑 3A。"
        )
    scores = QualityScores()
    progress = _progress_bar(show_progress, total=len(units), desc="score")
    try:
        for unit in units:
            parquet_path = emb_dir / f"shard_{unit.output_index:05d}.parquet"
            if not parquet_path.is_file():
                raise ValueError(
                    f"{parquet_path} 不存在：3A 未完成（缺 {len(units)} 个输出分片中的一部分）。"
                    "先跑 --stage 3 补完，再打分。"
                )
            table = pq.read_table(parquet_path)
            doc_ids, langs, matrix = table_to_vectors(table, dim=dim)
            if not doc_ids:
                continue
            metrics = _ast_metrics_for_parquet(unit.path, set(doc_ids))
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


def group_keys(rows: Iterable[dict[str, Any]]) -> list[str]:
    """OOF 分组键：L3 的 ``cluster_id`` → ``repo_name`` → ``doc_id``。

    为什么要这个优先级：3C 的簇天然把近重复文档放一起，用簇做分组比按仓库更严
    （同一仓库的不同实现也可能被分开，但近重复一定同折）。若 3B 在 3C 之前跑、
    ``cluster_id`` 还是 null，就退到仓库级分组，再退到文档级（等于随机 KFold）。
    """
    keys: list[str] = []
    for row in rows:
        cluster = row.get("cluster_id")
        if cluster is not None:
            keys.append(f"cluster_{int(cluster)}")
            continue
        repo = str(row.get("repo_name") or "")
        keys.append(f"repo_{repo}" if repo else f"doc_{row.get('doc_id')}")
    return keys


# --------------------------------------------------------------------------- #
# 9b. 3B 全链路：蒸馏与全量打分（CLI 与测试共用，不依赖 API）
# --------------------------------------------------------------------------- #
@dataclass
class QualityTrainingResult:
    """OOF 蒸馏的产物：最终模型 + OOF 报告 + 按语言标签量。"""

    model: QualityModel
    oof: OofReport
    labelled_by_lang: dict[str, int]

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for report 03."""
        return {
            "labelled_by_lang": dict(sorted(self.labelled_by_lang.items())),
            "n_labelled": sum(self.labelled_by_lang.values()),
            "oof": self.oof.summary(),
        }


def _collect_row_metadata(
    shard_dir: Path, wanted: set[str]
) -> dict[str, dict[str, Any]]:
    """Stream one shard dir and keep ``ast_metrics_json``/``repo_name`` for ``wanted``.

    列投影 + 逐批过滤：训练只需要教师标签覆盖的 2,400 条元数据，不该把 224 万条的
    ``ast_metrics_json`` 全部搬进内存。
    """
    found: dict[str, dict[str, Any]] = {}
    if not wanted:
        return found
    for unit in plan_shard_units(shard_dir):
        parquet_file = pq.ParquetFile(unit.path)
        for batch in parquet_file.iter_batches(
            batch_size=4096,
            columns=["doc_id", "ast_metrics_json", "repo_name"],
        ):
            for row in batch.to_pylist():
                doc_id = str(row.get("doc_id"))
                if doc_id in wanted:
                    found[doc_id] = row
    return found


def collect_labelled_features(
    corpus_root: Path,
    emb_root: Path,
    labels: dict[str, float],
    *,
    langs: Sequence[str],
    dim: int = EMBEDDING_DIM,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], dict[str, int]]:
    """Gather features / labels / langs / OOF groups for the **labelled subset only**.

    Order follows the embedding shard order (deterministic), never a ``set`` iteration:
    OOF folds must be reproducible across runs on the same inputs.
    """
    feature_rows: list[np.ndarray] = []
    label_rows: list[float] = []
    langs_out: list[str] = []
    groups_out: list[str] = []
    by_lang: dict[str, int] = {}
    for lang in langs:
        corpus_dir = Path(corpus_root) / lang
        emb_dir = Path(emb_root) / lang
        if not corpus_dir.is_dir() or not emb_dir.is_dir():
            continue
        doc_ids, _, matrix = load_vectors(emb_dir)
        wanted = {doc_id for doc_id in doc_ids if doc_id in labels}
        if not wanted:
            continue
        metadata = _collect_row_metadata(corpus_dir, wanted)
        for index, doc_id in enumerate(doc_ids):
            if doc_id not in labels:
                continue
            row = metadata.get(doc_id)
            if row is None:
                continue
            feature_rows.append(
                build_quality_features(
                    matrix[index], row.get("ast_metrics_json"), lang, dim=dim
                )
            )
            label_rows.append(float(labels[doc_id]))
            langs_out.append(lang)
            groups_out.append(group_keys([row])[0])
            by_lang[lang] = by_lang.get(lang, 0) + 1
    features = (
        np.vstack(feature_rows)
        if feature_rows
        else np.zeros((0, len(quality_feature_names(dim))), dtype=np.float32)
    )
    return (
        features,
        np.asarray(label_rows, dtype=np.float32),
        langs_out,
        groups_out,
        by_lang,
    )


def train_quality_model_from_pool(
    corpus_root: Path,
    emb_root: Path,
    labels: dict[str, float],
    *,
    langs: Sequence[str],
    folds: int = 5,
    seed: int = 42,
    n_estimators: int = 300,
    high_score: float = 4.0,
    dim: int = EMBEDDING_DIM,
) -> QualityTrainingResult:
    """One call = 收标签 → 组特征 → OOF 报告 → 全量训练。

    这是 ``--stage 3 --only score`` 的核心；拆成库里函数是为了让 CI 能用合成标签
    验证整条链路，而不依赖教师 API。
    """
    features, target, lang_list, groups, by_lang = collect_labelled_features(
        corpus_root, emb_root, labels, langs=langs, dim=dim
    )
    if target.size < folds:
        raise ValueError(
            f"教师标签只覆盖 {target.size} 条（少于折数 {folds}）：确认 --only teacher 已跑，"
            "且 emb/<lang>/ 已由 --only embed 产出（两者都必须与标签的 doc_id 对得上）"
        )
    oof = make_oof_predictions(
        features,
        target,
        langs=lang_list,
        groups=groups,
        folds=folds,
        seed=seed,
        n_estimators=n_estimators,
        high_score=high_score,
    )
    model = train_quality_model(
        features, target, seed=seed, n_estimators=n_estimators, dim=dim
    )
    return QualityTrainingResult(model=model, oof=oof, labelled_by_lang=by_lang)


def score_pool(
    corpus_root: Path,
    emb_root: Path,
    model: QualityModel,
    *,
    langs: Sequence[str],
    dim: int = EMBEDDING_DIM,
    show_progress: bool = True,
) -> QualityScores:
    """Score every language directory and merge into one :class:`QualityScores`."""
    scores = QualityScores()
    for lang in langs:
        corpus_dir = Path(corpus_root) / lang
        emb_dir = Path(emb_root) / lang
        if not corpus_dir.is_dir() or not emb_dir.is_dir():
            continue
        part = score_shards(
            corpus_dir, emb_dir, model, dim=dim, show_progress=show_progress
        )
        scores.scores.update(part.scores)
        for lang_key, values in part.by_lang.items():
            scores.by_lang.setdefault(lang_key, []).extend(values)
    return scores


def save_quality_scores(path: Path, scores: QualityScores) -> Path:
    """Stream ``{doc_id: score}`` + per-language arrays to JSON.

    2.24 M 条 ≈ 95 MB：``json.dumps`` 整块拼字符串会再吃一份内存，所以边写边序列化，
    并且仍然走 ``.tmp`` → ``fsync`` → ``os.replace``（与分片提交同一承诺）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(
            f'{{"stage": "stage3b_scores", "n": {len(scores.scores)}, "scores": {{'
        )
        first = True
        for doc_id, value in scores.scores.items():
            if not first:
                handle.write(", ")
            first = False
            handle.write(json.dumps(str(doc_id), ensure_ascii=False))
            handle.write(": ")
            handle.write(f"{float(value):.6f}")
        handle.write('}, "by_lang": ')
        json.dump(
            {
                lang: [round(float(value), 6) for value in values]
                for lang, values in scores.by_lang.items()
            },
            handle,
            ensure_ascii=False,
        )
        handle.write("}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return path


def load_quality_scores(path: Path) -> QualityScores:
    """Read :func:`save_quality_scores` output back into :class:`QualityScores`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("stage") != "stage3b_scores":
        raise ValueError(f"{path} 不是 3B 的分数文件（stage={payload.get('stage')!r}）")
    return QualityScores(
        scores={str(key): float(value) for key, value in payload["scores"].items()},
        by_lang={
            str(lang): [float(value) for value in values]
            for lang, values in payload.get("by_lang", {}).items()
        },
    )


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


def scores_digest(scores: dict[str, float]) -> str:
    """Digest of a score table, hashed incrementally so 2.24 M entries stay cheap.

    Values are formatted to 6 decimals: the model's float32 output is stable enough at
    that precision, and it keeps the digest identical across a JSON round trip.
    """
    digest = hashlib.sha256()
    for doc_id, value in scores.items():
        digest.update(str(doc_id).encode("utf-8"))
        digest.update(b"\x00")
        digest.update(f"{float(value):.6f}".encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _check_quality_manifest(
    out_dir: Path,
    *,
    input_digest: str,
    thresholds: dict[str, float],
    scores: dict[str, float],
) -> None:
    """Refuse to resume a 3B output dir that was produced from other inputs/scores.

    Same discipline as the 3A manifest, one layer down: resuming shard 17 after the
    input or the score table changed would stitch new and old rows into one corpus.
    """
    path = Path(out_dir) / QUALITY_MANIFEST_NAME
    if not path.is_file():
        if load_done_records(out_dir, verify=False):
            raise ValueError(
                f"{out_dir} 里已有分片但没有 {QUALITY_MANIFEST_NAME}：无法证明它们与"
                "当前输入/分数对应。请换一个输出目录，或删掉旧分片重跑。"
            )
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} 不是合法 JSON：{exc}") from exc
    if payload.get("schema") != QUALITY_MANIFEST_SCHEMA:
        raise ValueError(f"{path} 的 schema 不是 {QUALITY_MANIFEST_SCHEMA}")
    if payload.get("input_digest") != input_digest:
        raise ValueError(
            f"{out_dir} 的输入指纹与当前输入不一致：续跑会把新输入的行写进旧索引。请换目录重跑。"
        )
    if payload.get("thresholds") != dict(sorted(thresholds.items())):
        raise ValueError(
            f"{out_dir} 的阈值与本次不同：manifest={payload.get('thresholds')}，"
            f"本次={dict(sorted(thresholds.items()))}。换阈值必须重写全部分片。"
        )
    if payload.get("scores_digest") != scores_digest(scores):
        raise ValueError(
            f"{out_dir} 的分数指纹与本次不同：模型已换（或重训过），旧分片里是另一套分数。"
            "请换输出目录重跑。"
        )


def load_scored_quality(scored_dir: Path) -> dict[str, float]:
    """Read ``{doc_id: quality_score}`` from 3B's scored shards (Stage 3C's input).

    Unscored rows are kept with ``NaN`` rather than dropped: they already passed the 3B
    threshold (*unknown* is not *bad*), so 3C must keep them too. Only finite values are
    handed to :func:`semdedup_faiss.restrict_to_kept` as quality.
    """
    paths = sorted(Path(scored_dir).glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"{scored_dir} 下没有 *.parquet（该参数应指向 3B apply_quality_scores 的输出目录）"
        )
    scores: dict[str, float] = {}
    for path in paths:
        table = pq.read_table(path, columns=["doc_id", "quality_score"])
        ids = table.column("doc_id").to_pylist()
        values = table.column("quality_score").to_pylist()
        for doc_id, value in zip(ids, values, strict=True):
            scores[str(doc_id)] = float("nan") if value is None else float(value)
    return scores


def apply_quality_scores(
    stage1_dir: Path,
    out_dir: Path,
    *,
    scores: dict[str, float],
    thresholds: dict[str, float] | None = None,
    resume: bool = True,
    show_progress: bool = True,
    min_retention: float = 0.5,
) -> dict[str, Any]:
    """Rewrite input shards with ``quality_score`` filled and low-score rows dropped.

    Input may be any shape :func:`discover_shard_groups` understands (M2's nested
    ``l2/<lang>/part-XXXXX`` included); output is **flat** with the plan's global
    indexes, which is what 3C/3D and the mmap packer consume downstream.

    Resume is guarded by ``quality_manifest.json`` (input + threshold + score digest),
    so a re-trained model cannot silently stitch its scores onto old shards. Rows the
    model never saw keep ``NaN`` and are **kept**: an unscored row must not be silently
    deleted because ``NaN < threshold`` happens to be False in numpy but the intent is
    "unknown", not "bad".
    """
    stage1_dir = Path(stage1_dir)
    out_dir = Path(out_dir)
    thresholds = thresholds or {}
    units = plan_shard_units(stage1_dir)
    if not units:
        raise FileNotFoundError(f"{stage1_dir} 下没有已提交分片")
    input_digest = shard_plan_digest(units)
    _check_quality_manifest(
        out_dir, input_digest=input_digest, thresholds=thresholds, scores=scores
    )
    if not (out_dir / QUALITY_MANIFEST_NAME).is_file():
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(
            out_dir / QUALITY_MANIFEST_NAME,
            json.dumps(
                {
                    "schema": QUALITY_MANIFEST_SCHEMA,
                    "input_digest": input_digest,
                    "thresholds": dict(sorted(thresholds.items())),
                    "scores_digest": scores_digest(scores),
                    "n_scores": len(scores),
                },
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
            + "\n",
        )
    already = load_done_records(out_dir, verify=False) if resume else {}

    started = time.perf_counter()
    rows_in = 0
    rows_out = 0
    dropped: dict[str, int] = {}
    kept_by_lang: dict[str, int] = {}
    written: list[ShardRecord] = []
    skipped: list[int] = []
    progress = _progress_bar(show_progress, total=len(units), desc="apply")
    try:
        for unit in units:
            if unit.output_index in already:
                skipped.append(unit.output_index)
                continue
            counter = {"in": 0}

            def scored_rows(
                path: Path = unit.path, bucket: dict[str, int] = counter
            ) -> Iterator[dict[str, Any]]:
                for batch in iter_parquet_batches(path, batch_size=4096):
                    for row in batch:
                        bucket["in"] += 1
                        resolved = _scored_row(row, scores, thresholds)
                        lang = str(row.get("lang"))
                        if resolved is None:
                            dropped[lang] = dropped.get(lang, 0) + 1
                            continue
                        kept_by_lang[lang] = kept_by_lang.get(lang, 0) + 1
                        yield resolved

            record = commit_shard(
                out_dir,
                unit.output_index,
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
    # 分语言留存率：`max(floor, quantile)` 里的 floor 是**抬高**门槛的，分数整体偏低的语言
    # （如 C++ 模板代码）可能被清空。这里把它显式暴露出来并告警，避免"某种语言悄悄消失"
    # 只体现在总数上。
    retention_by_lang: dict[str, float] = {}
    for lang in sorted(set(dropped) | set(kept_by_lang)):
        total = dropped.get(lang, 0) + kept_by_lang.get(lang, 0)
        retention_by_lang[lang] = round(kept_by_lang.get(lang, 0) / total, 6) if total else 0.0
    warnings = [
        f"{lang} 留存率仅 {value:.1%}（阈值 {thresholds.get(lang)!r}）："
        "分语言阈值可能过严，检查 floor 与该语言分数分布"
        for lang, value in retention_by_lang.items()
        if value < min_retention and thresholds.get(lang) is not None
    ]
    rows_out_on_disk = sum(
        record.rows for record in load_done_records(out_dir, verify=False).values()
    )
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
        "kept_by_lang": kept_by_lang,
        "retention_by_lang": retention_by_lang,
        "warnings": warnings,
        "rows_on_disk": rows_out_on_disk,
        "thresholds": dict(sorted(thresholds.items())),
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": peak_rss_mb(),
        "layout": "flat output, global index = order of (group, input shard)",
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
