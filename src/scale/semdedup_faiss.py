"""L3 FAISS 球面 K-Means 簇内去重（设计规范 §3.5 Stage 3C / §3.4 L3）。

思路
----
全量两两比较是 ``O(N²)``，1M 文档就是 10¹² 次余弦计算。SemDeDup 用 **聚类把问题切成
K 份**：先训练 K 个球面质心（``K = 1024 ~ 2048``），每个文档只与**同簇**的文档比较，
复杂度降为 ``O(N²/K)``；簇内按质量分从高到低贪心保留，余弦相似度超过阈值
（默认 ``0.92``）的更低分文档被移除。

依赖分层（为了本地可测）
------------------------
* `dedup_cluster` / `bruteforce_dedup` 是**纯 numpy**：簇内去重与 ``O(N²)`` 基线都不需要
  FAISS，可以离线单测；
* `train_kmeans` / `assign_clusters` 才需要 ``faiss``（懒加载）。

向量来源
--------
输入是 Stage 3A 产出的 ``emb_shard_XXXXX.parquet``（``doc_id`` / ``lang`` /
``embedding: float16[384]``）。M2 阶段可以先用 V1 的 ``24,497`` 条跑一次 CPU 嵌入，
不必等 M3 的全量 Ray 流水线（见 M1 记录 §14 的决策）。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CLUSTERS = 1024
DEFAULT_THRESHOLD = 0.92
DEFAULT_BATCH = 4096


# --------------------------------------------------------------------------- #
# 纯 numpy 核心（可离线测）
# --------------------------------------------------------------------------- #
def normalise_rows(matrix: np.ndarray) -> np.ndarray:
    """Return row-wise L2 normalised ``matrix`` (zero rows stay zero)."""
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {array.shape}")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def dedup_cluster(
    matrix: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    quality: np.ndarray | None = None,
) -> list[int]:
    """Greedy within-cluster dedup; return the **kept** row indices.

    Rows are visited in descending ``quality`` (higher quality survives), and a row is
    dropped when its cosine similarity to any already-kept row reaches ``threshold``.
    Vectors are normalised internally, so callers do not have to pre-normalise.
    """
    array = normalise_rows(matrix)
    count = array.shape[0]
    if count == 0:
        return []

    order = _quality_order(count, quality)
    # 预分配：原来每保留一条就 np.vstack 一次，复杂度 O(k²·d) 且反复拷贝整个矩阵。
    # 最坏情况（全部保留）需要 count × d 的缓冲，簇内规模有限，可接受。
    buffer = np.empty((count, array.shape[1]), dtype=np.float32)
    kept_index = np.empty(count, dtype=np.int64)
    kept_count = 0
    for index in order:
        if kept_count == 0:
            buffer[0] = array[index]
            kept_index[0] = index
            kept_count = 1
            continue
        if float((buffer[:kept_count] @ array[index]).max()) >= threshold:
            continue
        buffer[kept_count] = array[index]
        kept_index[kept_count] = index
        kept_count += 1
    return sorted(int(value) for value in kept_index[:kept_count])


def _quality_order(count: int, quality: np.ndarray | None) -> list[int]:
    """Return indices ordered by descending quality, ties broken by ascending index."""
    if quality is None:
        return list(range(count))
    scores = np.asarray(quality, dtype=np.float64).reshape(-1)
    if scores.shape[0] != count:
        raise ValueError(f"quality has {scores.shape[0]} entries but matrix has {count} rows")
    # 先按 index 升序，再稳定排序到分数降序：平局时保留较小 index，结果确定
    return sorted(range(count), key=lambda index: (-float(scores[index]), index))


def bruteforce_dedup(
    matrix: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    quality: np.ndarray | None = None,
    batch: int = DEFAULT_BATCH,
) -> list[int]:
    """``O(N²)`` reference implementation, used as the complexity baseline.

    Chunked over the query axis so the temporary similarity matrix is
    ``batch × kept`` rather than ``N × N`` — that keeps the baseline runnable at
    moderately large N while remaining algorithmically quadratic.
    """
    array = normalise_rows(matrix)
    total = array.shape[0]
    if total == 0:
        return []
    order = _quality_order(total, quality)
    kept: list[int] = []
    kept_matrix = np.zeros((0, array.shape[1]), dtype=np.float32)
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        candidates = array[chunk]
        if kept_matrix.shape[0]:
            sims = candidates @ kept_matrix.T
            conflicts = sims.max(axis=1) >= threshold
        else:
            conflicts = np.zeros(len(chunk), dtype=bool)
        for position, index in enumerate(chunk):
            if conflicts[position]:
                continue
            if kept_matrix.shape[0] and float((kept_matrix @ array[index]).max()) >= threshold:
                continue
            kept.append(int(index))
            kept_matrix = np.vstack([kept_matrix, array[[index]]])
    return sorted(kept)


# --------------------------------------------------------------------------- #
# FAISS（懒加载）
# --------------------------------------------------------------------------- #
def train_kmeans(
    vectors: np.ndarray,
    *,
    clusters: int = DEFAULT_CLUSTERS,
    iterations: int = 20,
    spherical: bool = True,
    seed: int = 42,
) -> Any:
    """Train spherical K-Means on ``vectors`` with FAISS and return a fitted object.

    ``faiss`` 是 ``[scale]`` 里的可选依赖，因此在这里懒加载；未安装时给出指向安装方式的
    错误，而不是抛原始 ``ImportError``。
    """
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise RuntimeError(
            "faiss 未安装。L3 SemDeDup 需要 `pip install -e \".[scale]\"`。"
        ) from exc

    matrix = normalise_rows(vectors)
    if matrix.shape[0] < clusters:
        raise ValueError(
            f"样本数({matrix.shape[0]})少于簇数({clusters})，请减小 clusters"
        )
    kmeans = faiss.Kmeans(
        matrix.shape[1],
        clusters,
        niter=iterations,
        verbose=False,
        spherical=spherical,
        seed=seed,
        min_points_per_centroid=1,
    )
    kmeans.train(matrix)
    kmeans.centroids = normalise_rows(kmeans.centroids)
    return kmeans


def assign_clusters(vectors: np.ndarray, kmeans: Any, *, batch: int = DEFAULT_BATCH) -> np.ndarray:
    """Assign every row of ``vectors`` to its nearest centroid; return cluster ids."""
    matrix = normalise_rows(vectors)
    index = _inner_product_index(kmeans.centroids)
    labels = np.empty(matrix.shape[0], dtype=np.int32)
    for start in range(0, matrix.shape[0], batch):
        chunk = matrix[start : start + batch]
        _, ids = index.search(chunk, 1)
        labels[start : start + batch] = ids.reshape(-1).astype(np.int32)
    return labels


def _inner_product_index(centroids: np.ndarray) -> Any:
    """Build an ``IndexFlatIP`` over (already normalised) centroids."""
    import faiss

    index = faiss.IndexFlatIP(centroids.shape[1])
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    return index


# --------------------------------------------------------------------------- #
# 语料级编排
# --------------------------------------------------------------------------- #
@dataclass
class SemdedupResult:
    """L3 去重结果与观测值。"""

    rows_in: int = 0
    rows_kept: int = 0
    removed: int = 0
    clusters: int = 0
    cluster_sizes: dict[int, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    documents_per_sec: float | None = None
    threshold: float = DEFAULT_THRESHOLD
    k: int = DEFAULT_CLUSTERS
    #: 保留下来的 doc_id（``collect_ids=True`` 时填充，供下游打包/FIM 使用）。
    kept_ids: list[str] = field(default_factory=list)
    #: ``doc_id -> cluster_id``，可直接写进 `CodeFileRecord.cluster_id`。
    cluster_of: dict[str, int] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for report 02."""
        sizes = sorted(self.cluster_sizes.values(), reverse=True)
        return {
            "rows_in": self.rows_in,
            "rows_kept": self.rows_kept,
            "removed": self.removed,
            "removal_rate": round(self.removed / self.rows_in, 6) if self.rows_in else 0.0,
            "clusters": self.clusters,
            "largest_cluster": sizes[0] if sizes else 0,
            "mean_cluster_size": round(float(np.mean(sizes)), 2) if sizes else 0.0,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "documents_per_sec": self.documents_per_sec,
            "threshold": self.threshold,
            "k": self.k,
            "kept_ids_collected": len(self.kept_ids),
        }


def load_embeddings(emb_dir: Path, *, lang: str | None = None) -> tuple[list[str], np.ndarray, dict[str, float]]:
    """Load every embedding shard, returning ``(doc_ids, matrix, quality)``."""
    import pyarrow.parquet as pq

    doc_ids: list[str] = []
    vectors: list[np.ndarray] = []
    quality: dict[str, float] = {}
    for path in sorted(Path(emb_dir).glob("*.parquet")):
        table = pq.read_table(path)
        columns = set(table.column_names)
        if lang is not None and "lang" in columns:
            langs = table.column("lang").to_pylist()
        else:
            langs = None
        ids = table.column("doc_id").to_pylist()
        raw = table.column("embedding").to_pylist()
        scores = table.column("quality_score").to_pylist() if "quality_score" in columns else None
        for position, doc_id in enumerate(ids):
            if langs is not None and langs[position] != lang:
                continue
            doc_ids.append(str(doc_id))
            vectors.append(np.asarray(raw[position], dtype=np.float32))
            if scores is not None and scores[position] is not None:
                value = scores[position]
                if not (isinstance(value, float) and np.isnan(value)):
                    quality[str(doc_id)] = float(value)
    matrix = (
        np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)
    )
    return doc_ids, matrix, quality


def semdedup(
    vectors: np.ndarray,
    doc_ids: list[str],
    *,
    clusters: int = DEFAULT_CLUSTERS,
    threshold: float = DEFAULT_THRESHOLD,
    quality: dict[str, float] | None = None,
    collect_ids: bool = False,
) -> SemdedupResult:
    """Cluster ``vectors`` and remove near-duplicates inside each cluster.

    Returns the kept counts and the per-cluster sizes; the caller decides where to write
    the surviving documents (this module only decides *which* documents survive).
    """
    if vectors.shape[0] != len(doc_ids):
        raise ValueError(
            f"vectors({vectors.shape[0]}) 与 doc_ids({len(doc_ids)}) 数量不一致"
        )
    if vectors.shape[0] == 0:
        return SemdedupResult(threshold=threshold, k=clusters)

    started = time.perf_counter()
    effective_k = max(1, min(clusters, vectors.shape[0]))
    kmeans = train_kmeans(vectors, clusters=effective_k)
    labels = assign_clusters(vectors, kmeans)

    quality_vector = (
        np.array([quality.get(doc_id, 0.0) for doc_id in doc_ids], dtype=np.float64)
        if quality
        else None
    )

    kept_total = 0
    cluster_sizes: dict[int, int] = {}
    kept_ids: list[str] = []
    cluster_of: dict[str, int] = {}
    for cluster_id in np.unique(labels):
        positions = np.flatnonzero(labels == cluster_id)
        cluster_quality = None if quality_vector is None else quality_vector[positions]
        kept_local = dedup_cluster(
            vectors[positions], threshold=threshold, quality=cluster_quality
        )
        kept_total += len(kept_local)
        cluster_sizes[int(cluster_id)] = len(kept_local)
        if collect_ids:
            for local in kept_local:
                doc_id = doc_ids[int(positions[local])]
                kept_ids.append(doc_id)
                cluster_of[doc_id] = int(cluster_id)

    elapsed = time.perf_counter() - started
    total = int(vectors.shape[0])
    return SemdedupResult(
        rows_in=total,
        rows_kept=kept_total,
        removed=total - kept_total,
        clusters=len(cluster_sizes),
        cluster_sizes=cluster_sizes,
        elapsed_sec=elapsed,
        documents_per_sec=round(total / elapsed, 1) if elapsed > 0 else None,
        threshold=threshold,
        k=effective_k,
        kept_ids=sorted(kept_ids),
        cluster_of=cluster_of,
    )


def write_removals(path: Path, remove_ids: list[str], summary: dict[str, Any]) -> None:
    """Persist the removal list plus a summary sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps({"doc_id": doc_id}) for doc_id in remove_ids) + "\n",
        encoding="utf-8",
    )
    sidecar = path.with_suffix(".summary.json")
    sidecar.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )


__all__ = [
    "DEFAULT_CLUSTERS",
    "DEFAULT_THRESHOLD",
    "SemdedupResult",
    "assign_clusters",
    "bruteforce_dedup",
    "dedup_cluster",
    "load_embeddings",
    "normalise_rows",
    "semdedup",
    "train_kmeans",
    "write_removals",
]
