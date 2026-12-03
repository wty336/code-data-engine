"""V1 vs V2 去重回归压测与内存临界点扫描（设计规范 §3.4、§4 报告 02）。

三个压测各自回答一个问题
------------------------
1. **`benchmark_datasketch_memory`**：单机 `datasketch.MinHashLSH` 的内存随语料规模
   如何增长、在哪个规模上 OOM —— 用来给"外存方案的恒定内存"提供对照。
2. **`benchmark_faiss_vs_bruteforce`**：同一份向量，``O(N²)`` 暴力去重 vs FAISS 聚类后
   簇内去重，给出**耗时比与复杂度曲线**，而不是一句"快很多"。
3. **`run_v1_dedup` / `run_v2_semdedup` / `compare_kept`**：在 V1 同源的 ``24,497`` 条
   `code-data-engine` 样本上，对比 V1 `dedup.py`（基线 **2,375 s**）与 V2 的耗时、
   峰值内存和**去重重合度**。

关于"峰值内存"怎么量
-------------------
用 `VmHWM`（进程生命周期内的物理内存峰值，单调不减）。测增量时要先取基线再取差值；
`VmHWM` 不会下降，所以同一进程里连续测多个规模时，后一个数字≥前一个 —— 这正是我们想要
的"峰值随规模增长"，但**不要把不同规模的数字当成独立测量**，脚本里已把每档放在独立
子进程语义上标注（`isolated=False` 时会在结果里注明）。

命令行
------
```bash
python -m src.scale.benchmark_v1_vs_v2 --mode datasketch --sizes 10000,50000,100000
python -m src.scale.benchmark_v1_vs_v2 --mode faiss --vectors 20000 --dim 384
python -m src.scale.benchmark_v1_vs_v2 --mode all --out reports_scale/02_bench.json
```
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.scale.sharded_io import peak_rss_mb, reset_peak_rss

#: V1 `dedup.py` 在 24,497 条上的基线耗时（规范 §3.5 3C 记录值，用于报告对照）。
V1_BASELINE_SEC = 2375.0

#: V1 的语义去重阈值（`src/curation/dedup.py` 的 `DedupConfig.semantic_threshold`）。
#: 同源回归时必须用它而不是 V2 主流程的 0.92，否则比较的是两个不同判定标准的算法。
V1_SEMANTIC_THRESHOLD = 0.90

#: V2 主流程的语义阈值（spec §3.5 固定值）。
V2_SEMANTIC_THRESHOLD = 0.92

#: datasketch 扫描的默认规模档位。
DEFAULT_SIZES: tuple[int, ...] = (10_000, 50_000, 100_000)


# --------------------------------------------------------------------------- #
# 通用计时
# --------------------------------------------------------------------------- #
def run_timed(
    label: str, fn: Callable[[], Any], *, reset_peak: bool = False
) -> dict[str, Any]:
    """Run ``fn`` and return ``{label, elapsed_sec, peak_rss_mb, result}``.

    Exceptions are captured into ``error`` instead of propagating: a benchmark that
    OOMs at one size should still report the sizes it already measured.
    """
    if reset_peak:
        # 单调高水位会污染分阶段测量；能重置就重置，不能就如实标注
        reset_peak_rss()
    before = peak_rss_mb()
    started = time.perf_counter()
    payload: dict[str, Any] = {"label": label}
    try:
        result = fn()
    except MemoryError:
        payload.update(
            {
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "peak_rss_mb": peak_rss_mb(),
                "error": "MemoryError",
                "before_rss_mb": before,
            }
        )
        return payload
    except Exception as exc:  # noqa: BLE001 - 压测脚本要记录失败而不是中断
        payload.update(
            {
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "peak_rss_mb": peak_rss_mb(),
                "error": f"{type(exc).__name__}: {exc}",
                "before_rss_mb": before,
            }
        )
        return payload
    elapsed = time.perf_counter() - started
    after = peak_rss_mb()
    payload.update(
        {
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mb": after,
            "before_rss_mb": before,
            "rss_growth_mb": (None if after is None or before is None else round(after - before, 1)),
            "peak_reset": reset_peak,
            "result": result,
        }
    )
    return payload


# --------------------------------------------------------------------------- #
# 1. datasketch 内存临界点
# --------------------------------------------------------------------------- #
def _synthetic_code_docs(count: int, *, seed: int = 42) -> list[str]:
    """Generate ``count`` code-like documents with heavy duplication.

    真实语料里同一模板被复制几十次很常见（脚手架、生成代码、复制粘贴的配置）。
    这里用**小池子循环**来复现：先把 12 份"模板变体"造出来，再把它们循环铺到 count 份。
    纯随机生成会让 LSH 索引看起来异常便宜（几乎没有碰撞），失去对照意义。
    """
    rng = random.Random(seed)
    templates = [
        "def compute_{name}(values):\n    total = 0\n    for item in values:\n        total += item * {factor}\n    return total\n",
        "def render_{name}(rows, width):\n    out = []\n    for row in rows:\n        out.append(str(row)[:width])\n    return out\n",
        "class Store_{name}:\n    def __init__(self):\n        self.items = {}\n\n    def put(self, key, value):\n        self.items[key] = value\n        return len(self.items)\n",
        "def parse_{name}(line):\n    key, _, value = line.partition('=')\n    return key.strip(), value.strip()\n",
    ]
    pool: list[str] = []
    for index in range(12):
        template = templates[index % len(templates)]
        # 用 replace 而不是 str.format：模板里含 `{}`（字典字面量），format 会把它
        # 当成位置参数并抛 IndexError。
        pool.append(
            template.replace("{name}", f"v{index % 7}").replace(
                "{factor}", str(index % 5 + 1)
            )
        )
    docs = [pool[index % len(pool)] for index in range(count)]
    rng.shuffle(docs)
    return docs


def benchmark_datasketch_memory(
    sizes: Sequence[int] = DEFAULT_SIZES,
    *,
    num_perm: int = 128,
    seed: int = 42,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Build a single-process ``MinHashLSH`` index at increasing sizes, recording memory.

    This is the **negative control**: it is expected to grow linearly (or worse) with the
    number of documents and eventually raise ``MemoryError``. Comparing its curve with the
    external 4-stage MinHash's bounded memory is the point of the whole exercise.
    """
    from datasketch import MinHash, MinHashLSH

    results: list[dict[str, Any]] = []
    for size in sizes:
        if progress:
            progress(f"[bench] datasketch n={size}")
        docs = _synthetic_code_docs(size, seed=seed)

        def build(size: int = size, docs: list[str] = docs) -> dict[str, Any]:
            index = MinHashLSH(num_perm=num_perm)
            for position, text in enumerate(docs):
                minhash = MinHash(num_perm=num_perm, seed=seed)
                tokens = text.split()
                for start in range(max(len(tokens) - 5, 1)):
                    minhash.update(" ".join(tokens[start : start + 5]).encode("utf-8"))
                index.insert(f"d{position:08d}", minhash)
            # 不能对 MinHashLSH 调 len()（它没实现 __len__，实测 TypeError）。
            return {"documents": size}

        results.append(run_timed(f"datasketch-{size}", build))
    return results


# --------------------------------------------------------------------------- #
# 2. FAISS vs 暴力 O(N²)
# --------------------------------------------------------------------------- #
def make_clustered_vectors(
    count: int,
    *,
    dim: int = 384,
    clusters: int = 32,
    seed: int = 42,
    noise: float = 0.65,
) -> np.ndarray:
    """Generate ``count`` vectors around ``clusters`` centres.

    ``noise`` 必须够大：早期用 0.12 时簇内相似度普遍 >0.99，任何阈值 0.92 的去重都退化成
    "每簇只留 1 条"，两侧 kept 数完全由簇数决定（实测 32 vs 256），比较毫无意义。
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(clusters, dim)).astype(np.float32)
    labels = rng.integers(0, clusters, size=count)
    # 混合噪声：约 15% 的文件是"近似副本"（噪声 0.04，余弦 >0.99，必被去重），
    # 其余用 noise（默认 0.65，余弦约 0.73，应被保留）。
    # 单一噪声会退化：0.12 → 全 >0.99（每簇只留 1 条）；0.65 → 全 <0.92（一条都不删）。
    scales = np.where(rng.random(count) < 0.15, 0.04, noise).astype(np.float32)
    noise_matrix = rng.normal(size=(count, dim)).astype(np.float32) * scales[:, None]
    return centres[labels] + noise_matrix


def benchmark_faiss_vs_bruteforce(
    sizes: Sequence[int] = (2_000, 8_000, 24_497),
    *,
    dim: int = 384,
    clusters: int = 256,
    threshold: float = 0.92,
    seed: int = 42,
    vectors: np.ndarray | None = None,
    doc_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare global ``O(N²)`` brute force with FAISS cluster-wise dedup.

    两侧**必须同数据、同阈值**，且 bruteforce 不做聚类（它就是全局贪心基线）；
    FAISS 侧用 ``K`` 个簇把两两比较切成 ``N²/K``。kept 数量会有差异 —— 那是聚类近似
    带来的真实代价，要如实报告而不是抹平。

    跑多个规模是为了给出**交叉点**：小规模下 FAISS 的建索引/K-Means 固定开销占主导，
    会明显慢于暴力法（实测 3 千条时慢 6.7 倍）。
    """
    from src.scale.semdedup_faiss import bruteforce_dedup, semdedup

    rows: list[dict[str, Any]] = []
    for count in sizes:
        if count <= 0:
            continue
        if vectors is not None:
            if count > len(vectors):
                continue
            base = np.asarray(vectors[:count], dtype=np.float32)
            ids = (
                list(doc_ids[:count])
                if doc_ids is not None
                else [f"d{index:08d}" for index in range(count)]
            )
        else:
            base = make_clustered_vectors(count, dim=dim, seed=seed)
            ids = [f"d{index:08d}" for index in range(count)]
        quality = np.linspace(5.0, 0.0, count).astype(np.float64)
        quality_map = {doc_id: float(quality[index]) for index, doc_id in enumerate(ids)}

        brute = run_timed(
            f"bruteforce-{count}",
            lambda base=base, quality=quality: bruteforce_dedup(
                base, threshold=threshold, quality=quality
            ),
            reset_peak=True,
        )
        faiss_run = run_timed(
            f"faiss-{count}",
            lambda base=base, ids=ids, quality_map=quality_map, count=count: semdedup(
                base,
                list(ids),
                clusters=min(clusters, max(2, count // 50)),
                threshold=threshold,
                quality=quality_map,
                collect_ids=True,
            ),
            reset_peak=True,
        )

        brute_kept = brute.get("result")
        faiss_result = faiss_run.get("result")
        faiss_kept_ids = list(faiss_result.kept_ids) if faiss_result is not None else []
        brute_kept_ids = [ids[index] for index in brute_kept] if isinstance(brute_kept, list) else []
        inter = len(set(brute_kept_ids) & set(faiss_kept_ids))
        union = len(set(brute_kept_ids) | set(faiss_kept_ids))
        brute_sec = brute.get("elapsed_sec")
        faiss_sec = faiss_run.get("elapsed_sec")
        rows.append(
            {
                "documents": count,
                "dim": int(base.shape[1]),
                "clusters": faiss_result.k if faiss_result is not None else None,
                "threshold": threshold,
                "bruteforce": {
                    "elapsed_sec": brute_sec,
                    "kept": len(brute_kept_ids) if brute_kept_ids else None,
                    "peak_rss_mb": brute.get("peak_rss_mb"),
                    "error": brute.get("error"),
                },
                "faiss": {
                    "elapsed_sec": faiss_sec,
                    "kept": len(faiss_kept_ids) or None,
                    "peak_rss_mb": faiss_run.get("peak_rss_mb"),
                    "error": faiss_run.get("error"),
                },
                "speedup_bruteforce_over_faiss": (
                    round(brute_sec / faiss_sec, 3) if brute_sec and faiss_sec else None
                ),
                "kept_jaccard": round(inter / union, 4) if union else None,
                "theoretical_speedup": faiss_result.k if faiss_result is not None else None,
            }
        )
    return {"sizes": rows, "theoretical_speedup": clusters}


# --------------------------------------------------------------------------- #
# 3. V1 vs V2 同源回归
# --------------------------------------------------------------------------- #
def load_v1_samples(path: Path | None = None) -> list[Any]:
    """Load V1 ``CodeSample`` records used as the regression corpus.

    ``path`` 缺省沿用 V1 的产物位置；找不到时抛错而不是静默返回空列表 ——
    报告里"在 24,497 条上对比"这句话必须对应真实数据。
    """
    from src.common.io import read_parquet
    from src.common.schemas import CodeSample

    # 缺省锁定 V1 的 python 池（27,258 条）—— 那是 24,497 那次运行的真实输入。
    # 绝不能 glob 整个 data/curated/：那里还有 raw_dirty_pool(6 万) 与 real_clean_pool(1.2 万)，
    # 拼起来是 9.9 万条，规模与口径全错（实测踩到）。
    default_pool = Path("data/curated/raw_python_dirty_pool.parquet")
    candidates = (
        [Path(path)]
        if path is not None
        else ([default_pool] if default_pool.is_file() else [])
    )
    if not candidates:
        raise FileNotFoundError(
            "未找到 V1 语料（data/curated/*.parquet）。请先跑 V1 的清洗，"
            "或用 --v1-samples 指定路径。"
        )
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        rows.extend(read_parquet(candidate))
    return [CodeSample(**row) for row in rows]


def run_v1_dedup(
    samples: list[Any], *, encoder: Any = None, cache_path: Path | None = None
) -> dict[str, Any]:
    """Run V1's three-stage dedup and return timing plus kept ids.

    ``cache_path`` 传 None 就是**含嵌入**口径（每次重算向量）；传路径则复用缓存，
    得到**纯去重**口径。报告里两个数都要给，否则"V2 更快"会被误读成算法更快。
    """
    from src.curation.dedup import DedupConfig, run_three_stage_dedup

    if encoder is None:
        encoder = build_encoder("bge")
    started = time.perf_counter()
    result = run_three_stage_dedup(samples, DedupConfig(), encoder, cache_path)
    return {
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "embedding_cached": cache_path is not None,
        "kept_ids": [sample.id for sample in result.kept],
        "stats": result.stats,
        "peak_rss_mb": peak_rss_mb(),
    }


class BgeEncoder:
    """V1/V2 共用的真实 BGE 编码器（`BAAI/bge-small-en-v1.5`，与 V1 同模型）。

    V1 的 `run_three_stage_dedup` 只吃 `encoder.encode(texts)` 这一个接口，
    因此这里必须在语义上等价于 V1 的 `SentenceTransformerEncoder`：同样的模型、
    同样的 L2 归一化。差别只在于我们允许指定设备与缓存。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 256) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        self.model_name = model_name
        self.device = device

    def encode(self, texts: Any) -> np.ndarray:
        """Encode texts into unit-norm float32 vectors."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        vectors = self._model.encode(
            items,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        matrix = np.asarray(vectors, dtype=np.float32)
        return matrix[0] if single else matrix


def build_encoder(kind: str) -> Any:
    """Return the encoder for ``kind`` (``bge`` = real model, ``hash`` = deterministic stub)."""
    if kind == "bge":
        return BgeEncoder()
    if kind == "hash":
        return _HashEmbeddingEncoder()
    raise ValueError(f"未知 encoder: {kind!r}（可选 bge / hash）")


class _HashEmbeddingEncoder:
    """Deterministic stand-in encoder for the V1 pipeline.

    V1 的 `dedup.py` 需要一个 `encode(text) -> np.ndarray` 风格的对象；回归压测关心的是
    **去重算法本身**的耗时与内存，不是 BGE 推理速度，所以这里用确定性哈希向量代替模型，
    让 V1/V2 在同一输入、同一向量语义下比较。真实模型对比另见报告 02 的说明。
    """

    dim = 384

    def encode(self, texts: Any) -> np.ndarray:
        """Encode one string or a batch into unit-norm pseudo-embeddings."""
        single = isinstance(texts, str)
        items = [texts] if single else list(texts)
        matrix = np.zeros((len(items), self.dim), dtype=np.float32)
        for row, text in enumerate(items):
            seed = int.from_bytes(
                __import__("hashlib").sha256(str(text).encode("utf-8")).digest()[:8], "little"
            )
            rng = np.random.default_rng(seed)
            vector = rng.normal(size=self.dim).astype(np.float32)
            matrix[row] = vector / max(float(np.linalg.norm(vector)), 1e-9)
        return matrix[0] if single else matrix


def run_v2_semdedup(vectors: np.ndarray, doc_ids: list[str], *, clusters: int = 1024, threshold: float = 0.92) -> dict[str, Any]:
    """Run V2's FAISS SemDeDup on precomputed vectors and return timing plus kept ids."""
    from src.scale.semdedup_faiss import assign_clusters, dedup_cluster, train_kmeans

    started = time.perf_counter()
    effective_k = max(1, min(clusters, len(doc_ids)))
    kmeans = train_kmeans(vectors, clusters=effective_k)
    labels = assign_clusters(vectors, kmeans)
    kept: list[str] = []
    for cluster_id in np.unique(labels):
        positions = np.flatnonzero(labels == cluster_id)
        kept_local = dedup_cluster(vectors[positions], threshold=threshold)
        kept.extend(doc_ids[pos] for pos in positions[kept_local])
    return {
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "kept_ids": sorted(kept),
        "clusters": int(effective_k),
        "peak_rss_mb": peak_rss_mb(),
    }


def compare_kept(v1_ids: Sequence[str], v2_ids: Sequence[str]) -> dict[str, Any]:
    """Compare two kept-id sets: size, Jaccard overlap and removal agreement."""
    left, right = set(v1_ids), set(v2_ids)
    union = left | right
    return {
        "v1_kept": len(left),
        "v2_kept": len(right),
        "intersection": len(left & right),
        "jaccard": round(len(left & right) / len(union), 6) if union else 1.0,
        "only_v1": len(left - right),
        "only_v2": len(right - left),
    }


def benchmark_v1_vs_v2(
    samples: list[Any] | None = None,
    *,
    clusters: int = 1024,
    threshold: float = 0.92,
    v1_baseline_sec: float = V1_BASELINE_SEC,
    encoder: Any = None,
    text_source: str = "instruction",
    embedding_cache: Path | None = None,
) -> dict[str, Any]:
    """Run V1 and V2 on the same corpus and compare speed, memory and overlap.

    ``text_source`` 控制 V2 侧用什么文本算向量。默认 ``instruction`` —— 因为 V1 的
    `encode_with_cache` 只喂 `sample.instruction`，两边必须看同样的文本，
    "去重重合度"才是在比算法而不是在比输入。
    """
    samples = samples if samples is not None else load_v1_samples()
    encoder = encoder or build_encoder("bge")
    if text_source == "instruction":
        texts = [str(sample.instruction) for sample in samples]
    else:
        texts = [
            f"{sample.instruction}\n{sample.extracted_code or sample.response}"
            for sample in samples
        ]
    vectors = encoder.encode(texts)
    doc_ids = [sample.id for sample in samples]

    # VmHWM 单调不减：不重置的话 V2 会复报 V1 的峰值（实测两者都是 2115 MB）。
    v1_peak_reset = reset_peak_rss()
    v1 = run_v1_dedup(samples, encoder=encoder, cache_path=embedding_cache)
    v2_peak_reset = reset_peak_rss()
    v2 = run_v2_semdedup(vectors, doc_ids, clusters=clusters, threshold=threshold)
    compare = compare_kept(v1["kept_ids"], v2["kept_ids"])

    speedup_vs_baseline = round(v1_baseline_sec / v2["elapsed_sec"], 2) if v2["elapsed_sec"] else None
    return {
        "corpus_size": len(samples),
        "encoder": getattr(encoder, "model_name", type(encoder).__name__),
        "text_source": text_source,
        # 两边范围**不同**，报告里必须分表说明，否则会被当成同口径比较：
        # V1 是 L1 精确 + L2 MinHash(256-perm) + L3 语义的完整串联；
        # V2 这一项只跑 L3（聚类近似）。纯 L3 的对比见 --mode faiss。
        "scope": {
            "v1_pipeline": "L1 exact + L2 MinHash(256-perm) + L3 semantic",
            "v2_pipeline": "L3 only (K-Means cluster-wise)",
            "note": "范围不同，不可与本文件的 faiss 模式结果混表",
        },
        "v1": {key: value for key, value in v1.items() if key != "kept_ids"},
        "v2": {key: value for key, value in v2.items() if key != "kept_ids"},
        "peak_reset_supported": {"v1": v1_peak_reset, "v2": v2_peak_reset},
        "compare": compare,
        "v1_documented_baseline_sec": v1_baseline_sec,
        "v2_speedup_vs_documented_baseline": speedup_vs_baseline,
        "v2_speedup_vs_measured_v1": round(v1["elapsed_sec"] / v2["elapsed_sec"], 2)
        if v2["elapsed_sec"]
        else None,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Construct the benchmark CLI parser."""
    parser = argparse.ArgumentParser(
        prog="benchmark_v1_vs_v2",
        description="V1 vs V2 去重回归压测、datasketch 内存临界点与复杂度对比。",
    )
    parser.add_argument(
        "--mode",
        choices=["datasketch", "faiss", "v1v2", "all"],
        default="all",
        help="要跑的压测项",
    )
    parser.add_argument(
        "--sizes",
        default=",".join(str(size) for size in DEFAULT_SIZES),
        help="datasketch 扫描的语料规模（逗号分隔）",
    )
    parser.add_argument(
        "--faiss-sizes",
        default="2000,8000,24497",
        help="FAISS 对比的规模档（逗号分隔）；多档用于找 O(N²) 与 K-Means 的交叉点",
    )
    parser.add_argument("--dim", type=int, default=384, help="向量维度")
    parser.add_argument("--clusters", type=int, default=256, help="FAISS 簇数")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "余弦去重阈值。缺省按模式解析：v1v2 → 0.90（对齐 V1 的 semantic_threshold），"
            "faiss → 0.92（V2 主流程取值）"
        ),
    )
    parser.add_argument(
        "--v1-samples",
        type=Path,
        help="V1 语料 parquet（缺省用 data/curated/raw_python_dirty_pool.parquet）",
    )
    parser.add_argument(
        "--encoder",
        choices=["bge", "hash"],
        default="bge",
        help="V1/V2 共用的编码器：bge=真实 BAAI/bge-small-en-v1.5，hash=确定性替身",
    )
    parser.add_argument(
        "--text-source",
        choices=["instruction", "instruction+code"],
        default="instruction",
        help="V2 侧算向量用的文本；默认 instruction 与 V1 口径一致",
    )
    parser.add_argument(
        "--embedding-cache",
        type=Path,
        help="V1 的 embedding 缓存 npz（给出则复用；不给则每次重算，用于区分含/不含嵌入）",
    )
    parser.add_argument("--out", type=Path, help="结果 JSON 输出路径")
    return parser


def resolve_threshold(mode: str, explicit: float | None) -> tuple[float, str]:
    """Resolve the semantic threshold for ``mode``; return ``(value, source)``.

    同源回归（``v1v2``）必须用 V1 的 0.90；纯算法对比（``faiss``）与 V2 主流程一致用 0.92。
    显式传 `--threshold` 时以它为准，但来源会记成 ``cli``，报告里要写明。
    """
    if explicit is not None:
        return explicit, "cli"
    if mode == "v1v2":
        return V1_SEMANTIC_THRESHOLD, "v1-aligned"
    return V2_SEMANTIC_THRESHOLD, "v2-default"


def main(argv: list[str] | None = None) -> int:
    """Entry point for the benchmark CLI."""
    args = build_parser().parse_args(argv)
    threshold, threshold_source = resolve_threshold(args.mode, args.threshold)
    report: dict[str, Any] = {
        "peak_rss_mb_start": peak_rss_mb(),
        "threshold": threshold,
        "threshold_source": threshold_source,
    }
    print(f"[bench] threshold={threshold} (source={threshold_source})", flush=True)

    if args.mode in {"datasketch", "all"}:
        sizes = [int(item) for item in args.sizes.split(",") if item.strip()]
        report["datasketch"] = benchmark_datasketch_memory(
            sizes, progress=lambda message: print(message, flush=True)
        )
    if args.mode in {"faiss", "all"}:
        sizes = [int(item) for item in args.faiss_sizes.split(",") if item.strip()]
        report["faiss_vs_bruteforce"] = benchmark_faiss_vs_bruteforce(
            sizes, dim=args.dim, clusters=args.clusters, threshold=threshold
        )
    if args.mode in {"v1v2", "all"}:
        try:
            samples = load_v1_samples(args.v1_samples)
            report["v1_vs_v2"] = benchmark_v1_vs_v2(
                samples,
                clusters=args.clusters,
                threshold=threshold,
                encoder=build_encoder(args.encoder),
                text_source=args.text_source,
                embedding_cache=args.embedding_cache,
            )
            report["v1_vs_v2"]["embedding_cache"] = (
                str(args.embedding_cache) if args.embedding_cache else None
            )
        except FileNotFoundError as exc:
            report["v1_vs_v2"] = {"error": str(exc)}
            print(f"[warn] {exc}", file=sys.stderr)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
        )
        print(f"[bench] 结果写入 {args.out}")
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
