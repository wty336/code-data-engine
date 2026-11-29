from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.common.io import load_embeddings_npz, read_parquet, save_embeddings_npz
from src.common.schemas import CodeSample, SynthesisRecord
from src.curation.decontamination import (
    BenchmarkProblem,
    DecontamConfig,
    run_dual_decontamination,
)
from src.curation.dedup import TextEncoder, mean_nearest_neighbor_distance


@dataclass
class PostprocessConfig:
    internal_semantic_threshold: float = 0.90
    cross_pool_semantic_threshold: float = 0.90
    decontam_ngram_n: int = 10
    decontam_semantic_threshold: float = 0.85
    sft_split_size: int = 1000
    seed: int = 42


@dataclass
class PostprocessResult:
    kept: list[SynthesisRecord]
    sft_records: list[SynthesisRecord]
    rl_records: list[SynthesisRecord]
    embeddings: dict[str, np.ndarray]
    stats: dict[str, Any]


def encode_synthesis_records_with_cache(
    records: list[SynthesisRecord],
    encoder: TextEncoder,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    cached = load_embeddings_npz(cache_path) if cache_path else {}
    missing = [r for r in records if r.slot_id not in cached]
    if missing:
        vecs = encoder.encode([r.problem_statement for r in missing])
        vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8, None)
        for r, v in zip(missing, vecs):
            cached[r.slot_id] = v.astype(np.float32)
        if cache_path:
            save_embeddings_npz(cache_path, cached)
    return {r.slot_id: cached[r.slot_id] for r in records}


def load_stage1_clean_embeddings(clean_pool_path: Path, emb_cache_path: Path) -> dict[str, np.ndarray]:
    """Load Stage 1 embeddings filtered strictly to IDs present in real_clean_pool.parquet."""
    if not clean_pool_path.exists() or not emb_cache_path.exists():
        return {}
    clean_ids = {str(r["id"]) for r in read_parquet(clean_pool_path) if "id" in r}
    all_embs = load_embeddings_npz(emb_cache_path)
    return {sid: vec for sid, vec in all_embs.items() if sid in clean_ids}


def compute_matched_pre_dedup_diversity(
    simula_vecs: np.ndarray,
    naive_vecs: np.ndarray,
    seed: int = 42,
) -> tuple[int, float, float]:
    """Compare pre-dedup semantic diversity at matched sample count N = min(len(simula), len(naive))."""
    n = min(len(simula_vecs), len(naive_vecs))
    if n < 2:
        return n, 0.0, 0.0
    rng = np.random.default_rng(seed)
    sim_sub = simula_vecs[rng.choice(len(simula_vecs), size=n, replace=False)] if len(simula_vecs) > n else simula_vecs
    naive_sub = naive_vecs[rng.choice(len(naive_vecs), size=n, replace=False)] if len(naive_vecs) > n else naive_vecs
    return n, round(mean_nearest_neighbor_distance(sim_sub), 4), round(mean_nearest_neighbor_distance(naive_sub), 4)


def split_disjoint_sft_rl(
    records: list[SynthesisRecord],
    sft_size: int,
    seed: int = 42,
) -> tuple[list[SynthesisRecord], list[SynthesisRecord]]:
    """Stratified disjoint split by difficulty so verifiable_sft and verifiable_rl_pool share zero problems."""
    if not records or sft_size <= 0:
        return [], list(records)
    if sft_size >= len(records):
        return list(records), []

    rng = random.Random(seed)
    by_diff: dict[str, list[SynthesisRecord]] = defaultdict(list)
    for r in records:
        by_diff[r.difficulty].append(r)

    total = len(records)
    sft: list[SynthesisRecord] = []
    remaining: list[SynthesisRecord] = []
    for diff in sorted(by_diff):
        group = list(by_diff[diff])
        rng.shuffle(group)
        quota = max(1, round(sft_size * (len(group) / total)))
        quota = min(quota, len(group))
        sft.extend(group[:quota])
        remaining.extend(group[quota:])

    if len(sft) > sft_size:
        rng.shuffle(sft)
        overflow = sft[sft_size:]
        sft = sft[:sft_size]
        remaining.extend(overflow)
    elif len(sft) < sft_size:
        rng.shuffle(remaining)
        need = sft_size - len(sft)
        sft.extend(remaining[:need])
        remaining = remaining[need:]

    sft_ids = {r.slot_id for r in sft}
    rl_ids = {r.slot_id for r in remaining}
    if not sft_ids.isdisjoint(rl_ids):
        raise RuntimeError("Disjoint SFT/RL split invariant violated")
    return sft, remaining


def run_synthesis_postprocess(
    records: list[SynthesisRecord],
    stage1_embeddings: dict[str, np.ndarray],
    benchmarks: list[BenchmarkProblem],
    encoder: TextEncoder,
    config: PostprocessConfig,
    embedding_cache_path: Path | None = None,
) -> PostprocessResult:
    if not records:
        return PostprocessResult(
            kept=[],
            sft_records=[],
            rl_records=[],
            embeddings={},
            stats={
                "input_count": 0,
                "internal_dedup_dropped": 0,
                "cross_pool_dropped": 0,
                "decontam_dropped": 0,
                "kept_count": 0,
                "sft_count": 0,
                "rl_count": 0,
                "diversity_after_postprocess": 0.0,
            },
        )

    emb_map = encode_synthesis_records_with_cache(records, encoder=encoder, cache_path=embedding_cache_path)
    vecs = np.vstack([emb_map[r.slot_id] for r in records]).astype(np.float32)

    # 1. Internal semantic dedup
    kept_idx: list[int] = []
    kept_mat = np.empty_like(vecs)
    n_kept = 0
    for idx in range(len(records)):
        v = vecs[idx]
        if n_kept > 0 and float(np.max(kept_mat[:n_kept] @ v)) >= config.internal_semantic_threshold:
            continue
        kept_idx.append(idx)
        kept_mat[n_kept] = v
        n_kept += 1
    internal_kept = [records[i] for i in kept_idx]
    internal_dropped = len(records) - len(internal_kept)

    # 2. Cross-pool semantic dedup against Stage 1 real_clean_pool embeddings
    cross_kept: list[SynthesisRecord] = []
    if stage1_embeddings and internal_kept:
        s1_mat = np.vstack(list(stage1_embeddings.values())).astype(np.float32)
        s1_mat = s1_mat / np.clip(np.linalg.norm(s1_mat, axis=1, keepdims=True), 1e-8, None)
        synth_mat = np.vstack([emb_map[r.slot_id] for r in internal_kept]).astype(np.float32)
        batch = 512
        for start in range(0, len(internal_kept), batch):
            sub = synth_mat[start : start + batch]
            max_sims = np.max(sub @ s1_mat.T, axis=1)
            for offset, sim in enumerate(max_sims):
                if float(sim) < config.cross_pool_semantic_threshold:
                    cross_kept.append(internal_kept[start + offset])
    else:
        cross_kept = list(internal_kept)
    cross_dropped = len(internal_kept) - len(cross_kept)

    # 3. EvalPlus dual-mode decontamination (LiveCodeBench intentionally untouched)
    proxy_samples = [
        CodeSample(
            id=r.slot_id,
            source=r.mode,
            instruction=r.problem_statement,
            response=r.reference_response or r.reference_solution,
            extracted_code=r.reference_solution,
        )
        for r in cross_kept
    ]
    decontam_res = run_dual_decontamination(
        samples=proxy_samples,
        benchmarks=benchmarks,
        config=DecontamConfig(ngram_n=config.decontam_ngram_n, semantic_threshold=config.decontam_semantic_threshold),
        encoder=encoder,
        sample_embeddings={r.slot_id: emb_map[r.slot_id] for r in cross_kept},
    )
    kept_id_set = {s.id for s in decontam_res.kept}
    final_kept = [r for r in cross_kept if r.slot_id in kept_id_set]
    decontam_dropped = len(cross_kept) - len(final_kept)

    final_embs = {r.slot_id: emb_map[r.slot_id] for r in final_kept}
    final_div = mean_nearest_neighbor_distance(np.vstack([final_embs[r.slot_id] for r in final_kept])) if len(final_kept) >= 2 else 0.0

    # 4. Strict disjoint stratified split into verifiable_sft and verifiable_rl_pool
    sft_records, rl_records = split_disjoint_sft_rl(final_kept, sft_size=config.sft_split_size, seed=config.seed)

    stats = {
        "input_count": len(records),
        "internal_dedup_dropped": internal_dropped,
        "cross_pool_dropped": cross_dropped,
        "decontam_dropped": decontam_dropped,
        "decontam_ngram_hits": decontam_res.stats["ngram_hits"],
        "decontam_semantic_hits": decontam_res.stats["semantic_only_hits"],
        "kept_count": len(final_kept),
        "sft_count": len(sft_records),
        "rl_count": len(rl_records),
        "diversity_after_postprocess": round(final_div, 4),
    }
    return PostprocessResult(kept=final_kept, sft_records=sft_records, rl_records=rl_records, embeddings=final_embs, stats=stats)
