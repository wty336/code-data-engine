from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.common.schemas import CodeSample
from src.curation.dedup import TextEncoder


@dataclass
class BenchmarkProblem:
    task_id: str
    benchmark: str
    entry_point: str
    prompt: str


@dataclass
class DecontamConfig:
    ngram_n: int = 10
    semantic_threshold: float = 0.85
    sensitivity_thresholds: list[float] = field(default_factory=lambda: [0.75, 0.80, 0.85, 0.90])
    top_k_audit: int = 15


@dataclass
class DecontamResult:
    kept: list[CodeSample]
    contaminated: list[dict[str, Any]]
    top_audit_rows: list[dict[str, Any]]
    sensitivity_table: list[dict[str, Any]]
    stats: dict[str, Any]


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_evalplus_benchmarks() -> list[BenchmarkProblem]:
    """Load ONLY HumanEval+ (164) and MBPP+ (378). LiveCodeBench holdout is intentionally excluded."""
    from datasets import load_dataset

    problems: list[BenchmarkProblem] = []
    for row in load_dataset("evalplus/humanevalplus", split="test"):
        problems.append(BenchmarkProblem(str(row["task_id"]), "humaneval_plus", str(row["entry_point"]), str(row["prompt"])))
    for row in load_dataset("evalplus/mbppplus", split="test"):
        problems.append(BenchmarkProblem(str(row["task_id"]), "mbpp_plus", str(row.get("entry_point", "")), str(row["prompt"])))
    return problems


def run_dual_decontamination(
    samples: list[CodeSample],
    benchmarks: list[BenchmarkProblem],
    config: DecontamConfig,
    encoder: TextEncoder,
    sample_embeddings: dict[str, np.ndarray] | None = None,
) -> DecontamResult:
    if not samples or not benchmarks:
        empty_sens = [{"threshold": thr, "semantic_hits": 0, "hit_rate": 0.0} for thr in config.sensitivity_thresholds]
        return DecontamResult(
            kept=list(samples),
            contaminated=[],
            top_audit_rows=[],
            sensitivity_table=empty_sens,
            stats={
                "input_count": len(samples),
                "benchmark_count": len(benchmarks),
                "ngram_hits": 0,
                "semantic_only_hits": 0,
                "total_contaminated": 0,
                "kept_count": len(samples),
            },
        )

    ngram_index: dict[tuple[str, ...], str] = {}
    for bp in benchmarks:
        for ng in _word_ngrams(bp.prompt, config.ngram_n):
            ngram_index.setdefault(ng, bp.task_id)

    bench_vecs = encoder.encode([bp.prompt for bp in benchmarks])
    bench_vecs = bench_vecs / np.clip(np.linalg.norm(bench_vecs, axis=1, keepdims=True), 1e-8, None)

    if sample_embeddings is not None:
        sample_vecs = np.vstack([sample_embeddings[s.id] for s in samples]).astype(np.float32)
    else:
        sample_vecs = encoder.encode([s.instruction for s in samples])
    sample_vecs = sample_vecs / np.clip(np.linalg.norm(sample_vecs, axis=1, keepdims=True), 1e-8, None)

    sim_matrix = sample_vecs @ bench_vecs.T
    all_max_sims: list[float] = []

    kept, contaminated, audit_candidates = [], [], []
    ngram_hits, semantic_only_hits = 0, 0

    for idx, s in enumerate(samples):
        matched_ngram_task = next(
            (ngram_index[ng] for ng in _word_ngrams(f"{s.instruction}\n{s.extracted_code}", config.ngram_n) if ng in ngram_index),
            None,
        )
        best_b_idx = int(np.argmax(sim_matrix[idx]))
        max_sim = float(sim_matrix[idx, best_b_idx])
        all_max_sims.append(max_sim)
        s.meta["decontam_max_sim"] = round(max_sim, 4)

        is_ngram = matched_ngram_task is not None
        is_sem = max_sim >= config.semantic_threshold
        row_info = {
            "sample_id": s.id,
            "source": s.source,
            "matched_task": matched_ngram_task or benchmarks[best_b_idx].task_id,
            "ngram_hit": is_ngram,
            "max_cosine": round(max_sim, 4),
            "dropped": is_ngram or is_sem,
            "instruction_preview": s.instruction[:140],
        }
        audit_candidates.append(row_info)

        if is_ngram:
            ngram_hits += 1
            contaminated.append(row_info)
        elif is_sem:
            semantic_only_hits += 1
            contaminated.append(row_info)
        else:
            kept.append(s)

    arr_sims = np.asarray(all_max_sims, dtype=np.float32)
    sensitivity_table = [
        {"threshold": thr, "semantic_hits": int(np.sum(arr_sims >= thr)), "hit_rate": round(float(np.mean(arr_sims >= thr)), 4)}
        for thr in config.sensitivity_thresholds
    ]

    audit_candidates.sort(key=lambda r: (r["ngram_hit"], r["max_cosine"]), reverse=True)
    stats = {
        "input_count": len(samples),
        "benchmark_count": len(benchmarks),
        "ngram_hits": ngram_hits,
        "semantic_only_hits": semantic_only_hits,
        "total_contaminated": len(contaminated),
        "kept_count": len(kept),
    }
    return DecontamResult(
        kept=kept,
        contaminated=contaminated,
        top_audit_rows=audit_candidates[: config.top_k_audit],
        sensitivity_table=sensitivity_table,
        stats=stats,
    )
