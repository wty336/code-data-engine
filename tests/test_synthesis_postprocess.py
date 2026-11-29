from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.io import save_embeddings_npz, save_parquet
from src.common.schemas import SynthesisRecord
from src.curation.decontamination import BenchmarkProblem
from src.synthesis.postprocess import (
    PostprocessConfig,
    compute_matched_pre_dedup_diversity,
    load_stage1_clean_embeddings,
    run_synthesis_postprocess,
    split_disjoint_sft_rl,
)


class ExactSynthEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            v = np.zeros(12, dtype=np.float32)
            tl = t.lower()
            if "two numbers closer" in tl:
                v[0] = 1.0
            elif "stage1 overlap" in tl:
                v[1] = 1.0
            elif "internal dup" in tl:
                v[2] = 1.0
            elif tl.startswith("unique_task_"):
                k = int(tl.split("_")[-1])
                v[3 + k] = 1.0
            else:
                v[11] = 1.0
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


def _rec(slot_id: str, stmt: str, difficulty: str = "medium") -> SynthesisRecord:
    return SynthesisRecord(
        slot_id=slot_id,
        difficulty=difficulty,
        problem_statement=stmt,
        entry_point="solve",
        reference_response="Explain.\n```python\ndef solve(x): return x\n```",
        reference_solution="def solve(x): return x",
        unit_tests="assert solve(1) == 1",
    )


def test_postprocess_dedups_internally_cross_pool_decontams_and_splits_disjoint(tmp_path: Path) -> None:
    benchmarks = [
        BenchmarkProblem(
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            entry_point="has_close_elements",
            prompt="Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]

    records = [
        _rec("r_dup_a", "internal dup problem variant A", "medium"),
        _rec("r_dup_b", "internal dup problem variant B", "medium"),
        _rec("r_cross", "stage1 overlap task description", "hard"),
        _rec("r_leak", "Check if in given list of numbers, are any two numbers closer to each other than given threshold.", "hard"),
    ]
    for i in range(6):
        records.append(_rec(f"r_clean_{i}", f"unique_task_{i}", "easy" if i == 0 else ("medium" if i < 4 else "hard")))

    stage1_embs_12 = {"s1_001": np.asarray([0.0, 1.0] + [0.0] * 10, dtype=np.float32)}
    cfg = PostprocessConfig(sft_split_size=3, seed=42)
    res = run_synthesis_postprocess(
        records=records,
        stage1_embeddings=stage1_embs_12,
        benchmarks=benchmarks,
        encoder=ExactSynthEncoder(),
        config=cfg,
        embedding_cache_path=tmp_path / "synth_embs.npz",
    )
    assert res.stats["internal_dedup_dropped"] == 1
    assert res.stats["cross_pool_dropped"] == 1
    assert res.stats["decontam_dropped"] == 1
    assert len(res.kept) == 7

    sft_ids = {r.slot_id for r in res.sft_records}
    rl_ids = {r.slot_id for r in res.rl_records}
    assert len(sft_ids) == 3
    assert len(rl_ids) == 4
    assert sft_ids.isdisjoint(rl_ids)


def test_split_disjoint_sft_rl_stratifies_by_difficulty() -> None:
    pool = (
        [_rec(f"e_{i}", f"e{i}", "easy") for i in range(10)]
        + [_rec(f"m_{i}", f"m{i}", "medium") for i in range(45)]
        + [_rec(f"h_{i}", f"h{i}", "hard") for i in range(45)]
    )
    sft, rl = split_disjoint_sft_rl(pool, sft_size=40, seed=42)
    assert len(sft) == 40 and len(rl) == 60
    assert {r.slot_id for r in sft}.isdisjoint({r.slot_id for r in rl})
    assert sum(1 for r in sft if r.difficulty == "easy") >= 3
    assert sum(1 for r in sft if r.difficulty == "hard") >= 15


def test_load_stage1_clean_embeddings_filters_dropped_ids_and_matched_diversity(tmp_path: Path) -> None:
    clean_pq = tmp_path / "real_clean_pool.parquet"
    emb_npz = tmp_path / "embeddings.npz"
    save_parquet(clean_pq, [{"id": "clean_1", "source": "a", "instruction": "q", "response": "r"}])
    save_embeddings_npz(
        emb_npz,
        {
            "clean_1": np.asarray([1.0, 0.0], dtype=np.float32),
            "dropped_1": np.asarray([0.0, 1.0], dtype=np.float32),
        },
    )
    filtered = load_stage1_clean_embeddings(clean_pq, emb_npz)
    assert set(filtered.keys()) == {"clean_1"}

    sim_vecs = np.eye(6, dtype=np.float32)
    naive_vecs = np.vstack([np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)] * 3)
    matched_n, sim_div, naive_div = compute_matched_pre_dedup_diversity(sim_vecs, naive_vecs, seed=42)
    assert matched_n == 3
    assert sim_div > naive_div
