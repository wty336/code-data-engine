from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.io import save_embeddings_npz, write_jsonl
from src.common.schemas import SynthesisRecord
from src.synthesis.wave_merger import merge_waves_and_export


def _mk_rec(slot_id: str, diff: str = "medium") -> SynthesisRecord:
    return SynthesisRecord(
        slot_id=slot_id,
        difficulty=diff,
        problem_statement=f"Problem {slot_id}",
        entry_point="f",
        reference_response="```python\ndef f(x): return x\n```",
        reference_solution="def f(x): return x",
        unit_tests="assert f(1) == 1",
        ast_audit={"passed": True, "assert_count": 5, "reasons": []},
        sandbox_round0={"passed": True, "error_type": None, "stderr": ""},
        quality_gate={"passed": True, "scores": {"clarity": 5, "test_rigor": 5, "efficiency": 5, "style": 5}, "total_score": 20},
    )


def test_merge_waves_dedups_globally_splits_disjoint_and_writes_report(tmp_path: Path) -> None:
    w1_dir = tmp_path / "w1"
    w2_dir = tmp_path / "w2"
    out_dir = tmp_path / "merged"

    w1_recs = [_mk_rec(f"synth_{i:05d}", "hard" if i % 2 == 0 else "medium") for i in range(4)]
    w2_recs = [_mk_rec(f"synth_w2_{i:05d}", "easy" if i == 0 else "hard") for i in range(5)]

    write_jsonl(w1_dir / "simula_kept_pool.jsonl", [r.model_dump() for r in w1_recs])
    write_jsonl(w1_dir / "simula_all_records.jsonl", [r.model_dump() for r in w1_recs])
    write_jsonl(w2_dir / "simula_kept_pool.jsonl", [r.model_dump() for r in w2_recs])
    write_jsonl(w2_dir / "simula_all_records.jsonl", [r.model_dump() for r in w2_recs])

    # Make synth_w2_00004 collide with synth_00000 (cos=1.0), all others orthogonal
    embs_w1 = {}
    for i, r in enumerate(w1_recs):
        v = np.zeros(10, dtype=np.float32)
        v[i] = 1.0
        embs_w1[r.slot_id] = v
    embs_w2 = {}
    for i, r in enumerate(w2_recs):
        v = np.zeros(10, dtype=np.float32)
        v[0 if i == 4 else (4 + i)] = 1.0
        embs_w2[r.slot_id] = v

    save_embeddings_npz(w1_dir / "synthesis_embeddings.npz", embs_w1)
    save_embeddings_npz(w2_dir / "synthesis_embeddings.npz", embs_w2)

    report_path = tmp_path / "reports" / "synthesis_ablation.md"
    summary = merge_waves_and_export(
        wave1_dir=w1_dir,
        wave2_dir=w2_dir,
        out_dir=out_dir,
        report_path=report_path,
        sft_size=4,
        min_kept=8,
        semantic_threshold=0.90,
        seed=42,
    )
    assert summary["cross_wave_dropped"] == 1
    assert summary["merged_kept"] == 8
    assert summary["sft_count"] == 4
    assert summary["rl_count"] == 4
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Simula Wave 1" in text and "Simula Wave 2" in text
