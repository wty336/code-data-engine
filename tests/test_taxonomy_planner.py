from __future__ import annotations

from collections import Counter

from src.synthesis.taxonomy_planner import (
    DOMAIN_CONTEXTS,
    TAXONOMY_TREE,
    TAXONOMY_TREE_V2,
    all_taxonomy_leaves,
    compute_recommended_slots,
    plan_naive_slots,
    plan_simula_slots,
)


def test_taxonomy_tree_has_3_domains_and_27_leaves() -> None:
    assert len(TAXONOMY_TREE) == 3
    leaves_v1 = all_taxonomy_leaves("v1")
    leaves_v2 = all_taxonomy_leaves("v2")
    assert len(leaves_v1) == 27 and len(set(leaves_v1)) == 27
    assert len(TAXONOMY_TREE_V2) == 3
    assert len(leaves_v2) == 27 and len(set(leaves_v2)) == 27
    assert set(leaves_v1).isdisjoint(set(leaves_v2))
    assert len(DOMAIN_CONTEXTS) == 18


def test_wave2_planner_injects_orthogonal_leaves_and_domain_contexts() -> None:
    slots = plan_simula_slots(num_slots=120, taxonomy_version="v2", id_prefix="synth_w2", seed=42)
    assert len(slots) == 120
    assert all(s.slot_id.startswith("synth_w2_") for s in slots)
    assert all(s.domain_context is not None for s in slots)
    assert len({s.taxonomy_path for s in slots}) == 27
    assert len({s.domain_context for s in slots}) == 18
    assert {s.taxonomy_path for s in slots}.isdisjoint(set(all_taxonomy_leaves("v1")))


def test_simula_planner_mix_ratio_difficulty_and_reproducibility() -> None:
    slots_a = plan_simula_slots(num_slots=200, mix_ratio=0.40, seed=42)
    slots_b = plan_simula_slots(num_slots=200, mix_ratio=0.40, seed=42)
    assert slots_a == slots_b
    assert len(slots_a) == 200
    assert len({s.slot_id for s in slots_a}) == 200

    mix_rate = sum(1 for s in slots_a if s.mix_tag is not None) / len(slots_a)
    assert 0.30 <= mix_rate <= 0.50

    diff_counts = Counter(s.difficulty for s in slots_a)
    assert 10 <= diff_counts["easy"] <= 35
    assert diff_counts["medium"] >= 70
    assert diff_counts["hard"] >= 70

    # All 27 leaves must be covered when num_slots >= 27
    covered_paths = {s.taxonomy_path for s in slots_a}
    assert len(covered_paths) == 27


def test_naive_slots_and_pilot_slot_calibration() -> None:
    naive = plan_naive_slots(num_slots=20, seed=42)
    assert len(naive) == 20
    assert all(s.mode == "naive_baseline" and s.mix_tag is None for s in naive)

    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.50) == 4400
    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.44) == 5000
    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.0) == 2200 * 10
