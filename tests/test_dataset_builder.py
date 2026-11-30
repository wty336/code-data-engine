from __future__ import annotations

import json
from pathlib import Path

from src.common.io import save_parquet, write_jsonl
from src.formatting.dataset_builder import (
    ArmBuildConfig,
    build_all_sft_arms,
    estimate_unified_max_steps,
)
from src.formatting.general_mix import GeneralSample


def _make_code_rows(prefix: str, count: int) -> list[dict]:
    return [
        {
            "id": f"{prefix}_{i:04d}",
            "source": "evol_instruct_code" if i % 2 == 0 else "magicoder_oss",
            "instruction": f"Write a Python function f_{i}(x) that returns x + {i}.",
            "response": f"Here is the function:\n```python\ndef f_{i}(x):\n    return x + {i}\n```",
            "extracted_code": f"def f_{i}(x):\n    return x + {i}",
            "prompt_tokens": 20,
            "response_tokens": 30,
            "quality_score": 4.0,
            "meta": {},
        }
        for i in range(count)
    ]


def _make_synth_rows(count: int) -> list[dict]:
    return [
        {
            "slot_id": f"synth_{i:05d}",
            "mode": "simula_xcoder",
            "taxonomy_path": "algorithms/dp",
            "difficulty": "hard",
            "problem_statement": f"Implement `solve_{i}(n: int) -> int` returning n * 2 + {i}.",
            "entry_point": f"solve_{i}",
            "reference_response": f"Compute result directly.\n```python\ndef solve_{i}(n: int) -> int:\n    return n * 2 + {i}\n```",
            "reference_solution": f"def solve_{i}(n: int) -> int:\n    return n * 2 + {i}",
            "unit_tests": f"assert solve_{i}(1) == {2 + i}",
        }
        for i in range(count)
    ]


def test_build_all_sft_arms_strict_causal_composition_and_dataset_info(tmp_path: Path) -> None:
    d8k = tmp_path / "dirty_8k.jsonl"
    d2k = tmp_path / "dirty_2k.jsonl"
    clean_pq = tmp_path / "clean.parquet"
    synth_sft = tmp_path / "verifiable_sft.jsonl"
    out_dir = tmp_path / "formatted"

    write_jsonl(d8k, _make_code_rows("d8k", 40))
    write_jsonl(d2k, _make_code_rows("d2k", 20))
    save_parquet(clean_pq, _make_code_rows("clean", 30))
    write_jsonl(synth_sft, _make_synth_rows(10))
    general = [
        GeneralSample(
            id=f"gen_{i:03d}",
            source="tulu3",
            instruction=f"Share two study habits for topic {i}.",
            response=f"Use active recall and spaced repetition when reviewing topic {i}.",
        )
        for i in range(5)
    ]

    cfg = ArmBuildConfig(
        exp1_dirty_8k_path=d8k,
        exp1_prime_dirty_2k_path=d2k,
        real_clean_pool_path=clean_pq,
        verifiable_sft_path=synth_sft,
        output_dir=out_dir,
        system_prompt="You are a helpful assistant.",
        exp1_code_size=40,
        exp1_prime_code_size=20,
        exp2a_clean_code_size=20,
        exp2b_real_code_size=10,
        exp2b_synth_code_size=10,
        cutoff_len=2048,
        effective_batch_size=16,
        target_epochs_for_budget=3.0,
        seed=42,
    )
    summary = build_all_sft_arms(cfg=cfg, general_samples=general, token_counter=None)

    assert summary["arms"]["exp1_dirty_8k"]["count"] == 40
    assert summary["arms"]["exp1_prime_dirty_2k"]["count"] == 25
    assert summary["arms"]["exp2a_clean_2k"]["count"] == 25
    assert summary["arms"]["exp2b_mix_2k"]["count"] == 25

    # Verify Exp 2b real subset is strictly contained inside Exp 2a real set, and general 5 are identical across 1'/2a/2b
    exp2a_rows = [json.loads(line) for line in (out_dir / "exp2a_clean_2k.jsonl").read_text(encoding="utf-8").splitlines()]
    exp2b_rows = [json.loads(line) for line in (out_dir / "exp2b_mix_2k.jsonl").read_text(encoding="utf-8").splitlines()]
    exp1p_rows = [json.loads(line) for line in (out_dir / "exp1_prime_dirty_2k.jsonl").read_text(encoding="utf-8").splitlines()]

    exp2a_real_ids = {r["sample_id"] for r in exp2a_rows if r["origin"] == "real_clean"}
    exp2b_real_ids = {r["sample_id"] for r in exp2b_rows if r["origin"] == "real_clean"}
    exp2b_synth_ids = {r["sample_id"] for r in exp2b_rows if r["origin"] == "verifiable_sft"}
    assert len(exp2b_real_ids) == 10
    assert exp2b_real_ids.issubset(exp2a_real_ids)
    assert len(exp2b_synth_ids) == 10

    gen_1p = {r["sample_id"] for r in exp1p_rows if r["origin"] == "general_mix"}
    gen_2a = {r["sample_id"] for r in exp2a_rows if r["origin"] == "general_mix"}
    gen_2b = {r["sample_id"] for r in exp2b_rows if r["origin"] == "general_mix"}
    assert gen_1p == gen_2a == gen_2b
    assert len(gen_2a) == 5

    # Verify ShareGPT conversations format and dataset_info.json
    sample_conv = exp2b_rows[0]["conversations"]
    assert [m["from"] for m in sample_conv] == ["system", "human", "gpt"]
    ds_info = json.loads((out_dir / "dataset_info.json").read_text(encoding="utf-8"))
    for key in ("exp1_dirty_8k", "exp1_prime_dirty_2k", "exp2a_clean_2k", "exp2b_mix_2k", "exp3a_onpolicy_dpo"):
        assert key in ds_info

    steps = estimate_unified_max_steps(
        arm_total_tokens={"exp1_prime_dirty_2k": 1_000_000, "exp2a_clean_2k": 1_200_000, "exp2b_mix_2k": 1_100_000},
        cutoff_len=2048,
        effective_batch_size=16,
        target_epochs=3.0,
    )
    assert steps >= 100
