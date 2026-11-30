from __future__ import annotations

from src.evaluation.onpolicy_builder import (
    OnPolicyConfig,
    build_dpo_and_grpo_datasets,
)


def _rl_problem(idx: int) -> dict:
    return {
        "slot_id": f"rl_{idx:04d}",
        "difficulty": "hard",
        "problem_statement": f"Implement `fn_{idx}(x: int) -> int` returning `x + {idx}`.",
        "entry_point": f"fn_{idx}",
        "unit_tests": f"assert fn_{idx}(0) == {idx}\nassert fn_{idx}(5) == {5 + idx}",
    }


def _good(idx: int, pad: str = "") -> str:
    return f"Return x plus offset.{pad}\n```python\ndef fn_{idx}(x: int) -> int:\n    return x + {idx}\n```"


def _bad(idx: int, pad: str = "") -> str:
    return f"Return x minus offset.{pad}\n```python\ndef fn_{idx}(x: int) -> int:\n    return x - {idx + 1}\n```"


def test_onpolicy_builder_buckets_pass8_and_enforces_25pct_length_match() -> None:
    problems = [_rl_problem(i) for i in range(4)]
    # rl_0000: 0/8 (all fail -> excluded from both DPO and GRPO filtered)
    # rl_0001: 4/8 with close lengths -> kept in both DPO and GRPO filtered
    # rl_0002: 7/8 with huge length mismatch -> excluded from DPO (length > 25%) and excluded from GRPO filtered (7/8 > 6/8)
    # rl_0003: 8/8 (all pass -> excluded from both)
    samples_by_id = {
        "rl_0000": [_bad(0) for _ in range(8)],
        "rl_0001": [_good(1) for _ in range(4)] + [_bad(1) for _ in range(4)],
        "rl_0002": [_good(2, pad=" " + "detail " * 80) for _ in range(7)] + [_bad(2)],
        "rl_0003": [_good(3) for _ in range(8)],
    }

    res = build_dpo_and_grpo_datasets(
        rl_records=problems,
        candidates_by_slot=samples_by_id,
        system_prompt="You are a helpful assistant.",
        config=OnPolicyConfig(sandbox_timeout_sec=1.0, sandbox_max_workers=2),
    )

    assert res.stats["pass_histogram"][0] == 1
    assert res.stats["pass_histogram"][4] == 1
    assert res.stats["pass_histogram"][7] == 1
    assert res.stats["pass_histogram"][8] == 1

    assert [r["slot_id"] for r in res.dpo_rows] == ["rl_0001"]
    assert res.stats["dpo_dropped_length_mismatch"] == 1
    assert [r["slot_id"] for r in res.grpo_filtered_rows] == ["rl_0001"]
    assert len(res.grpo_random_rows) == 1
    assert set(res.dpo_rows[0].keys()) >= {"slot_id", "conversations", "chosen", "rejected"}
