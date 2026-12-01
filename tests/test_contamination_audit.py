from __future__ import annotations

from pathlib import Path

from src.evaluation.contamination_audit import (
    EvalPlusBenchmarkItem,
    audit_arm_10gram_contamination,
    write_contamination_audit_report,
)


def test_contamination_audit_catches_prompt_and_solution_10grams(tmp_path: Path) -> None:
    benchmarks = [
        EvalPlusBenchmarkItem(
            task_id="HumanEval/99",
            benchmark="humaneval_plus",
            prompt="Return the unique sorted list of positive integers from the input array.",
            canonical_solution="def unique_pos(arr):\n    return sorted({x for x in arr if x > 0})",
        )
    ]
    rows = [
        {
            "sample_id": "hit_prompt",
            "origin": "raw_dirty_python",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Please return the unique sorted list of positive integers from the input array."},
                {"from": "gpt", "value": "def f(a): return sorted(set(a))"},
            ],
        },
        {
            "sample_id": "hit_solution",
            "origin": "raw_dirty_python",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Rewritten problem description with completely different wording."},
                {"from": "gpt", "value": "def unique_pos(arr):\n    return sorted({x for x in arr if x > 0})"},
            ],
        },
        {
            "sample_id": "clean_sample",
            "origin": "real_clean",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Write a function to multiply two numbers."},
                {"from": "gpt", "value": "def mul(a, b):\n    return a * b"},
            ],
        },
    ]

    res = audit_arm_10gram_contamination("exp1_dirty_8k", rows, benchmarks, ngram_n=10)
    assert res["total_rows"] == 3
    assert res["prompt_10gram_hits"] == 1
    assert res["solution_10gram_hits"] == 1
    assert res["any_10gram_hits"] == 2

    out = write_contamination_audit_report(tmp_path / "audit.md", [res], ngram_n=10)
    txt = out.read_text(encoding="utf-8")
    assert "exp1_dirty_8k" in txt
    assert "HumanEval/99" in txt
