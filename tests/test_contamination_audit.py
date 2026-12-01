from __future__ import annotations

from pathlib import Path

from src.evaluation.contamination_audit import (
    EvalPlusBenchmarkItem,
    audit_arm_10gram_contamination,
    write_contamination_audit_report,
)


def test_contamination_audit_buckets_determinism_and_matched_ngram(tmp_path: Path) -> None:
    b_a = EvalPlusBenchmarkItem(
        task_id="HumanEval/10",
        benchmark="humaneval_plus",
        prompt="Return the unique sorted list of positive integers from the input array.",
        canonical_solution="def unique_pos(arr):\n    return sorted({x for x in arr if x > 0})",
    )
    b_b = EvalPlusBenchmarkItem(
        task_id="HumanEval/99",
        benchmark="humaneval_plus",
        prompt="Return the unique sorted list of positive integers from the input array.",
        canonical_solution=(
            "def solve(nums):\n"
            "    total = 0\n"
            "    for idx, val in enumerate(nums):\n"
            "        if val > 0 and idx % 2 == 0:\n"
            "            total += val * val\n"
            "        elif val < 0 and idx % 3 == 1:\n"
            "            total -= val\n"
            "    return total\n"
        ),
    )
    b_c = EvalPlusBenchmarkItem(
        task_id="MBPP/5",
        benchmark="mbpp_plus",
        prompt="Compute the running prefix product modulo seven for a non empty list of integers.",
        canonical_solution="def prod_mod(xs):\n    res = 1\n    for x in xs:\n        res = (res * x) % 7\n    return res\n",
    )
    rows = [
        {
            "sample_id": "hit_short_10_14",
            "origin": "raw_dirty_python",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Please return the unique sorted list of positive integers from the input array."},
                {"from": "gpt", "value": "def f(a): return sorted(set(a))"},
            ],
        },
        {
            "sample_id": "hit_mid_15_24",
            "origin": "raw_dirty_python",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Prefix product task"},
                {"from": "gpt", "value": "def prod_mod(xs):\n    res = 1\n    for x in xs:\n        res = (res * x) % 7\n    return res\n"},
            ],
        },
        {
            "sample_id": "hit_long_ge_25",
            "origin": "raw_dirty_python",
            "conversations": [
                {"from": "system", "value": "sys"},
                {"from": "human", "value": "Rewritten problem description with completely different wording."},
                {
                    "from": "gpt",
                    "value": (
                        "def solve(nums):\n"
                        "    total = 0\n"
                        "    for idx, val in enumerate(nums):\n"
                        "        if val > 0 and idx % 2 == 0:\n"
                        "            total += val * val\n"
                        "        elif val < 0 and idx % 3 == 1:\n"
                        "            total -= val\n"
                        "    return total\n"
                    ),
                },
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

    res1 = audit_arm_10gram_contamination("exp1_dirty_8k", rows, [b_b, b_c, b_a], ngram_n=10, max_examples=5)
    res2 = audit_arm_10gram_contamination("exp1_dirty_8k", rows, [b_a, b_b, b_c], ngram_n=10, max_examples=5)
    assert res1 == res2  # Independent of benchmark input order or set hashing
    assert res1["total_rows"] == 4
    assert res1["prompt_10gram_hits"] == 1
    assert res1["solution_10gram_hits"] == 2
    assert res1["any_10gram_hits"] == 3
    assert res1["bucket_10_14"] == 1
    assert res1["bucket_15_24"] == 1
    assert res1["bucket_ge_25"] == 1
    assert res1["max_shared_run"] >= 25
    # Deterministic tie-breaker picks HumanEval/10 over HumanEval/99 for identical prompt match
    assert res1["examples"][0]["sample_id"] == "hit_long_ge_25"
    assert res1["examples"][1]["sample_id"] == "hit_mid_15_24"
    assert res1["examples"][2]["prompt_hit"] == "HumanEval/10"
    assert "unique sorted list" in res1["examples"][2]["matched_ngram"]

    out = write_contamination_audit_report(tmp_path / "audit.md", [res1], benchmarks=[b_a, b_b, b_c], ngram_n=10, max_examples=5)
    txt = out.read_text(encoding="utf-8")
    assert "`humaneval_plus` (2)" in txt
    assert "`mbpp_plus` (1)" in txt
    assert "最多展示前 5 条" in txt
    assert "ngram=" in txt
