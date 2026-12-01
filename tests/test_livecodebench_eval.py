from __future__ import annotations

import json

from src.evaluation.livecodebench_eval import (
    evaluate_lcb_functional_problem,
    filter_lcb_functional_holdout,
)


def test_filter_lcb_functional_holdout_post_2024_06_leetcode_easy_medium() -> None:
    rows = [
        {
            "question_id": "lc_ok",
            "contest_date": "2024-07-15T00:00:00",
            "platform": "leetcode",
            "difficulty": "medium",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass\n",
            "question_content": "Return a + b.",
            "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
            "metadata": json.dumps({"func_name": "add"}),
        },
        {
            "question_id": "lc_old",
            "contest_date": "2024-05-01",
            "platform": "leetcode",
            "difficulty": "easy",
            "starter_code": "class Solution:\n    def f(self): pass",
        },
        {
            "question_id": "cf_stdin",
            "contest_date": "2024-08-01",
            "platform": "codeforces",
            "difficulty": "medium",
            "starter_code": "",
        },
        {
            "question_id": "lc_hard",
            "contest_date": "2024-08-01",
            "platform": "leetcode",
            "difficulty": "hard",
            "starter_code": "class Solution:\n    def f(self): pass",
        },
    ]
    kept = filter_lcb_functional_holdout(rows)
    assert [r["question_id"] for r in kept] == ["lc_ok"]


def test_evaluate_lcb_functional_problem_executes_solution_class_in_sandbox() -> None:
    prob = {
        "question_id": "lc_sum",
        "difficulty": "easy",
        "contest_date": "2024-07-01",
        "starter_code": "class Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        pass",
        "public_test_cases": json.dumps(
            [
                {"input": "2\n3", "output": "5", "testtype": "functional"},
                {"input": "-1\n4", "output": "3", "testtype": "functional"},
            ]
        ),
        "private_test_cases": "[]",
        "metadata": json.dumps({"func_name": "twoSumPair"}),
    }
    good_resp = "```python\nclass Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        return a + b\n```"
    bad_resp = "```python\nclass Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        return a - b\n```"
    hack_resp = "```python\nimport sys\nclass Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        return 0\nsys.exit(0)\n```"

    res_ok = evaluate_lcb_functional_problem(prob, good_resp, timeout_sec=1.0)
    res_bad = evaluate_lcb_functional_problem(prob, bad_resp, timeout_sec=1.0)
    res_hack = evaluate_lcb_functional_problem(prob, hack_resp, timeout_sec=1.0)
    assert res_ok["passed"] is True
    assert res_bad["passed"] is False
    assert res_bad["error_type"] == "AssertionError"
    assert res_hack["passed"] is False
    assert res_hack["error_type"] == "DangerousCodeError"


def test_evaluate_lcb_unjudgeable_problem_excluded_even_when_model_output_empty() -> None:
    design_prob = {
        "question_id": "lc_design",
        "difficulty": "medium",
        "contest_date": "2024-07-01",
        "starter_code": "class Solution:\n    def __init__(self, cap: int):\n        pass\n    def get(self, k: int) -> int:\n        pass",
        "public_test_cases": "[]",
    }
    bad_private = {
        "question_id": "lc_corrupt_private",
        "difficulty": "easy",
        "contest_date": "2024-07-01",
        "starter_code": "class Solution:\n    def solve(self, x: int) -> int:\n        pass",
        "public_test_cases": json.dumps([{"input": "1", "output": "2", "testtype": "functional"}]),
        "private_test_cases": "not-valid-base64-or-json",
        "metadata": json.dumps({"func_name": "solve"}),
    }
    res_design = evaluate_lcb_functional_problem(design_prob, "")
    res_private = evaluate_lcb_functional_problem(bad_private, "")
    assert res_design["judged"] is False and res_design["error_type"] == "DesignProblem"
    assert res_private["judged"] is False and res_private["error_type"] == "PrivateTestDecodeError"
