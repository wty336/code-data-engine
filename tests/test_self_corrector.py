from __future__ import annotations

from src.common.schemas import SynthesisRecord
from src.synthesis.self_corrector import (
    apply_locked_test_repair,
    build_repair_prompt,
    run_round0_sandbox,
)


def _sample_record(solution: str, tests: str) -> SynthesisRecord:
    return SynthesisRecord(
        slot_id="synth_00001",
        taxonomy_path="algorithms_data_structures/binary_search_monotonic",
        difficulty="medium",
        problem_statement="Implement `double_val(x: int) -> int` returning `2 * x`.",
        entry_point="double_val",
        reference_response=f"Multiply by 2.\n```python\n{solution}\n```",
        reference_solution=solution,
        unit_tests=tests,
        tests_locked=True,
    )


def test_self_corrector_heals_buggy_solution_and_locks_original_tests() -> None:
    orig_tests = (
        "assert double_val(0) == 0\n"
        "assert double_val(1) == 2\n"
        "assert double_val(3) == 6\n"
        "assert double_val(-4) == -8\n"
        "assert double_val(10) == 20"
    )
    buggy = _sample_record("def double_val(x: int) -> int:\n    return x + 1\n", orig_tests)
    run_round0_sandbox([buggy], timeout_sec=2.0, max_workers=1)
    assert buggy.sandbox_round0["passed"] is False
    assert buggy.sandbox_round0["error_type"] == "AssertionError"

    prompt = build_repair_prompt(buggy)
    assert "AssertionError" in prompt
    assert "Do NOT modify" in prompt

    # Adversarial model tries to smuggle weakened asserts inside its repair response
    cheating_repair = (
        "Fixed implementation:\n```python\n"
        "def double_val(x: int) -> int:\n    return x + 1\n"
        "assert double_val(1) == 2\n```"
    )
    res_cheat = apply_locked_test_repair(buggy.model_copy(deep=True), cheating_repair, timeout_sec=2.0, min_asserts=5)
    assert res_cheat.unit_tests == orig_tests
    assert res_cheat.tests_locked is True
    assert res_cheat.sandbox_round1["passed"] is False

    # Honest fix passes against the locked original tests
    good_repair = "Fixed bug by multiplying by 2.\n```python\ndef double_val(x: int) -> int:\n    return x * 2\n```"
    res_fixed = apply_locked_test_repair(buggy.model_copy(deep=True), good_repair, timeout_sec=2.0, min_asserts=5)
    assert res_fixed.unit_tests == orig_tests
    assert res_fixed.sandbox_round1["passed"] is True
    assert "return x * 2" in res_fixed.reference_solution
