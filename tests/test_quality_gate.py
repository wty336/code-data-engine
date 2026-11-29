from __future__ import annotations

from src.common.schemas import SynthesisRecord
from src.synthesis.quality_gate import (
    GateConfig,
    build_quality_gate_prompt,
    evaluate_quality_gate_output,
)


def test_quality_gate_prompt_and_fail_closed_rules() -> None:
    rec = SynthesisRecord(
        slot_id="synth_00001",
        problem_statement="Implement `gcd(a, b)`.",
        entry_point="gcd",
        reference_solution="def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
        unit_tests="assert gcd(6, 9) == 3",
    )
    prompt = build_quality_gate_prompt(rec)
    assert "gcd" in prompt and "assert gcd(6, 9) == 3" in prompt

    cfg = GateConfig(min_dim_score=3, min_total_score=15)

    # Pass: all >= 3 and sum = 17 >= 15
    ok = evaluate_quality_gate_output(
        '{"clarity": 4, "test_rigor": 4, "efficiency": 5, "style": 4, "reason": "Clear spec and rigorous assertions."}',
        cfg,
    )
    assert ok["passed"] is True
    assert ok["total_score"] == 17

    # Reject: total >= 15 (5+5+5+2=17) but one dimension < 3
    low_dim = evaluate_quality_gate_output(
        '{"clarity": 5, "test_rigor": 2, "efficiency": 5, "style": 5, "reason": "Tests do not match spec."}',
        cfg,
    )
    assert low_dim["passed"] is False

    # Reject: all >= 3 (3+3+4+4=14) but total < 15
    low_sum = evaluate_quality_gate_output(
        '{"clarity": 3, "test_rigor": 3, "efficiency": 4, "style": 4, "reason": "Mediocre overall."}',
        cfg,
    )
    assert low_sum["passed"] is False

    # Fail-Closed: malformed JSON or missing keys MUST be rejected
    assert evaluate_quality_gate_output("not valid json", cfg)["passed"] is False
    assert evaluate_quality_gate_output('{"clarity": 5, "style": 5}', cfg)["passed"] is False
    assert evaluate_quality_gate_output(None, cfg)["passed"] is False


def test_quality_gate_prompt_does_not_truncate_long_hard_problems() -> None:
    long_stmt = "Detailed spec " * 300 + "END_OF_SPEC_MARKER"
    long_sol = "def solve(x):\n" + "    # detail\n" * 300 + "    return x  # END_OF_SOL_MARKER\n"
    long_tests = "\n".join(f"assert solve({i}) == {i}" for i in range(150)) + "\n# END_OF_TESTS_MARKER"
    rec = SynthesisRecord(
        slot_id="synth_long",
        problem_statement=long_stmt,
        entry_point="solve",
        reference_solution=long_sol,
        unit_tests=long_tests,
    )
    prompt = build_quality_gate_prompt(rec)
    assert "END_OF_SPEC_MARKER" in prompt
    assert "END_OF_SOL_MARKER" in prompt
    assert "END_OF_TESTS_MARKER" in prompt
