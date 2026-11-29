from __future__ import annotations

from src.synthesis.generator import (
    build_blind_solution_prompt,
    build_problem_test_prompt,
    parse_blind_solution_response,
    parse_problem_and_tests,
)
from src.synthesis.taxonomy_planner import SynthesisSlot


def test_problem_prompt_and_blind_solution_prompt_hide_unit_tests() -> None:
    slot = SynthesisSlot(
        slot_id="synth_00001",
        mode="simula_xcoder",
        taxonomy_path="text_data_parsing/log_window_aggregation",
        mix_tag="with_collections_counter",
        difficulty="hard",
    )
    p1 = build_problem_test_prompt(slot)
    assert "log_window_aggregation" in p1
    assert "with_collections_counter" in p1
    assert "hard" in p1

    raw_call1 = (
        "```json\n"
        '{"problem_statement": "Implement `count_windows(lines: list[str]) -> dict[str, int]` to count log levels.", '
        '"entry_point": "count_windows", '
        "\"unit_tests\": \"assert count_windows([]) == {}\\nassert count_windows(['INFO ok']) == {'INFO': 1}\"}\n"
        "```"
    )
    parsed = parse_problem_and_tests(raw_call1)
    assert parsed is not None
    assert parsed["entry_point"] == "count_windows"
    assert "assert count_windows([])" in parsed["unit_tests"]

    p2 = build_blind_solution_prompt(parsed["problem_statement"], parsed["entry_point"])
    assert "count_windows" in p2
    assert "assert count_windows" not in p2


def test_parse_blind_solution_extracts_code_and_preserves_explanation() -> None:
    raw_call2 = (
        "Use `collections.Counter` to aggregate log levels in linear time.\n\n"
        "```python\n"
        "from collections import Counter\n\n"
        "def count_windows(lines: list[str]) -> dict[str, int]:\n"
        "    return dict(Counter(line.split()[0] for line in lines if line.strip()))\n"
        "```"
    )
    res = parse_blind_solution_response(raw_call2)
    assert res is not None
    assert "Counter" in res["reference_response"]
    assert res["reference_solution"].startswith("from collections import Counter")
    assert "```" not in res["reference_solution"]


def test_parsers_return_none_on_malformed_output() -> None:
    assert parse_problem_and_tests("not json at all") is None
    assert parse_problem_and_tests('{"problem_statement": "x"}') is None
    assert parse_blind_solution_response("Here is an explanation without any code.") is None


def test_strip_only_toplevel_asserts_and_prompts_forbid_pytest() -> None:
    from src.synthesis.generator import (
        PROBLEM_TEST_SYSTEM_PROMPT,
        strip_trailing_asserts,
    )

    assert "pytest" in PROBLEM_TEST_SYSTEM_PROMPT.lower()
    assert "try/except" in PROBLEM_TEST_SYSTEM_PROMPT.lower()

    code = (
        "def safe_div(a: int, b: int) -> float:\n"
        "    assert b != 0, 'divisor must be nonzero'\n"
        "    return a / b\n\n"
        "assert safe_div(4, 2) == 2.0\n"
        "assert (\n"
        "    safe_div(9, 3) == 3.0\n"
        ")\n"
    )
    cleaned = strip_trailing_asserts(code)
    assert "assert b != 0" in cleaned
    assert "safe_div(4, 2)" not in cleaned
    assert "safe_div(9, 3)" not in cleaned
    compile(cleaned, "<test>", "exec")
