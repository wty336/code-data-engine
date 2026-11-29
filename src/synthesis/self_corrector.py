from __future__ import annotations

from collections import Counter
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.ast_auditor import audit_synthesis_code
from src.synthesis.generator import parse_blind_solution_response
from src.synthesis.sandbox_runner import run_batch_in_sandbox, run_in_sandbox

REPAIR_SYSTEM_PROMPT = (
    "You are debugging a Python reference solution against a LOCKED unit test suite. "
    "Analyze the traceback carefully, fix the bug in the solution function ONLY, and explain the fix in 1-2 sentences "
    "followed by a single ```python ... ``` code block. "
    "Do NOT modify, weaken, or include unit tests in your code block; the original tests are locked and re-run verbatim."
)


def compose_test_script(solution_code: str, unit_tests: str) -> str:
    return f"{solution_code.strip()}\n\n{unit_tests.strip()}\n"


def run_round0_sandbox(
    records: list[SynthesisRecord],
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    max_workers: int = 8,
) -> dict[str, Any]:
    jobs = [(r.slot_id, compose_test_script(r.reference_solution, r.unit_tests)) for r in records]
    outcomes = run_batch_in_sandbox(jobs, timeout_sec=timeout_sec, max_output_bytes=max_output_bytes, max_workers=max_workers)
    err_counter: Counter[str] = Counter()
    passed = 0
    for r in records:
        out = outcomes[r.slot_id]
        r.tests_locked = True
        r.sandbox_round0 = out.to_dict()
        if out.passed:
            passed += 1
        elif out.error_type:
            err_counter[out.error_type] += 1
    return {"total": len(records), "passed": passed, "failed": len(records) - passed, "error_types": dict(err_counter)}


def build_repair_prompt(record: SynthesisRecord) -> str:
    err_type = record.sandbox_round0.get("error_type", "RuntimeError")
    stderr = record.sandbox_round0.get("stderr", "")
    return (
        f"Your previous implementation of `{record.entry_point}` failed the locked unit tests.\n\n"
        f"Problem:\n{record.problem_statement}\n\n"
        f"Previous Solution:\n```python\n{record.reference_solution}\n```\n\n"
        f"Failure ({err_type}):\n```text\n{stderr}\n```\n\n"
        f"Do NOT modify the tests. Return a concise explanation and the corrected ```python``` implementation of `{record.entry_point}`."
    )


def apply_locked_test_repair(
    record: SynthesisRecord,
    raw_repair_output: str | None,
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    min_asserts: int = 5,
) -> SynthesisRecord:
    """Re-verify repaired solution strictly against the immutable original record.unit_tests."""
    locked_tests = record.unit_tests
    record.tests_locked = True

    parsed = parse_blind_solution_response(raw_repair_output)
    if parsed is None:
        record.sandbox_round1 = {"passed": False, "error_type": "RepairParseError", "stderr": "Failed to extract Python code block"}
        return record

    new_solution = parsed["reference_solution"]
    re_audit = audit_synthesis_code(new_solution, locked_tests, entry_point=record.entry_point, min_asserts=min_asserts)
    if not re_audit["passed"]:
        record.sandbox_round1 = {
            "passed": False,
            "error_type": "RepairAuditFailed",
            "stderr": "; ".join(re_audit["reasons"]),
        }
        return record

    outcome = run_in_sandbox(compose_test_script(new_solution, locked_tests), timeout_sec=timeout_sec, max_output_bytes=max_output_bytes)
    record.sandbox_round1 = outcome.to_dict()
    if outcome.passed:
        record.reference_response = parsed["reference_response"]
        record.reference_solution = new_solution
        record.unit_tests = locked_tests
    return record
