from __future__ import annotations

from collections import Counter
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.ast_auditor import audit_synthesis_code
from src.synthesis.generator import parse_blind_solution_response
from src.synthesis.sandbox_runner import (
    run_batch_in_sandbox,
    run_in_sandbox,
    wrap_with_sentinel,
)

REPAIR_SYSTEM_PROMPT = (
    "You are debugging a Python reference solution against a LOCKED unit test suite. "
    "Analyze the traceback carefully, fix the bug in the solution function ONLY, and explain the fix in 1-2 sentences "
    "followed by a single ```python ... ``` code block. "
    "Do NOT modify, weaken, or include unit tests in your code block; the original tests are locked and re-run verbatim."
)


def compose_test_script(solution_code: str, unit_tests: str) -> str:
    """Solution + tests, no completion proof. Kept for callers that only need the source text."""
    return f"{solution_code.strip()}\n\n{unit_tests.strip()}\n"


def compose_guarded_test_script(solution_code: str, unit_tests: str) -> tuple[str, str]:
    """Solution + tests + sentinel, plus the sentinel the runner must see on stdout.

    Every execution that decides whether a reference solution is *correct* has to go through this:
    without the sentinel, `raise SystemExit(0)` at the top of the solution exits 0 and the round is
    recorded as a pass.
    """
    return wrap_with_sentinel(solution_code.strip(), unit_tests.strip())


def run_round0_sandbox(
    records: list[SynthesisRecord],
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    max_workers: int = 8,
) -> dict[str, Any]:
    jobs: list[tuple[str, str]] = []
    sentinels: dict[str, str] = {}
    for r in records:
        script, sentinel = compose_guarded_test_script(r.reference_solution, r.unit_tests)
        jobs.append((r.slot_id, script))
        sentinels[r.slot_id] = sentinel

    outcomes = run_batch_in_sandbox(
        jobs,
        timeout_sec=timeout_sec,
        max_output_bytes=max_output_bytes,
        max_workers=max_workers,
        expected_sentinels=sentinels,
        require_sentinel=True,
    )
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

    script, sentinel = compose_guarded_test_script(new_solution, locked_tests)
    outcome = run_in_sandbox(
        script,
        timeout_sec=timeout_sec,
        max_output_bytes=max_output_bytes,
        expected_stdout_sentinel=sentinel,
        require_sentinel=True,
    )
    record.sandbox_round1 = outcome.to_dict()
    if outcome.passed:
        record.reference_response = parsed["reference_response"]
        record.reference_solution = new_solution
        record.unit_tests = locked_tests
    return record