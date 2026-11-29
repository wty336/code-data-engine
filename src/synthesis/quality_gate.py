from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.generator import _extract_json_object

GATE_DIMENSIONS = ("clarity", "test_rigor", "efficiency", "style")

QUALITY_GATE_SYSTEM_PROMPT = (
    "You are a strict Fail-Closed CuratorKIT code synthesis auditor. "
    "Evaluate the Python problem, reference solution, and unit tests on 4 integer dimensions (1 to 5 each):\n"
    "1. clarity: Is the problem statement unambiguous and self-contained?\n"
    "2. test_rigor: Are the unit tests mathematically consistent with the problem statement and covering real edge cases (no hacked/trivial tests)?\n"
    "3. efficiency: Is the reference solution algorithmically sound without obvious performance flaws?\n"
    "4. style: Is the code idiomatic, clean, and well-structured?\n"
    'Respond ONLY with JSON: {"clarity": <1-5>, "test_rigor": <1-5>, "efficiency": <1-5>, "style": <1-5>, "reason": "<brief 1 sentence>"}.'
)


@dataclass
class GateConfig:
    min_dim_score: int = 3
    min_total_score: int = 15


def build_quality_gate_prompt(record: SynthesisRecord) -> str:
    return (
        f"Problem Statement:\n{record.problem_statement[:1800]}\n\n"
        f"Entry Point: `{record.entry_point}`\n\n"
        f"Reference Solution:\n```python\n{record.reference_solution[:2400]}\n```\n\n"
        f"Unit Tests:\n```python\n{record.unit_tests[:1800]}\n```\n\n"
        "Audit all 4 dimensions strictly and return JSON only."
    )


def evaluate_quality_gate_output(raw_text: str | None, config: GateConfig) -> dict[str, Any]:
    """Fail-Closed parser & decision gate: any parse failure, missing key, or out-of-range score rejects the sample."""
    obj = _extract_json_object(raw_text or "")
    if obj is None:
        return {"passed": False, "scores": {}, "total_score": 0, "reason": "fail_closed:json_parse_error"}

    scores: dict[str, int] = {}
    for dim in GATE_DIMENSIONS:
        if dim not in obj:
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:missing_{dim}"}
        try:
            val = int(obj[dim])
        except (TypeError, ValueError):
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:invalid_{dim}"}
        if not (1 <= val <= 5):
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:out_of_range_{dim}"}
        scores[dim] = val

    total = sum(scores.values())
    passed = all(v >= config.min_dim_score for v in scores.values()) and total >= config.min_total_score
    return {
        "passed": passed,
        "scores": scores,
        "total_score": total,
        "reason": str(obj.get("reason") or "").strip(),
    }
