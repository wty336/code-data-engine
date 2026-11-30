from __future__ import annotations

import base64
import contextlib
import json
import pickle
import zlib
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.sandbox_runner import run_in_sandbox


def filter_lcb_functional_holdout(
    rows: list[dict[str, Any]],
    min_contest_date: str = "2024-06-01",
    platform: str = "leetcode",
    allowed_difficulties: set[str] | None = None,
) -> list[dict[str, Any]]:
    allowed = {d.lower() for d in (allowed_difficulties or {"easy", "medium"})}
    kept: list[dict[str, Any]] = []
    for row in rows:
        cdate = str(row.get("contest_date") or "")[:10]
        plat = str(row.get("platform") or "").lower()
        diff = str(row.get("difficulty") or "").lower()
        starter = str(row.get("starter_code") or "").strip()
        if cdate >= min_contest_date and plat == platform.lower() and diff in allowed and starter:
            kept.append(row)
    return kept


def _decode_test_cases(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        raw_s = raw.strip()
        if not raw_s:
            return []
        try:
            loaded = json.loads(raw_s)
            return loaded if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            try:
                blob = zlib.decompress(base64.b64decode(raw_s.encode("utf-8")))
                loaded = json.loads(pickle.loads(blob))
                return loaded if isinstance(loaded, list) else []
            except Exception:  # noqa: BLE001
                return []
    return []


def build_lcb_functional_prompt(problem: dict[str, Any]) -> str:
    content = str(problem.get("question_content") or "").strip()
    starter = str(problem.get("starter_code") or "").strip()
    return (
        "Solve the following Python programming problem. "
        "Complete the exact starter signature inside a single ```python ... ``` code block using only Python standard library.\n\n"
        f"Problem:\n{content}\n\n"
        f"Starter Code:\n```python\n{starter}\n```"
    )


def _extract_func_name(problem: dict[str, Any]) -> str:
    meta_raw = problem.get("metadata")
    if isinstance(meta_raw, str) and meta_raw.strip():
        with contextlib.suppress(json.JSONDecodeError):
            meta = json.loads(meta_raw)
            if isinstance(meta, dict) and meta.get("func_name"):
                return str(meta["func_name"])
    elif isinstance(meta_raw, dict) and meta_raw.get("func_name"):
        return str(meta_raw["func_name"])
    starter = str(problem.get("starter_code") or "")
    for line in starter.splitlines():
        s = line.strip()
        if s.startswith("def "):
            return s.split("def ", 1)[1].split("(", 1)[0].strip()
    return ""


def evaluate_lcb_functional_problem(
    problem: dict[str, Any],
    model_response: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    qid = str(problem.get("question_id") or "")
    code = extract_python_code(model_response)
    if not code:
        return {
            "task_id": qid,
            "difficulty": str(problem.get("difficulty") or ""),
            "contest_date": str(problem.get("contest_date") or "")[:10],
            "passed": False,
            "error_type": "NoCodeBlockError",
            "stderr": "No Python code block extracted.",
        }

    cases = _decode_test_cases(problem.get("public_test_cases")) + _decode_test_cases(problem.get("private_test_cases"))
    func_cases = [c for c in cases if str(c.get("testtype", "functional")).lower() == "functional"]
    func_name = _extract_func_name(problem)
    if not func_cases or not func_name:
        return {
            "task_id": qid,
            "difficulty": str(problem.get("difficulty") or ""),
            "contest_date": str(problem.get("contest_date") or "")[:10],
            "passed": False,
            "error_type": "MissingFunctionalTestsError",
            "stderr": "Missing functional test cases or func_name.",
        }

    harness = (
        "import json\n"
        "from typing import *\n\n"
        f"{code}\n\n"
        f"_CASES = json.loads({json.dumps(json.dumps(func_cases))})\n"
        f"_FN_NAME = {json.dumps(func_name)}\n"
        "_TARGET = getattr(Solution(), _FN_NAME) if 'Solution' in globals() else globals()[_FN_NAME]\n"
        "for _idx, _case in enumerate(_CASES):\n"
        "    _raw_lines = [ln for ln in str(_case['input']).splitlines() if ln.strip() != '']\n"
        "    _args = [json.loads(ln) for ln in _raw_lines]\n"
        "    _expected = json.loads(str(_case['output']).strip())\n"
        "    _got = _TARGET(*_args)\n"
        "    assert _got == _expected, f'Case {_idx} failed: got {_got!r}, expected {_expected!r}'\n"
    )
    outcome = run_in_sandbox(harness, timeout_sec=timeout_sec)
    return {
        "task_id": qid,
        "difficulty": str(problem.get("difficulty") or ""),
        "contest_date": str(problem.get("contest_date") or "")[:10],
        "passed": outcome.passed,
        "error_type": outcome.error_type,
        "stderr": outcome.stderr,
    }
