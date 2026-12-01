from __future__ import annotations

import base64
import contextlib
import json
import pickle
import zlib
from pathlib import Path
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.evaluation.sandbox_guard import check_safe_python_ast, wrap_with_sentinel
from src.synthesis.sandbox_runner import run_in_sandbox

LCB_RELEASE_FILES: dict[str, list[str]] = {
    "release_v1": ["test.jsonl"],
    "release_v2": ["test.jsonl", "test2.jsonl"],
    "release_v3": ["test.jsonl", "test2.jsonl", "test3.jsonl"],
    "release_v4": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl"],
    "release_v5": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl"],
    "release_v6": ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"],
}

# Judge outcomes that say something about the *model*, versus outcomes that say something about the
# *benchmark row*. Only the former may enter the Pass@1 denominator.
UNSUPPORTED_REASONS = frozenset(
    {
        "DesignProblem",
        "MissingFunctionName",
        "MissingFunctionalTestsError",
        "TestCaseParseError",
        "PrivateTestDecodeError",
    }
)


def load_lcb_dataset_rows(dataset_name: str = "livecodebench/code_generation_lite", version_tag: str = "release_v5") -> list[dict[str, Any]]:
    """Load LiveCodeBench rows cleanly on datasets>=4.0 (via hf_hub_download JSONL shards) with datasets fallback."""
    filenames = LCB_RELEASE_FILES.get(version_tag)
    if filenames is not None:
        try:
            from huggingface_hub import hf_hub_download

            rows: list[dict[str, Any]] = []
            for fn in filenames:
                local_path = Path(hf_hub_download(repo_id=dataset_name, filename=fn, repo_type="dataset"))
                with local_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
            if rows:
                return rows
        except Exception as exc:  # noqa: BLE001
            print(f"[Warn] hf_hub_download fallback triggered for {dataset_name}/{version_tag}: {exc}", flush=True)

    import inspect

    from datasets import load_dataset

    sig = inspect.signature(load_dataset)
    kwargs: dict[str, Any] = {"split": "test"}
    if "trust_remote_code" in sig.parameters:
        kwargs["trust_remote_code"] = True
    try:
        ds = load_dataset(dataset_name, version_tag=version_tag, **kwargs)
    except TypeError:
        ds = load_dataset(dataset_name, **kwargs)
    return [dict(r) for r in ds]


def is_design_problem(problem: dict[str, Any]) -> bool:
    """LeetCode 'design' rows (`class Solution` with `__init__`) are not functional problems.

    Their public test cases are operation-name sequences, so the functional harness would either
    crash on `json.loads` of `["LRUCache", "put"]` or call `__init__` with the wrong arity and score
    a correct answer as a failure.
    """
    starter = str(problem.get("starter_code") or "")
    return "class Solution" in starter and "__init__" in starter


def filter_lcb_functional_holdout(
    rows: list[dict[str, Any]],
    min_contest_date: str = "2024-06-01",
    platform: str = "leetcode",
    allowed_difficulties: set[str] | None = None,
    excluded: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Keep post-cutoff LeetCode Easy+Medium functional rows.

    `excluded` (optional) collects one row per dropped problem so the evaluation report can state how
    many held-out problems were unjudgeable instead of silently shrinking the benchmark.
    """
    allowed = {d.lower() for d in (allowed_difficulties or {"easy", "medium"})}
    kept: list[dict[str, Any]] = []

    def drop(row: dict[str, Any], reason: str) -> None:
        if excluded is not None:
            excluded.append({"question_id": str(row.get("question_id") or ""), "reason": reason})

    for row in rows:
        cdate = str(row.get("contest_date") or "")[:10]
        plat = str(row.get("platform") or "").lower()
        diff = str(row.get("difficulty") or "").lower()
        starter = str(row.get("starter_code") or "").strip()
        if cdate < min_contest_date:
            continue
        if plat != platform.lower() or diff not in allowed:
            continue
        if not starter:
            drop(row, "no_starter_code")
            continue
        if is_design_problem(row):
            drop(row, "design_problem")
            continue
        kept.append(row)
    return kept


def _decode_test_cases(raw: Any) -> tuple[list[dict[str, Any]], str | None]:
    """Decode LCB's base64+zlib+pickle JSON blob, reporting *why* it failed instead of returning []."""
    if not raw:
        return [], "empty"
    if isinstance(raw, list):
        return raw, None
    if isinstance(raw, str):
        raw_s = raw.strip()
        if not raw_s:
            return [], "empty"
        try:
            loaded = json.loads(raw_s)
        except json.JSONDecodeError:
            try:
                blob = zlib.decompress(base64.b64decode(raw_s.encode("utf-8")))
                loaded = json.loads(pickle.loads(blob))
            except Exception as exc:  # noqa: BLE001
                return [], f"decode_failed:{type(exc).__name__}"
        if not isinstance(loaded, list):
            return [], f"unexpected_type:{type(loaded).__name__}"
        return loaded, None
    return [], f"unexpected_type:{type(raw).__name__}"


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


def _parse_cases(func_cases: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str | None]:
    """Pre-parse inputs/outputs in the parent so a malformed case cannot be blamed on the model."""
    parsed: list[dict[str, Any]] = []
    for case in func_cases:
        raw_input = str(case.get("input") or "")
        lines = [ln for ln in raw_input.splitlines() if ln.strip() != ""]
        try:
            args = [json.loads(ln) for ln in lines]
            expected = json.loads(str(case.get("output") or "").strip())
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return [], f"case_parse_failed:{type(exc).__name__}"
        parsed.append({"args": args, "expected": expected})
    return parsed, None


def _base_row(problem: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": str(problem.get("question_id") or ""),
        "difficulty": str(problem.get("difficulty") or ""),
        "contest_date": str(problem.get("contest_date") or "")[:10],
    }


def _unsupported(problem: dict[str, Any], reason: str, detail: str) -> dict[str, Any]:
    row = _base_row(problem)
    row.update({"passed": False, "judged": False, "status": "unsupported", "error_type": reason, "stderr": detail})
    return row


def evaluate_lcb_functional_problem(
    problem: dict[str, Any],
    model_response: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Judge one held-out problem; `judged=False` marks a benchmark-side problem, not a model error."""
    # Validate benchmark-side judgeability first so an unjudgeable row is consistently excluded
    # from every arm's denominator regardless of what the model produced.
    if is_design_problem(problem):
        return _unsupported(problem, "DesignProblem", "Design rows are operation sequences, not functional calls.")

    public_cases, public_err = _decode_test_cases(problem.get("public_test_cases"))
    private_cases, private_err = _decode_test_cases(problem.get("private_test_cases"))
    # Losing the private half makes the problem strictly easier for every arm; that must not be
    # scored. It is excluded from the denominator and counted in the report instead.
    if private_err not in (None, "empty"):
        return _unsupported(problem, "PrivateTestDecodeError", f"private_test_cases {private_err}")
    if public_err not in (None, "empty"):
        return _unsupported(problem, "PrivateTestDecodeError", f"public_test_cases {public_err}")

    cases = public_cases + private_cases
    func_cases = [c for c in cases if str(c.get("testtype", "functional")).lower() == "functional"]
    func_name = _extract_func_name(problem)
    if not func_name:
        return _unsupported(problem, "MissingFunctionName", "metadata.func_name and starter_code both lack a function name.")
    if not func_cases:
        return _unsupported(problem, "MissingFunctionalTestsError", "No functional test cases in this row.")

    parsed_cases, parse_err = _parse_cases(func_cases)
    if parse_err is not None:
        return _unsupported(problem, "TestCaseParseError", parse_err)

    code = extract_python_code(model_response)
    if not code:
        row = _base_row(problem)
        row.update(
            {"passed": False, "judged": True, "status": "failed", "error_type": "NoCodeBlockError", "stderr": "No Python code block extracted."}
        )
        return row

    # Judging mode: `sys`/`pathlib` allowed, termination shortcuts blocked.
    is_safe, unsafe_reasons = check_safe_python_ast(code, strict=False)
    if not is_safe:
        row = _base_row(problem)
        row.update(
            {"passed": False, "judged": True, "status": "failed", "error_type": "DangerousCodeError", "stderr": "; ".join(unsafe_reasons)}
        )
        return row

    prefixed_code = "import json\nfrom typing import *\n\n" + code
    test_harness = (
        f"_CASES = json.loads({json.dumps(json.dumps(parsed_cases))})\n"
        f"_FN_NAME = {json.dumps(func_name)}\n"
        "if _FN_NAME in globals():\n"
        "    _TARGET = globals()[_FN_NAME]\n"
        "elif 'Solution' in globals():\n"
        "    _TARGET = getattr(Solution(), _FN_NAME)\n"
        "else:\n"
        "    raise NameError(f'neither {_FN_NAME}() nor class Solution defines the entry point')\n"
        "for _idx, _case in enumerate(_CASES):\n"
        "    _got = _TARGET(*_case['args'])\n"
        "    _expected = _case['expected']\n"
        "    assert _got == _expected, f'Case {_idx} failed: got {_got!r}, expected {_expected!r}'\n"
    )
    harness, sentinel = wrap_with_sentinel(prefixed_code, test_harness)
    outcome = run_in_sandbox(
        harness,
        timeout_sec=timeout_sec,
        expected_stdout_sentinel=sentinel,
        require_sentinel=True,
    )
    row = _base_row(problem)
    row.update(
        {
            "passed": outcome.passed,
            "judged": True,
            "status": "passed" if outcome.passed else "failed",
            "error_type": outcome.error_type,
            "stderr": outcome.stderr,
            "num_cases": len(parsed_cases),
        }
    )
    return row