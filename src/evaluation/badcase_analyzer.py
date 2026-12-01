from __future__ import annotations

from collections import Counter
from typing import Any

# EvalPlus stores no traceback, so a badcase can only be attributed to the status it recorded.
# These two tokens come from load_evalplus_badcase_rows and must not be dressed up as exception
# types — the previous version reported "Syntax / Format" buckets that were pure guesswork.
STATUS_LABELS: dict[str, str] = {
    "plus_regression": "Plus 扩展用例回退（base 通过 / plus 失败）",
    "base_fail": "基础用例失败（未细分到异常类型）",
}


def classify_error_category(error_type: str | None) -> str:
    err = str(error_type or "").strip()
    if err in STATUS_LABELS:
        return STATUS_LABELS[err]
    if not err or err == "AssertionError":
        return "Logic / Edge Case"
    if err in {"SyntaxError", "IndentationError", "NoCodeBlockError"}:
        return "Syntax / Format"
    if err in {"IndexError", "KeyError", "ValueError", "ZeroDivisionError"}:
        return "Boundary / Container"
    if err in {"TypeError", "NameError", "AttributeError", "UnboundLocalError"}:
        return "API / Typing"
    if err in {"TimeoutError", "RecursionError"}:
        return "Complexity / Timeout"
    if err == "DangerousCodeError":
        return "Unsafe Code (blocked by judge)"
    if err in {"MissingFunctionalTestsError", "TestCaseParseError", "PrivateTestDecodeError", "DesignProblem"}:
        return "Judge Unsupported (excluded, not a model failure)"
    return "Other Runtime"


def analyze_badcases(
    baseline_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    top_examples: int = 3,
) -> dict[str, Any]:
    base_map = {str(r["task_id"]): r for r in baseline_rows}
    targ_map = {str(r["task_id"]): r for r in target_rows}
    shared = sorted(set(base_map) & set(targ_map))

    fixed: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()

    saw_exception = False
    saw_status_only = False
    for tid in shared:
        b = base_map[tid]
        t = targ_map[tid]
        b_ok = bool(b.get("passed"))
        t_ok = bool(t.get("passed"))
        if (not b_ok) and t_ok:
            raw_err = b.get("error_type")
            if raw_err in STATUS_LABELS:
                saw_status_only = True
            elif raw_err:
                saw_exception = True
            cat = classify_error_category(raw_err)
            cat_counts[cat] += 1
            fixed.append(
                {
                    "task_id": tid,
                    "category": cat,
                    "baseline_error": raw_err or "unknown",
                    "baseline_code": str(b.get("response") or "")[:600],
                    "target_code": str(t.get("response") or "")[:600],
                }
            )
        elif b_ok and (not t_ok):
            raw_err = t.get("error_type")
            if raw_err in STATUS_LABELS:
                saw_status_only = True
            elif raw_err:
                saw_exception = True
            regressed.append({"task_id": tid, "target_error": raw_err or "unknown"})

    attribution = "status_only" if (saw_status_only and not saw_exception) else "exception"

    # Pick diverse examples across categories first
    selected: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    for item in fixed:
        if item["category"] not in seen_cats:
            selected.append(item)
            seen_cats.add(item["category"])
            if len(selected) >= top_examples:
                break
    if len(selected) < top_examples:
        seen_ids = {x["task_id"] for x in selected}
        for item in fixed:
            if item["task_id"] not in seen_ids:
                selected.append(item)
                if len(selected) >= top_examples:
                    break

    return {
        "paired_total": len(shared),
        "fixed_count": len(fixed),
        "regressed_count": len(regressed),
        "category_counts": dict(cat_counts),
        "attribution": attribution,
        "examples": selected,
    }