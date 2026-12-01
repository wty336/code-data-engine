from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2, norm


@dataclass
class McNemarResult:
    n_paired: int
    baseline_pass_rate: float
    target_pass_rate: float
    delta: float
    b_only_target_pass: int
    c_only_baseline_pass: int
    p_value: float
    method: str
    in_noise_band: bool
    # Family-wise correction is applied by the caller over all comparisons at once.
    p_adjusted: float | None = None
    in_noise_band_adjusted: bool | None = None


def bootstrap_pass_at_1_ci(
    outcomes: Sequence[bool | int],
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI for Pass@1.

    An empty sample is an error, not a 0% score: silently returning (0, 0, 0) would put a "0.00%
    [0.00%, 0.00%]" cell in the report for an evaluation that simply never ran.
    """
    if not outcomes:
        raise ValueError("bootstrap_pass_at_1_ci needs at least one outcome; got an empty sample.")
    arr = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes], dtype=np.float64)
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    lo = float(np.quantile(means, alpha))
    hi = float(np.quantile(means, 1.0 - alpha))
    return round(point, 4), round(lo, 4), round(hi, 4)


def wilson_ci(acc: float, n: int, confidence_level: float = 0.95) -> tuple[float, float]:
    """Compute Wilson score confidence interval (lo, hi) for a binomial proportion."""
    if n <= 0:
        raise ValueError(f"wilson_ci requires n > 0, got {n}")
    p = min(1.0, max(0.0, float(acc)))
    z = float(norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n))) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, preserving input order.

    The report runs one McNemar test per adjacent arm pair. With 6 comparisons at alpha=0.05 the
    family-wise false-positive rate is ~26%, so raw p-values cannot support "统计显著" verdicts.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * float(p_values[idx]))
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def paired_mcnemar_test(
    baseline_outcomes: dict[str, bool],
    target_outcomes: dict[str, bool],
    alpha: float = 0.05,
    expected_ids: Sequence[str] | None = None,
) -> McNemarResult:
    """Paired McNemar on the intersection, with an optional completeness guard.

    expected_ids turns a silent denominator shrink into an error: if one arm's eval crashed halfway
    the intersection is smaller, and the resulting Δ would be reported as if it covered the full
    benchmark. Pass the union of both key sets to demand full coverage.
    """
    shared_ids = sorted(set(baseline_outcomes.keys()) & set(target_outcomes.keys()))
    if not shared_ids:
        raise ValueError("No overlapping task IDs between baseline and target outcomes")
    if expected_ids is not None:
        missing = sorted(set(expected_ids) - set(shared_ids))
        if missing:
            raise ValueError(
                f"{len(missing)} task id(s) are missing from one side of the pair and would silently "
                f"shrink the denominator, e.g. {missing[:5]}"
            )

    b = sum(1 for tid in shared_ids if (not baseline_outcomes[tid]) and target_outcomes[tid])
    c = sum(1 for tid in shared_ids if baseline_outcomes[tid] and (not target_outcomes[tid]))
    base_rate = sum(1 for tid in shared_ids if baseline_outcomes[tid]) / len(shared_ids)
    targ_rate = sum(1 for tid in shared_ids if target_outcomes[tid]) / len(shared_ids)

    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
        method = "exact_binomial"
    elif n_disc < 25:
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        stat = ((abs(b - c) - 1.0) ** 2) / float(n_disc)
        p_val = float(chi2.sf(stat, df=1))
        method = "chi2_continuity_corrected"

    return McNemarResult(
        n_paired=len(shared_ids),
        baseline_pass_rate=round(base_rate, 4),
        target_pass_rate=round(targ_rate, 4),
        delta=round(targ_rate - base_rate, 4),
        b_only_target_pass=b,
        c_only_baseline_pass=c,
        p_value=round(p_val, 6),
        method=method,
        in_noise_band=(p_val > alpha),
    )


def load_evalplus_task_outcomes(eval_results_path: Path) -> tuple[dict[str, bool], dict[str, bool]]:
    """Parse EvalPlus `*_eval_results.json` into (base_outcomes, plus_outcomes) keyed by task_id."""
    data = json.loads(eval_results_path.read_text(encoding="utf-8"))
    eval_block = data.get("eval", data)
    base_out: dict[str, bool] = {}
    plus_out: dict[str, bool] = {}
    for task_id, entries in eval_block.items():
        if not entries:
            continue
        first = entries[0]
        base_out[str(task_id)] = str(first.get("base_status", "")).lower() == "pass"
        plus_out[str(task_id)] = str(first.get("plus_status", "")).lower() == "pass"
    return base_out, plus_out


def load_evalplus_badcase_rows(eval_results_path: Path) -> list[dict[str, object]]:
    """Convert EvalPlus `*_eval_results.json` entries into rows for `analyze_badcases`.

    EvalPlus results carry `base_status` / `plus_status` and the failing test names — but no
    traceback. This used to invent an error_type (`AssertionError` when base passed, `SyntaxError`
    when it did not), which put a made-up "Syntax / Format" root-cause bucket into the report. The
    rows now carry the status that is actually recorded, and the analyzer labels them as status
    classes rather than pretending to know the exception.
    """
    data = json.loads(eval_results_path.read_text(encoding="utf-8"))
    eval_block = data.get("eval", data)
    rows: list[dict[str, object]] = []
    for task_id, entries in eval_block.items():
        if not entries:
            continue
        first = entries[0]
        base_ok = str(first.get("base_status", "")).lower() == "pass"
        plus_ok = str(first.get("plus_status", "")).lower() == "pass"
        if plus_ok:
            status = "passed"
        elif base_ok:
            status = "plus_regression"  # base cases pass, the extended suite catches it
        else:
            status = "base_fail"  # wrong answer, crash or timeout: indistinguishable in this file
        fail_tests = first.get("plus_fail_tests") or first.get("base_fail_tests") or []
        rows.append(
            {
                "task_id": str(task_id),
                "passed": plus_ok,
                "status": status,
                "error_type": None if plus_ok else status,
                "fail_test_count": len(fail_tests) if isinstance(fail_tests, (list, tuple)) else 0,
                "response": str(first.get("solution") or ""),
            }
        )
    return rows