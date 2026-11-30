from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2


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


def bootstrap_pass_at_1_ci(
    outcomes: Sequence[bool | int],
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    if not outcomes:
        return 0.0, 0.0, 0.0
    arr = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes], dtype=np.float64)
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    lo = float(np.quantile(means, alpha))
    hi = float(np.quantile(means, 1.0 - alpha))
    return round(point, 4), round(lo, 4), round(hi, 4)


def paired_mcnemar_test(
    baseline_outcomes: dict[str, bool],
    target_outcomes: dict[str, bool],
    alpha: float = 0.05,
) -> McNemarResult:
    shared_ids = sorted(set(baseline_outcomes.keys()) & set(target_outcomes.keys()))
    if not shared_ids:
        raise ValueError("No overlapping task IDs between baseline and target outcomes")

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
    """Convert EvalPlus `*_eval_results.json` entries into rows compatible with `analyze_badcases`."""
    data = json.loads(eval_results_path.read_text(encoding="utf-8"))
    eval_block = data.get("eval", data)
    rows: list[dict[str, object]] = []
    for task_id, entries in eval_block.items():
        if not entries:
            continue
        first = entries[0]
        passed = str(first.get("plus_status", "")).lower() == "pass"
        base_ok = str(first.get("base_status", "")).lower() == "pass"
        err = None if passed else ("AssertionError" if base_ok else "SyntaxError")
        if not passed and first.get("solution"):
            sol = str(first["solution"])
        else:
            sol = str(first.get("solution") or "")
        rows.append(
            {
                "task_id": str(task_id),
                "passed": passed,
                "error_type": err,
                "response": sol,
            }
        )
    return rows
