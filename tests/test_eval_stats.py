from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.stats import (
    bootstrap_pass_at_1_ci,
    load_evalplus_task_outcomes,
    paired_mcnemar_test,
    wilson_ci,
)


def test_bootstrap_ci_and_paired_mcnemar_exact_and_noise_band() -> None:
    outcomes = [True] * 60 + [False] * 40
    mean, lo, hi = bootstrap_pass_at_1_ci(outcomes, n_resamples=1000, seed=42)
    assert 0.59 <= mean <= 0.61
    assert lo < mean < hi
    assert 0.48 <= lo <= 0.54
    assert 0.66 <= hi <= 0.72

    # Strong significant gain: b=20 wins, c=2 regressions -> p < 0.001
    a = {f"t_{i}": (i < 50) for i in range(100)}
    b = {f"t_{i}": ((i < 48) or (50 <= i < 70)) for i in range(100)}
    sig = paired_mcnemar_test(a, b, alpha=0.05)
    assert sig.b_only_target_pass == 20
    assert sig.c_only_baseline_pass == 2
    assert sig.p_value < 0.001
    assert sig.in_noise_band is False

    # Tiny gain inside noise band: b=3, c=1 -> p > 0.05
    b_noise = dict(a)
    b_noise["t_50"] = True
    b_noise["t_51"] = True
    b_noise["t_52"] = True
    b_noise["t_0"] = False
    noise = paired_mcnemar_test(a, b_noise, alpha=0.05)
    assert noise.in_noise_band is True
    assert noise.p_value > 0.05


def test_load_evalplus_task_outcomes_parses_base_and_plus(tmp_path: Path) -> None:
    payload = {
        "eval": {
            "HumanEval/0": [{"base_status": "pass", "plus_status": "pass"}],
            "HumanEval/1": [{"base_status": "pass", "plus_status": "fail"}],
        }
    }
    p = tmp_path / "he_eval_results.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    base_map, plus_map = load_evalplus_task_outcomes(p)
    assert base_map == {"HumanEval/0": True, "HumanEval/1": True}
    assert plus_map == {"HumanEval/0": True, "HumanEval/1": False}


def test_wilson_ci_bounds_and_width() -> None:
    lo, hi = wilson_ci(0.5, n=200, confidence_level=0.95)
    assert 0.42 <= lo <= 0.44
    assert 0.56 <= hi <= 0.58
    lo400, hi400 = wilson_ci(0.5, n=400, confidence_level=0.95)
    assert (hi400 - lo400) < (hi - lo)
