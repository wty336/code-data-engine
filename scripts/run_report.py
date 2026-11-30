from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report
from src.evaluation.stats import load_evalplus_task_outcomes


def _load_lcb_outcomes(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    return {str(r["task_id"]): bool(r["passed"]) for r in read_jsonl(path)}


def _load_lm_eval_acc(path: Path, task_prefix: str) -> float | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", {})
    for key, val in results.items():
        if key.startswith(task_prefix) and isinstance(val, dict):
            for metric_key in ("exact_match,strict-match", "exact_match,flexible-extract", "acc,none", "acc"):
                if metric_key in val:
                    return float(val[metric_key])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3c: Aggregate EvalPlus, LiveCodeBench, lm-eval, and Badcase into final report"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--results-index", type=Path, required=True, help="JSON mapping arm entries to eval file paths")
    parser.add_argument("--report-path", type=Path, default=Path("reports/stage3_eval_report.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    index: dict[str, Any] = json.loads(args.results_index.read_text(encoding="utf-8"))

    bundles: list[ArmEvalBundle] = []
    for entry in index["arms"]:
        he_plus = load_evalplus_task_outcomes(Path(entry["humaneval_eval"]))[1] if entry.get("humaneval_eval") else {}
        mb_plus = load_evalplus_task_outcomes(Path(entry["mbpp_eval"]))[1] if entry.get("mbpp_eval") else {}
        lcb = _load_lcb_outcomes(Path(entry["lcb_jsonl"])) if entry.get("lcb_jsonl") else {}
        gsm = _load_lm_eval_acc(Path(entry["gsm8k_json"]), "gsm8k") if entry.get("gsm8k_json") else None
        mmlu = _load_lm_eval_acc(Path(entry["mmlu_json"]), "mmlu") if entry.get("mmlu_json") else None
        bundles.append(
            ArmEvalBundle(
                arm_name=str(entry["name"]),
                role=str(entry.get("role", "")),
                humaneval_plus=he_plus,
                mbpp_plus=mb_plus,
                lcb_holdout=lcb,
                gsm8k_acc=gsm,
                mmlu_acc=mmlu,
            )
        )

    badcase_summary = None
    if index.get("badcase_baseline_jsonl") and index.get("badcase_target_jsonl"):
        badcase_summary = analyze_badcases(
            read_jsonl(Path(index["badcase_baseline_jsonl"])),
            read_jsonl(Path(index["badcase_target_jsonl"])),
            top_examples=3,
        )

    out = write_stage3_eval_report(
        report_path=args.report_path,
        bundles=bundles,
        comparisons=[tuple(pair) for pair in index.get("comparisons", [])],
        badcase_summary=badcase_summary,
        n_resamples=int(eval_cfg["bootstrap_resamples"]),
        alpha=float(eval_cfg["significance_alpha"]),
        seed=int(cfg["seed"]),
    )
    print(f"Stage 3 evaluation report written to {out}", flush=True)


if __name__ == "__main__":
    main()
