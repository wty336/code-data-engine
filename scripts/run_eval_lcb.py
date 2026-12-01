from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.common.io import read_jsonl, write_jsonl
from src.evaluation.livecodebench_eval import (
    build_lcb_functional_prompt,
    evaluate_lcb_functional_problem,
    filter_lcb_functional_holdout,
    load_lcb_dataset_rows,
)
from src.evaluation.stats import bootstrap_pass_at_1_ci


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3c: Evaluate model on LiveCodeBench post-2024-06 Functional Easy+Medium holdout"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--local-lcb-jsonl", type=Path, default=None, help="Optional local LCB JSONL fixture")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N holdout problems (smoke runs)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lcb_cfg = cfg["evaluation"]["livecodebench"]

    if args.local_lcb_jsonl is not None:
        raw_rows = read_jsonl(args.local_lcb_jsonl)
    else:
        raw_rows = load_lcb_dataset_rows(
            dataset_name=str(lcb_cfg["dataset_name"]),
            version_tag=str(lcb_cfg["version_tag"]),
        )

    filter_excluded: list[dict[str, object]] = []
    problems = filter_lcb_functional_holdout(
        raw_rows,
        min_contest_date=str(lcb_cfg["min_contest_date"]),
        platform=str(lcb_cfg["platform"]),
        allowed_difficulties=set(lcb_cfg["allowed_difficulties"]),
        excluded=filter_excluded,
    )
    print(
        f"[LCB Holdout] Kept {len(problems)} post-{lcb_cfg['min_contest_date']} LeetCode Easy+Medium functional problems "
        f"({len(filter_excluded)} dropped by the filter).",
        flush=True,
    )
    if filter_excluded:
        reasons: dict[str, int] = {}
        for item in filter_excluded:
            reasons[str(item["reason"])] = reasons.get(str(item["reason"]), 0) + 1
        print(f"[LCB Holdout] Filter-drop reasons: {reasons}", flush=True)
    if args.limit is not None:
        problems = problems[: args.limit]
        print(f"[LCB Holdout] --limit {args.limit}: evaluating {len(problems)} problems only", flush=True)

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=False)
    params = SamplingParams(
        temperature=0.0,
        max_tokens=int(lcb_cfg.get("max_new_tokens", 2048)),
        stop=["<|im_end|>", "<|endoftext|>"],
    )
    sys_prompt = str(cfg["system_prompt"]).strip()
    prompts = [
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{build_lcb_functional_prompt(p)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for p in problems
    ]
    outputs = llm.generate(prompts, params)

    results = []
    for prob, out in zip(problems, outputs, strict=True):
        resp_text = out.outputs[0].text if out.outputs else ""
        row = evaluate_lcb_functional_problem(prob, resp_text, timeout_sec=float(lcb_cfg["sandbox_timeout_sec"]))
        row["response"] = resp_text
        results.append(row)

    write_jsonl(args.output_jsonl, results)

    judged = [r for r in results if r.get("judged", True)]
    unsupported = [r for r in results if not r.get("judged", True)]
    if unsupported:
        reasons: dict[str, int] = {}
        for r in unsupported:
            key = str(r.get("error_type") or "unknown")
            reasons[key] = reasons.get(key, 0) + 1
        print(
            f"[LCB Holdout] {len(unsupported)} problem(s) excluded from the denominator "
            f"(judge could not adjudicate them, not model failures): {reasons}",
            flush=True,
        )
    if not judged:
        raise SystemExit(
            "[LCB Holdout] No problem could be judged; refusing to report a Pass@1 over an empty set."
        )

    mean, lo, hi = bootstrap_pass_at_1_ci([bool(r["passed"]) for r in judged], seed=int(cfg["seed"]))
    print(
        f"[LCB Holdout] Pass@1 = {mean:.2%} (95% CI [{lo:.2%}, {hi:.2%}]) on {len(judged)} judged problems"
        + (f", {len(unsupported)} excluded" if unsupported else ""),
        flush=True,
    )
    manifest = {
        "model_path": args.model_path,
        "problems_kept": len(problems),
        "judged": len(judged),
        "excluded": len(unsupported),
        "excluded_reasons": sorted({str(r.get("error_type")) for r in unsupported}),
        "filter_dropped": len(filter_excluded),
        "pass_at_1": mean,
        "ci95": [lo, hi],
    }
    Path(str(args.output_jsonl) + ".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()