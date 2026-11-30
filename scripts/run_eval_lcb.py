from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl, write_jsonl
from src.evaluation.livecodebench_eval import (
    build_lcb_functional_prompt,
    evaluate_lcb_functional_problem,
    filter_lcb_functional_holdout,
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
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lcb_cfg = cfg["evaluation"]["livecodebench"]

    if args.local_lcb_jsonl is not None:
        raw_rows = read_jsonl(args.local_lcb_jsonl)
    else:
        from datasets import load_dataset

        ds = load_dataset(
            str(lcb_cfg["dataset_name"]),
            version_tag=str(lcb_cfg["version_tag"]),
            split="test",
            trust_remote_code=True,
        )
        raw_rows = [dict(r) for r in ds]

    problems = filter_lcb_functional_holdout(
        raw_rows,
        min_contest_date=str(lcb_cfg["min_contest_date"]),
        platform=str(lcb_cfg["platform"]),
        allowed_difficulties=set(lcb_cfg["allowed_difficulties"]),
    )
    print(f"[LCB Holdout] Filtered {len(problems)} post-{lcb_cfg['min_contest_date']} LeetCode Easy+Medium problems.", flush=True)

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=False)
    params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>", "<|endoftext|>"])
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
    mean, lo, hi = bootstrap_pass_at_1_ci([r["passed"] for r in results], seed=int(cfg["seed"]))
    print(f"[LCB Holdout] Pass@1 = {mean:.2%} (95% CI [{lo:.2%}, {hi:.2%}]) on {len(results)} problems", flush=True)


if __name__ == "__main__":
    main()
