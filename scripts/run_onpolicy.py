from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl, write_jsonl
from src.common.repro import set_seed, write_manifest
from src.evaluation.onpolicy_builder import OnPolicyConfig, build_dpo_and_grpo_datasets
from src.synthesis.generator import build_blind_solution_prompt


def _sample_with_vllm(
    model_path: str,
    rl_records: list[dict[str, Any]],
    system_prompt: str,
    k: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=False)
    params = SamplingParams(
        n=k,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
        seed=seed,
    )
    prompts = [
        f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
        f"<|im_start|>user\n{build_blind_solution_prompt(str(r['problem_statement']), str(r['entry_point']))}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for r in rl_records
    ]
    outputs = llm.generate(prompts, params)
    return {str(rec["slot_id"]): [cand.text for cand in out.outputs] for rec, out in zip(rl_records, outputs, strict=True)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: On-policy K=8 sampling + sandbox judging for DPO and GRPO pools")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--model-path", type=str, default=None, help="Merged Exp 2b model path for vLLM K=8 sampling")
    parser.add_argument("--cached-samples", type=Path, default=None, help="Optional pre-sampled JSONL ({slot_id, responses})")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Only sample the first N pool problems (smoke runs)")
    parser.add_argument("--rebuild-samples", action="store_true",
                        help="Ignore and overwrite onpolicy_k8_samples.jsonl instead of verifying its provenance")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    op_cfg = cfg["onpolicy"]
    out_dir = args.out_dir or Path(cfg["outputs"]["formatted_dir"])
    rl_records = read_jsonl(Path(cfg["inputs"]["verifiable_rl_pool"]))
    if args.limit is not None:
        rl_records = rl_records[: args.limit]
        print(f"[On-policy] --limit {args.limit}: sampling {len(rl_records)} problems", flush=True)

    samples_cache = args.cached_samples or (out_dir / "onpolicy_k8_samples.jsonl")
    meta_path = samples_cache.with_suffix(".meta.json")
    sample_config = {
        "model_path": args.model_path,
        "k": int(op_cfg["num_samples_k"]),
        "temperature": float(op_cfg["temperature"]),
        "top_p": float(op_cfg["top_p"]),
        "max_new_tokens": int(op_cfg["max_new_tokens"]),
        "seed": seed,
        "num_problems": len(rl_records),
        "pool_digest": hashlib.sha256(
            "\n".join(str(r["slot_id"]) for r in rl_records).encode("utf-8")
        ).hexdigest()[:16],
    }

    if samples_cache.exists() and not args.rebuild_samples:
        cached = {str(r["slot_id"]): list(r["responses"]) for r in read_jsonl(samples_cache)}
        # A stale cache is the quietest way to corrupt both Exp 3 arms: the DPO pairs and GRPO pools
        # would be sampled from a different model (or a 4-problem smoke run) than the one under study.
        if not meta_path.exists():
            raise SystemExit(
                f"{samples_cache} exists but has no {meta_path.name} provenance record. Its model, K and "
                "temperature are unknown, so the arm comparison cannot be trusted. Re-run with "
                "--rebuild-samples to regenerate it."
            )
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        mismatched = {
            key: (previous.get(key), value)
            for key, value in sample_config.items()
            if key in ("k", "seed", "num_problems", "pool_digest", "model_path")
            and previous.get(key) != value
        }
        if mismatched:
            raise SystemExit(
                f"{samples_cache} was sampled with different settings: {mismatched}. "
                "Re-run with --rebuild-samples, or pass a matching --cached-samples."
            )
        n_bad = sum(1 for v in cached.values() if len(v) != sample_config["k"])
        if n_bad:
            raise SystemExit(f"{n_bad} cached slot(s) do not have K={sample_config['k']} completions.")
        missing = [str(r["slot_id"]) for r in rl_records if str(r["slot_id"]) not in cached]
        if missing:
            raise SystemExit(
                f"cache covers {len(cached)} problems but {len(missing)} pool problems are missing, "
                f"e.g. {missing[:3]}. Re-run with --rebuild-samples."
            )
        print(f"[On-policy] reusing verified sample cache {samples_cache} ({len(cached)} problems)", flush=True)
        candidates_by_slot = cached
    else:
        if not args.model_path:
            raise SystemExit("Please provide --model-path for vLLM sampling or an existing --cached-samples JSONL.")
        if samples_cache.exists():
            print(f"[On-policy] --rebuild-samples: overwriting {samples_cache}", flush=True)
        candidates_by_slot = _sample_with_vllm(
            model_path=args.model_path,
            rl_records=rl_records,
            system_prompt=str(cfg["system_prompt"]),
            k=int(op_cfg["num_samples_k"]),
            temperature=float(op_cfg["temperature"]),
            top_p=float(op_cfg["top_p"]),
            max_new_tokens=int(op_cfg["max_new_tokens"]),
            seed=seed,
        )
        write_jsonl(samples_cache, [{"slot_id": k, "responses": v} for k, v in candidates_by_slot.items()])
        meta_path.write_text(json.dumps(sample_config, indent=2, ensure_ascii=False), encoding="utf-8")

    res = build_dpo_and_grpo_datasets(
        rl_records=rl_records,
        candidates_by_slot=candidates_by_slot,
        system_prompt=str(cfg["system_prompt"]),
        config=OnPolicyConfig(
            num_samples_k=int(op_cfg["num_samples_k"]),
            sandbox_timeout_sec=float(op_cfg["sandbox_timeout_sec"]),
            sandbox_max_workers=int(op_cfg["sandbox_max_workers"]),
            dpo_min_pass=int(op_cfg["dpo_min_pass"]),
            dpo_max_pass=int(op_cfg["dpo_max_pass"]),
            dpo_max_length_diff_ratio=float(op_cfg["dpo_max_length_diff_ratio"]),
            grpo_min_pass=int(op_cfg["grpo_min_pass"]),
            grpo_max_pass=int(op_cfg["grpo_max_pass"]),
            seed=seed,
        ),
    )

    dpo_path = out_dir / "exp3a_onpolicy_dpo.jsonl"
    grpo_f_path = out_dir / "grpo_filtered_pool.jsonl"
    grpo_r_path = out_dir / "grpo_random_pool.jsonl"
    audit_path = out_dir / "onpolicy_pass8_audit.jsonl"
    write_jsonl(dpo_path, res.dpo_rows)
    write_jsonl(grpo_f_path, res.grpo_filtered_rows)
    write_jsonl(grpo_r_path, res.grpo_random_rows)
    write_jsonl(audit_path, res.per_problem_audit)

    write_manifest(
        out_dir / "stage3_onpolicy_manifest.json",
        stage="stage3_onpolicy_build",
        config=op_cfg,
        outputs={"dpo": dpo_path, "grpo_filtered": grpo_f_path, "grpo_random": grpo_r_path, "audit": audit_path},
        metrics=res.stats,
    )
    print(f"On-policy build complete: {res.stats}", flush=True)


if __name__ == "__main__":
    main()
