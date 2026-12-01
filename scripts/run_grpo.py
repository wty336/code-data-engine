from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.evaluation.grpo_reward import (
    build_compatible_grpo_kwargs,
    make_trl_reward_fn,
    plan_grpo_batches,
)
from src.training.trl_utils import configure_chatml_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3b: Single-A800 bf16 LoRA GRPO training with pure binary execution reward"
    )
    parser.add_argument("--config", type=Path, required=True, help="GRPO YAML config (e.g. train_configs/a800_grpo_exp3b_filtered.yaml)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps (use 2 for a smoke run)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint-* in output_dir")
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    set_seed(int(cfg.get("seed", 42)))

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    rows = read_jsonl(Path(cfg["dataset_path"]))
    num_gen = int(cfg.get("num_generations", 8))
    if len(rows) < num_gen:
        raise SystemExit(
            f"GRPO pool too small: {len(rows)} rows for num_generations={num_gen}. "
            "Run scripts/run_onpolicy.py first or check the dataset path."
        )
    dataset = Dataset.from_list(rows)

    # Fail on a degenerate batch geometry before loading 4B weights, not after 40 minutes.
    plan = plan_grpo_batches(cfg)
    pool_size = len(rows)
    epochs_over_pool = plan["prompts_seen"] / max(1, pool_size)
    print(
        f"[TRL GRPO] pool={pool_size} prompts/step={plan['prompts_per_step']} "
        f"steps={plan['max_steps']} prompts_seen={plan['prompts_seen']} "
        f"({epochs_over_pool:.2f} epochs over pool) completions/step="
        f"{plan['generation_batch_size']} effective_batch={plan['global_batch_size']}",
        flush=True,
    )

    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(str(cfg["model_name_or_path"]), trust_remote_code=False))

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )
    supported_cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    grpo_kwargs = build_compatible_grpo_kwargs(cfg, supported_cfg_params)
    # Keep the loaded weights in bf16 (TRL defaults to fp32 when the dtype is not given).
    if "model_init_kwargs" in supported_cfg_params:
        grpo_kwargs["model_init_kwargs"] = {"torch_dtype": "bfloat16", "trust_remote_code": False}
    grpo_args = GRPOConfig(**grpo_kwargs)

    reward_fn = make_trl_reward_fn(
        pass_reward=float(cfg.get("pass_reward", 1.0)),
        format_reward=float(cfg.get("format_reward", 0.1)),
        timeout_sec=float(cfg.get("sandbox_timeout_sec", 3.0)),
        max_workers=int(cfg.get("sandbox_max_workers", 8)),
    )

    trainer_params = set(inspect.signature(GRPOTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, object] = {
        "model": str(cfg["model_name_or_path"]),
        "reward_funcs": [reward_fn],
        "args": grpo_args,
        "train_dataset": dataset,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    print(
        f"[TRL GRPO] resolved: max_prompt_length={getattr(grpo_args, 'max_prompt_length', 'n/a')} "
        f"max_completion_length={getattr(grpo_args, 'max_completion_length', getattr(grpo_args, 'max_new_tokens', 'n/a'))} "
        f"use_vllm={getattr(grpo_args, 'use_vllm', False)} "
        f"generation_batch_size={getattr(grpo_args, 'generation_batch_size', getattr(grpo_args, 'steps_per_generation', 'n/a'))}",
        flush=True,
    )
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    out_dir = Path(str(cfg["output_dir"]))
    trainer.save_model(str(out_dir))
    (out_dir / "train_meta.json").write_text(
        json.dumps(
            {
                "stage": "grpo",
                "config": str(args.config),
                "pool_size": pool_size,
                "plan": plan,
                "epochs_over_pool": round(epochs_over_pool, 4),
                "resumed": bool(args.resume),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / ".done").touch()


if __name__ == "__main__":
    main()