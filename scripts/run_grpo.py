from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.evaluation.grpo_reward import make_trl_reward_fn


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3b: Single-A800 bf16 LoRA GRPO training with pure binary execution reward"
    )
    parser.add_argument("--config", type=Path, required=True, help="GRPO YAML config (e.g. train_configs/a800_grpo_exp3b_filtered.yaml)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_seed(int(cfg.get("seed", 42)))

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    rows = read_jsonl(Path(cfg["dataset_path"]))
    dataset = Dataset.from_list(rows)

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )
    grpo_args = GRPOConfig(
        output_dir=str(cfg["output_dir"]),
        learning_rate=float(cfg.get("learning_rate", 5e-6)),
        max_steps=int(cfg["max_steps"]),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
        num_generations=int(cfg.get("num_generations", 8)),
        max_prompt_length=int(cfg.get("max_prompt_length", 1024)),
        max_completion_length=int(cfg.get("max_completion_length", 1024)),
        beta=float(cfg.get("beta", 0.04)),
        bf16=True,
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_steps=int(cfg.get("save_steps", 50)),
        seed=int(cfg.get("seed", 42)),
        use_vllm=bool(cfg.get("use_vllm", True)),
        vllm_gpu_memory_utilization=float(cfg.get("vllm_gpu_memory_utilization", 0.35)),
        report_to="none",
    )

    reward_fn = make_trl_reward_fn(
        pass_reward=float(cfg.get("pass_reward", 1.0)),
        format_reward=float(cfg.get("format_reward", 0.1)),
        timeout_sec=float(cfg.get("sandbox_timeout_sec", 3.0)),
        max_workers=int(cfg.get("sandbox_max_workers", 8)),
    )

    trainer = GRPOTrainer(
        model=str(cfg["model_name_or_path"]),
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(cfg["output_dir"]))


if __name__ == "__main__":
    main()
