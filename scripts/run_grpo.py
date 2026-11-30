from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.evaluation.grpo_reward import build_compatible_grpo_kwargs, make_trl_reward_fn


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
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    rows = read_jsonl(Path(cfg["dataset_path"]))
    dataset = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(str(cfg["model_name_or_path"]), trust_remote_code=False)
    # Qwen3-4B-Base defaults eos_token to <|endoftext|>; enforce ChatML <|im_end|> so GRPO rollout stops cleanly
    if "<|im_end|>" in tokenizer.get_vocab():
        tokenizer.eos_token = "<|im_end|>"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )
    supported_cfg_params = set(inspect.signature(GRPOConfig.__init__).parameters.keys())
    grpo_kwargs = build_compatible_grpo_kwargs(cfg, supported_cfg_params)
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
    trainer.train()
    trainer.save_model(str(cfg["output_dir"]))


if __name__ == "__main__":
    main()
