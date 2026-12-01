from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.training.trl_utils import (
    build_compatible_dpo_kwargs,
    configure_chatml_tokenizer,
    convert_sharegpt_dpo_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: Single-A800 bf16 LoRA On-policy DPO using TRL DPOTrainer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps (use 2 for a smoke run)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint-* in output_dir")
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.model_path is not None:
        cfg["model_name_or_path"] = args.model_path
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    model_name = str(cfg["model_name_or_path"])
    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(model_name, trust_remote_code=False))

    raw_rows = read_jsonl(Path(cfg["dataset_path"]))
    dpo_rows = convert_sharegpt_dpo_rows(raw_rows)
    if not dpo_rows:
        raise RuntimeError(f"Empty DPO dataset at {cfg['dataset_path']}")
    train_dataset = Dataset.from_list(dpo_rows)
    print(f"[TRL DPO] Loaded {len(dpo_rows)} length-matched on-policy preference pairs.", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    if bool(cfg.get("gradient_checkpointing", True)):
        model.config.use_cache = False

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", cfg.get("lora_rank", 32))),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )

    supported_dpo_params = set(inspect.signature(DPOConfig.__init__).parameters.keys())
    # DPO is epoch-bounded in the YAML, so derive the total step count here: the warmup schedule
    # needs it once transformers only exposes warmup_steps (>=5 dropped warmup_ratio).
    dpo_global_bs = int(cfg.get("per_device_train_batch_size", 2)) * int(cfg.get("gradient_accumulation_steps", 8))
    if cfg.get("max_steps"):
        cfg["total_train_steps"] = int(cfg["max_steps"])
    else:
        cfg["total_train_steps"] = max(
            1,
            int(
                -(-len(dpo_rows) // max(1, dpo_global_bs))
                * float(cfg.get("num_train_epochs", 2.0))
            ),
        )
    dpo_kwargs = build_compatible_dpo_kwargs(cfg, supported_dpo_params)
    dpo_args = DPOConfig(**dpo_kwargs)
    print(
        f"[TRL DPO] total_steps={cfg['total_train_steps']} "
        f"warmup_steps={getattr(dpo_args, 'warmup_steps', 0)} "
        f"warmup_ratio={getattr(dpo_args, 'warmup_ratio', 0.0)}",
        flush=True,
    )

    trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "ref_model": None,  # PEFT adapter acts as policy while base weights act as implicit reference
        "args": dpo_args,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    out_dir = Path(str(cfg["output_dir"]))
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / ".done").touch()
    print(f"[TRL DPO] Finished training and saved adapter + tokenizer to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
