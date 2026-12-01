from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.training.trl_utils import (
    ChatMLPaddingCollator,
    build_compatible_sft_kwargs,
    configure_chatml_tokenizer,
    pack_chatml_sft_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: Single-A800 bf16 LoRA SFT using TRL SFTTrainer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps

    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    model_name = str(cfg["model_name_or_path"])
    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(model_name, trust_remote_code=False))

    max_seq_len = int(cfg.get("max_seq_len", cfg.get("cutoff_len", 3072)))
    raw_rows = read_jsonl(Path(cfg["dataset_path"]))
    packed_rows, pack_stats = pack_chatml_sft_rows(raw_rows, tokenizer=tokenizer, max_seq_len=max_seq_len)
    print(f"[TRL SFT] Packed dataset stats: {pack_stats}", flush=True)
    train_dataset = Dataset.from_list(packed_rows)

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

    supported_sft_params = set(inspect.signature(SFTConfig.__init__).parameters.keys())
    sft_kwargs = build_compatible_sft_kwargs(cfg, supported_sft_params)
    sft_args = SFTConfig(**sft_kwargs)

    collator = ChatMLPaddingCollator(pad_token_id=int(tokenizer.pad_token_id))
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_dataset,
        "peft_config": peft_config,
        "data_collator": collator,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    trainer.train()
    out_dir = Path(str(cfg["output_dir"]))
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"[TRL SFT] Finished training and saved adapter + tokenizer to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
