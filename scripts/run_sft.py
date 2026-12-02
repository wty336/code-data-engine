from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.training.trl_utils import (
    ChatMLPaddingCollator,
    TRLCompatError,
    assert_sft_bypass_active,
    build_compatible_sft_kwargs,
    configure_chatml_tokenizer,
    pack_chatml_sft_rows,
    resolve_sft_skip_prepare,
)

EXPECTED_TRAIN_COLUMNS = ["input_ids", "labels", "attention_mask", "doc_lengths"]


def estimate_total_train_steps(packed_sequence_count: int, global_batch_size: int, num_train_epochs: float) -> int:
    """Optimizer steps the run will take when it is bounded by epochs rather than by max_steps."""
    per_epoch = math.ceil(packed_sequence_count / max(1, global_batch_size))
    return max(1, math.ceil(per_epoch * float(num_train_epochs)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: Single-A800 bf16 LoRA SFT using TRL SFTTrainer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps (use 2 for a smoke run)")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint-* in output_dir")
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
    if (model_name.startswith("checkpoints/") or model_name.startswith("./checkpoints/")) and not Path(model_name).exists():
        raise SystemExit(
            f"Initialized base checkpoint missing: {model_name}. "
            "Export it first via: python scripts/export_base_nothink.py "
            f"--output-dir {model_name} --init-chatml-embeddings"
        )
    tokenizer = configure_chatml_tokenizer(AutoTokenizer.from_pretrained(model_name, trust_remote_code=False))

    max_seq_len = int(cfg.get("max_seq_len", cfg.get("cutoff_len", 3072)))
    raw_rows = read_jsonl(Path(cfg["dataset_path"]))
    if not raw_rows:
        raise SystemExit(f"SFT dataset is empty: {cfg['dataset_path']}")
    packed_rows, pack_stats = pack_chatml_sft_rows(raw_rows, tokenizer=tokenizer, max_seq_len=max_seq_len)
    if not packed_rows:
        raise SystemExit(f"Packing produced 0 sequences from {len(raw_rows)} rows; check the dataset.")
    print(f"[TRL SFT] Packed dataset stats: {pack_stats}", flush=True)
    train_dataset = Dataset.from_list(packed_rows)

    # The warmup schedule needs a total step count: with max_steps we know it, decoupled from
    # epochs we derive it from the packed dataset so that warmup_ratio can still be honoured on
    # transformers>=5 (which only accepts warmup_steps).
    global_bs = int(cfg.get("per_device_train_batch_size", 4)) * int(cfg.get("gradient_accumulation_steps", 4))
    if cfg.get("max_steps"):
        total_train_steps = int(cfg["max_steps"])
        schedule = f"max_steps={total_train_steps}"
    else:
        total_train_steps = estimate_total_train_steps(len(packed_rows), global_bs, float(cfg.get("num_train_epochs", 2.0)))
        schedule = f"num_train_epochs={cfg.get('num_train_epochs', 2.0)} -> ~{total_train_steps} steps"
    cfg["total_train_steps"] = total_train_steps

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
    trainer_params = set(inspect.signature(SFTTrainer.__init__).parameters.keys())
    sft_kwargs = build_compatible_sft_kwargs(cfg, supported_sft_params, trainer_params)
    sft_args = SFTConfig(**sft_kwargs)

    collator = ChatMLPaddingCollator(
        pad_token_id=int(tokenizer.pad_token_id),
        mask_dtype=torch.bfloat16 if bool(cfg.get("bf16", True)) else torch.float32,
    )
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
    extra_trainer_kwargs, skip_prepare_path = resolve_sft_skip_prepare(sft_kwargs, trainer_params)
    trainer_kwargs.update(extra_trainer_kwargs)

    trainer = SFTTrainer(**trainer_kwargs)

    # Hard evidence that the pre-tokenized path actually took effect. Without these three checks a
    # silent API drift turns the packed prompt=-100 dataset into something SFTTrainer re-tokenizes.
    assert_sft_bypass_active(trainer.args, skip_prepare_path)
    observed_columns = list(trainer.train_dataset.column_names)
    if observed_columns != EXPECTED_TRAIN_COLUMNS:
        raise TRLCompatError(
            "train_dataset columns changed after SFTTrainer init: expected "
            f"{EXPECTED_TRAIN_COLUMNS}, got {observed_columns}. The pre-tokenized dataset was "
            "re-prepared, so prompt masking and packing are no longer in effect."
        )
    if len(trainer.train_dataset) != len(packed_rows):
        raise TRLCompatError(
            f"train_dataset length changed after SFTTrainer init: {len(trainer.train_dataset)} != "
            f"{len(packed_rows)}. SFTTrainer re-processed the packed dataset."
        )

    warmup_steps = int(getattr(trainer.args, "warmup_steps", 0) or 0)
    warmup_ratio = float(getattr(trainer.args, "warmup_ratio", 0.0) or 0.0)
    if warmup_steps <= 0 and warmup_ratio <= 0:
        raise TRLCompatError("Both warmup_steps and warmup_ratio resolved to 0; refusing to train without warmup.")

    print(
        f"[TRL SFT] schedule=({schedule}) packed={len(packed_rows)} global_bs={global_bs} "
        f"warmup_steps={warmup_steps} warmup_ratio={warmup_ratio} max_length={getattr(trainer.args, 'max_length', 'n/a')} "
        f"skip_prepare_dataset={skip_prepare_path}",
        flush=True,
    )

    trainer.train(resume_from_checkpoint=True if args.resume else None)

    out_dir = Path(str(cfg["output_dir"]))
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    (out_dir / "train_meta.json").write_text(
        json.dumps(
            {
                "stage": "sft",
                "config": str(args.config),
                "pack_stats": pack_stats,
                "packed_sequences": len(packed_rows),
                "global_batch_size": global_bs,
                "max_steps": cfg.get("max_steps"),
                "num_train_epochs": cfg.get("num_train_epochs"),
                "total_train_steps": total_train_steps,
                "epochs_equivalent": round(total_train_steps * global_bs / max(len(packed_rows), 1), 3),
                "resumed": bool(args.resume),
                "seed": seed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (out_dir / ".done").touch()
    print(f"[TRL SFT] Finished training and saved adapter + tokenizer to {out_dir}", flush=True)


if __name__ == "__main__":
    main()