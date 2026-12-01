from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.formatting.sanity_check import TokenizerLike, build_chatml_ids_and_labels

# Non-thinking ChatML template matching Stage 3a sanity_check.py token-for-token
QWEN_NO_THINK_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)

ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
}


def configure_chatml_tokenizer(tokenizer: Any) -> Any:
    """Enforce non-thinking ChatML template and separate eos (<|im_end|>) from pad (<|endoftext|>)."""
    tokenizer.chat_template = QWEN_NO_THINK_CHAT_TEMPLATE
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if "<|im_end|>" in vocab or tokenizer.convert_tokens_to_ids("<|im_end|>") >= 0:
        tokenizer.eos_token = "<|im_end|>"
    if "<|endoftext|>" in vocab or tokenizer.convert_tokens_to_ids("<|endoftext|>") >= 0:
        tokenizer.pad_token = "<|endoftext|>"
    elif getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def pack_chatml_sft_rows(
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    max_seq_len: int = 3072,
) -> tuple[list[dict[str, list[int]]], dict[str, int]]:
    """Tokenize ShareGPT rows with exact prompt=-100 masking and deterministically pack up to max_seq_len."""
    packed: list[dict[str, list[int]]] = []
    buf_ids: list[int] = []
    buf_labels: list[int] = []
    truncated_rows = 0
    skipped_rows = 0

    for row in rows:
        item = build_chatml_ids_and_labels(row["conversations"], tokenizer)
        ids = item.input_ids
        lbs = item.labels
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len]
            lbs = lbs[:max_seq_len]
            truncated_rows += 1
        if all(x == -100 for x in lbs):
            skipped_rows += 1
            continue

        if buf_ids and len(buf_ids) + len(ids) > max_seq_len:
            packed.append(
                {
                    "input_ids": buf_ids,
                    "labels": buf_labels,
                    "attention_mask": [1] * len(buf_ids),
                }
            )
            buf_ids = []
            buf_labels = []

        buf_ids.extend(ids)
        buf_labels.extend(lbs)

    if buf_ids:
        packed.append(
            {
                "input_ids": buf_ids,
                "labels": buf_labels,
                "attention_mask": [1] * len(buf_ids),
            }
        )

    stats = {
        "input_rows": len(rows),
        "packed_sequences": len(packed),
        "truncated_rows": truncated_rows,
        "skipped_all_masked_rows": skipped_rows,
    }
    return packed, stats


@dataclass
class ChatMLPaddingCollator:
    """Pad variable-length pre-tokenized SFT sequences with pad_token_id and label=-100."""

    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        batch_mask: list[list[int]] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            ids = list(f["input_ids"]) + [self.pad_token_id] * pad_len
            lbs = list(f["labels"]) + [-100] * pad_len
            attn = list(f.get("attention_mask") or [1] * len(f["input_ids"])) + [0] * pad_len
            batch_ids.append(ids)
            batch_labels.append(lbs)
            batch_mask.append(attn)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
        }


def convert_sharegpt_dpo_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert ShareGPT ranking rows into TRL DPOTrainer conversational format."""
    converted: list[dict[str, Any]] = []
    for row in rows:
        prompt_msgs: list[dict[str, str]] = []
        for m in row.get("conversations", []):
            raw_role = str(m.get("from") or m.get("role") or "").lower()
            role = ROLE_MAP.get(raw_role, raw_role)
            content = str(m.get("value") if "value" in m else m.get("content", ""))
            prompt_msgs.append({"role": role, "content": content})

        chosen_raw = row["chosen"]
        rejected_raw = row["rejected"]
        chosen_val = str(chosen_raw.get("value") if isinstance(chosen_raw, dict) else chosen_raw)
        rejected_val = str(rejected_raw.get("value") if isinstance(rejected_raw, dict) else rejected_raw)

        converted.append(
            {
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": chosen_val}],
                "rejected": [{"role": "assistant", "content": rejected_val}],
            }
        )
    return converted


def build_compatible_sft_kwargs(cfg: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    """Build TRL SFTConfig kwargs compatible across TRL versions for pre-tokenized packed datasets."""
    max_len = int(cfg.get("max_seq_len", cfg.get("cutoff_len", 3072)))
    raw: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "learning_rate": float(cfg.get("learning_rate", 1e-4)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 4)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.05)),
        "bf16": bool(cfg.get("bf16", True)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "seed": int(cfg.get("seed", 42)),
        "packing": False,  # Already packed deterministically with exact prompt=-100 mask
        "max_length": max_len,
        "max_seq_length": max_len,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "remove_unused_columns": True,
        "report_to": "none",
    }
    if cfg.get("max_steps") is not None and int(cfg["max_steps"]) > 0:
        raw["max_steps"] = int(cfg["max_steps"])
    else:
        raw["num_train_epochs"] = float(cfg.get("num_train_epochs", 2.0))
    return {k: v for k, v in raw.items() if k in supported_params}


def build_compatible_dpo_kwargs(cfg: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    """Build TRL DPOConfig kwargs compatible across TRL versions."""
    max_len = int(cfg.get("max_length", cfg.get("cutoff_len", 3072)))
    raw: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "beta": float(cfg.get("beta", cfg.get("pref_beta", 0.1))),
        "loss_type": str(cfg.get("loss_type", cfg.get("pref_loss", "sigmoid"))),
        "learning_rate": float(cfg.get("learning_rate", 5e-6)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 8)),
        "num_train_epochs": float(cfg.get("num_train_epochs", 2.0)),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "warmup_ratio": float(cfg.get("warmup_ratio", 0.1)),
        "bf16": bool(cfg.get("bf16", True)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        "max_length": max_len,
        "max_prompt_length": int(cfg.get("max_prompt_length", 1536)),
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "seed": int(cfg.get("seed", 42)),
        "report_to": "none",
    }
    if cfg.get("max_steps") is not None and int(cfg["max_steps"]) > 0:
        raw["max_steps"] = int(cfg["max_steps"])
    return {k: v for k, v in raw.items() if k in supported_params}
