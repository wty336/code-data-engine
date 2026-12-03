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
    buf_doc_lengths: list[int] = []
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
                    "doc_lengths": buf_doc_lengths,
                }
            )
            buf_ids = []
            buf_labels = []
            buf_doc_lengths = []

        buf_ids.extend(ids)
        buf_labels.extend(lbs)
        buf_doc_lengths.append(len(ids))

    if buf_ids:
        packed.append(
            {
                "input_ids": buf_ids,
                "labels": buf_labels,
                "attention_mask": [1] * len(buf_ids),
                "doc_lengths": buf_doc_lengths,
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
    """Pad variable-length pre-tokenized SFT sequences with pad_token_id and label=-100.

    When packed sequences include ``doc_lengths`` (and ``isolate_packed_attention`` is True), emits
    a 4D block-diagonal causal ``attention_mask`` and per-document ``position_ids`` so packed
    conversations under SDPA never attend across conversation boundaries or share stale RoPE offsets.
    """

    pad_token_id: int
    isolate_packed_attention: bool = True
    mask_dtype: Any = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        use_doc_isolation = self.isolate_packed_attention and all(
            f.get("doc_lengths") for f in features
        )

        if not use_doc_isolation:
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

        dtype = self.mask_dtype if self.mask_dtype is not None else torch.bfloat16
        min_val = torch.finfo(dtype).min
        mask4d = torch.full((len(features), 1, max_len, max_len), min_val, dtype=dtype)
        batch_pos: list[list[int]] = []

        for row_idx, f in enumerate(features):
            seq_len = len(f["input_ids"])
            pad_len = max_len - seq_len
            doc_lengths = [int(x) for x in f["doc_lengths"]]
            if sum(doc_lengths) != seq_len:
                raise ValueError(
                    f"doc_lengths sum {sum(doc_lengths)} != sequence length {seq_len}"
                )
            batch_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_len)
            batch_labels.append(list(f["labels"]) + [-100] * pad_len)

            pos: list[int] = []
            offset = 0
            for dl in doc_lengths:
                pos.extend(range(dl))
                tril = torch.tril(torch.ones((dl, dl), dtype=torch.bool))
                mask4d[row_idx, 0, offset : offset + dl, offset : offset + dl] = torch.where(
                    tril, torch.tensor(0.0, dtype=dtype), min_val
                )
                offset += dl
            pos.extend([0] * pad_len)
            batch_pos.append(pos)

        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": mask4d,
            "position_ids": torch.tensor(batch_pos, dtype=torch.long),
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


class TRLCompatError(RuntimeError):
    """Raised when the installed TRL/transformers version cannot honour a critical training switch.

    The compatibility layer filters kwargs by ``inspect.signature`` because the TRL API moves
    between releases. Filtering convenience keys (``report_to``, ``save_total_limit``) is fine,
    but silently dropping a key that determines *training semantics* — the pre-tokenized-dataset
    bypass, the warmup schedule, the prompt/completion length caps — produces a run that finishes
    successfully while measuring something nobody asked for. Those keys therefore fail loudly.
    """


# Keys that change what the model is optimised on, as opposed to how the run is logged.
CRITICAL_SFT_SWITCHES: tuple[str, ...] = ("skip_prepare_dataset", "warmup_ratio|warmup_steps")
CRITICAL_DPO_SWITCHES: tuple[str, ...] = ("max_prompt_length", "warmup_ratio|warmup_steps")

# ``max_length`` was renamed to ``max_seq_length`` in parts of the TRL SFT API; accept either.
_MAX_LEN_ALIASES: tuple[str, ...] = ("max_length", "max_seq_length")


def _filter_supported(raw: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    return {k: v for k, v in raw.items() if k in supported_params}


def _resolve_warmup(
    cfg: dict[str, Any],
    total_steps: int,
    default_ratio: float,
    supported_params: set[str],
) -> dict[str, int | float]:
    """Emit whichever warmup knob the installed transformers still accepts.

    transformers >= 5 removed ``warmup_ratio`` from ``TrainingArguments`` in favour of
    ``warmup_steps`` only. Emitting the ratio alone therefore becomes a silent no-op: the cosine
    schedule starts at full learning rate on step 0, which is exactly the wrong shape for a
    70-step LoRA run. We always compute the step count when the total is known, emit every key
    that is supported, and refuse to continue when none survives.
    """
    ratio = float(cfg.get("warmup_ratio", default_ratio))
    explicit_steps = int(cfg.get("warmup_steps", 0) or 0)
    total = int(total_steps or 0)

    steps = explicit_steps
    if steps <= 0 and total > 0:
        steps = max(1, round(ratio * total))

    emitted: dict[str, int | float] = {}
    if "warmup_ratio" in supported_params:
        emitted["warmup_ratio"] = ratio
    if "warmup_steps" in supported_params and steps > 0:
        emitted["warmup_steps"] = steps
    if not emitted:
        raise TRLCompatError(
            "Neither 'warmup_ratio' nor 'warmup_steps' is accepted by the installed "
            f"transformers/TRL (supported warmup keys: "
            f"{sorted(k for k in supported_params if 'warm' in k)}). "
            "Refusing to train with warmup silently disabled."
        )
    if "warmup_ratio" not in emitted and steps <= 0:
        raise TRLCompatError(
            "The installed transformers only supports 'warmup_steps', but the total step count is "
            "unknown. Set 'max_steps' in the train config (or pass an explicit 'warmup_steps')."
        )
    return emitted


def _require_max_length(out: dict[str, Any], max_len: int, supported_params: set[str]) -> None:
    if any(alias in out for alias in _MAX_LEN_ALIASES):
        return
    raise TRLCompatError(
        f"Neither {' nor '.join(_MAX_LEN_ALIASES)} is accepted by the installed TRL SFTConfig; "
        f"cannot enforce cutoff_len={max_len}. Supported keys: "
        f"{sorted(k for k in supported_params if 'len' in k or 'seq' in k)}"
    )


def build_compatible_sft_kwargs(
    cfg: dict[str, Any],
    supported_params: set[str],
    trainer_params: set[str] | None = None,
) -> dict[str, Any]:
    """Build TRL SFTConfig kwargs compatible across TRL versions for pre-tokenized packed datasets.

    Args:
        cfg: merged train config (YAML plus CLI overrides plus ``total_train_steps``).
        supported_params: ``inspect.signature(SFTConfig.__init__).parameters``.
        trainer_params: ``inspect.signature(SFTTrainer.__init__).parameters`` when known. Used to
            decide where ``skip_prepare_dataset`` has to be passed in this TRL version.

    Raises:
        TRLCompatError: if the pre-tokenized-dataset bypass, the warmup schedule, or the length
            cap cannot be expressed. A silent drop here is the difference between training on the
            packed ``-100``-masked data and training on something else entirely.
    """
    max_len = int(cfg.get("max_seq_len", cfg.get("cutoff_len", 3072)))
    total_steps = int(cfg.get("max_steps") or cfg.get("total_train_steps") or 0)

    raw: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "learning_rate": float(cfg.get("learning_rate", 1e-4)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 4)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 4)),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "bf16": bool(cfg.get("bf16", True)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        # Reentrant checkpointing rebuilds the graph inside backward and then trips
        # "expected to mark a variable ready only once" on Qwen3's tied embeddings. The
        # non-reentrant path checkpoints the same blocks without the nested backward.
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": int(cfg.get("logging_steps", 10)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "seed": int(cfg.get("seed", 42)),
        "packing": False,  # Already packed deterministically with exact prompt=-100 mask
        "max_length": max_len,
        "max_seq_length": max_len,
        # Top-level in modern TRL; also kept under dataset_kwargs for the releases that read it
        # from there. Exactly one of the two paths has to take effect — asserted after Trainer init.
        "skip_prepare_dataset": True,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        # PeftModel hides the base model forward signature, so transformers cannot infer label_names
        # and defaults to [] -- and with remove_unused_columns=True that silently drops the `labels`
        # column before the collator runs (KeyError: 'labels'). The packed dataset already carries
        # exactly input_ids/labels/attention_mask, so keep every column and declare labels explicitly.
        "label_names": ["labels"],
        "remove_unused_columns": False,
        "report_to": "none",
    }
    if cfg.get("max_steps") is not None and int(cfg["max_steps"]) > 0:
        raw["max_steps"] = int(cfg["max_steps"])
    else:
        raw["num_train_epochs"] = float(cfg.get("num_train_epochs", 2.0))

    out = _filter_supported(raw, supported_params)
    out.update(_resolve_warmup(cfg, total_steps, 0.05, supported_params))
    _require_max_length(out, max_len, supported_params)

    skip_supported_at_config = "skip_prepare_dataset" in out
    skip_supported_at_trainer = bool(trainer_params) and "skip_prepare_dataset" in trainer_params
    # TRL <= 0.16 spells the same bypass as dataset_kwargs={"skip_prepare_dataset": True}, taken
    # either by the config object or by the trainer.
    skip_supported_legacy = "dataset_kwargs" in out or (
        bool(trainer_params) and "dataset_kwargs" in trainer_params
    )
    if not (skip_supported_at_config or skip_supported_at_trainer or skip_supported_legacy):
        raise TRLCompatError(
            "This TRL version accepts 'skip_prepare_dataset' neither as an SFTConfig field, nor as "
            "an SFTTrainer argument, nor inside dataset_kwargs, so the pre-tokenized packed dataset "
            "(input_ids/labels/attention_mask with prompt=-100) cannot bypass "
            "SFTTrainer._prepare_dataset. Pin trl>=0.17 in requirements-train.txt before training."
        )
    return out


def resolve_sft_skip_prepare(sft_kwargs: dict[str, Any], trainer_params: set[str]) -> tuple[dict[str, Any], str]:
    """Return (extra_trainer_kwargs, path_label) so skip_prepare_dataset never lands on an unknown kwarg."""
    if "skip_prepare_dataset" in sft_kwargs:
        return {}, "config"
    if "dataset_kwargs" in sft_kwargs:
        return {}, "config.dataset_kwargs"
    if "skip_prepare_dataset" in trainer_params:
        return {"skip_prepare_dataset": True}, "trainer"
    if "dataset_kwargs" in trainer_params:
        return {"dataset_kwargs": {"skip_prepare_dataset": True}}, "trainer.dataset_kwargs"
    raise TRLCompatError(
        "Neither SFTConfig nor SFTTrainer accepts skip_prepare_dataset / dataset_kwargs in this TRL version."
    )


def assert_sft_bypass_active(trainer_args: Any, skip_prepare_path: str) -> None:
    """Directly verify that the resolved skip_prepare_dataset flag landed on trainer.args."""
    if skip_prepare_path == "config":
        if not getattr(trainer_args, "skip_prepare_dataset", False):
            raise TRLCompatError(
                "skip_prepare_path='config' was selected, yet trainer.args.skip_prepare_dataset is False."
            )
    elif skip_prepare_path == "config.dataset_kwargs":
        dk = getattr(trainer_args, "dataset_kwargs", None) or {}
        if not dk.get("skip_prepare_dataset"):
            raise TRLCompatError(
                "skip_prepare_path='config.dataset_kwargs' was selected, yet "
                "trainer.args.dataset_kwargs['skip_prepare_dataset'] is not True."
            )
    elif skip_prepare_path not in ("trainer", "trainer.dataset_kwargs"):
        raise TRLCompatError(f"Unknown skip_prepare_path: {skip_prepare_path!r}")


def build_compatible_dpo_kwargs(cfg: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    """Build TRL DPOConfig kwargs compatible across TRL versions."""
    max_len = int(cfg.get("max_length", cfg.get("cutoff_len", 3072)))
    total_steps = int(cfg.get("max_steps") or cfg.get("total_train_steps") or 0)
    raw: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "beta": float(cfg.get("beta", cfg.get("pref_beta", 0.1))),
        "loss_type": str(cfg.get("loss_type", cfg.get("pref_loss", "sigmoid"))),
        "learning_rate": float(cfg.get("learning_rate", 5e-6)),
        "per_device_train_batch_size": int(cfg.get("per_device_train_batch_size", 2)),
        "gradient_accumulation_steps": int(cfg.get("gradient_accumulation_steps", 8)),
        "num_train_epochs": float(cfg.get("num_train_epochs", 2.0)),
        "lr_scheduler_type": str(cfg.get("lr_scheduler_type", "cosine")),
        "bf16": bool(cfg.get("bf16", True)),
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        # Same reentrant-backward failure as SFT/GRPO; see build_compatible_sft_kwargs.
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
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

    out = _filter_supported(raw, supported_params)
    out.update(_resolve_warmup(cfg, total_steps, 0.1, supported_params))
    if "max_prompt_length" not in out:
        raise TRLCompatError(
            "This TRL DPOConfig has no 'max_prompt_length'; prompt truncation would fall back to "
            "an unknown default and 'chosen'/'rejected' would be compared over different prefixes. "
            "Pin trl>=0.17 or map the cap explicitly."
        )
    return out
