from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from src.training.trl_utils import (
    QWEN_NO_THINK_CHAT_TEMPLATE,
    ChatMLPaddingCollator,
    TRLCompatError,
    assert_sft_bypass_active,
    build_compatible_dpo_kwargs,
    build_compatible_sft_kwargs,
    configure_chatml_tokenizer,
    convert_sharegpt_dpo_rows,
    pack_chatml_sft_rows,
    resolve_sft_skip_prepare,
)
from tests.test_sanity_check import MockQwenTokenizer


class MockHFTokenizer(MockQwenTokenizer):
    eos_token = "<|endoftext|>"
    pad_token = None
    pad_token_id = None
    chat_template = "<think>\n</think>"

    def get_vocab(self) -> dict[str, int]:
        return {"<|endoftext|>": 151643, "<|im_start|>": 151644, "<|im_end|>": 151645}


def test_configure_chatml_tokenizer_sets_no_think_and_separates_eos_pad() -> None:
    tok = configure_chatml_tokenizer(MockHFTokenizer())
    assert tok.chat_template == QWEN_NO_THINK_CHAT_TEMPLATE
    assert "<think>" not in tok.chat_template
    assert tok.eos_token == "<|im_end|>"
    assert tok.pad_token == "<|endoftext|>"


def test_pack_chatml_sft_rows_preserves_prompt_mask_and_im_end_supervision() -> None:
    tok = MockQwenTokenizer()
    rows = [
        {
            "sample_id": f"s_{i}",
            "conversations": [
                {"from": "system", "value": "System prompt."},
                {"from": "human", "value": f"Write fn_{i}."},
                {"from": "gpt", "value": f"```python\ndef fn_{i}():\n    return {i}\n```"},
            ],
        }
        for i in range(4)
    ]
    packed, stats = pack_chatml_sft_rows(rows, tok, max_seq_len=120)
    assert stats["input_rows"] == 4
    assert 1 <= stats["packed_sequences"] <= 4
    assert stats["truncated_rows"] == 0
    for seq in packed:
        assert len(seq["input_ids"]) <= 120
        assert len(seq["input_ids"]) == len(seq["labels"]) == len(seq["attention_mask"])
        assert sum(seq["doc_lengths"]) == len(seq["input_ids"])
        assert -100 in seq["labels"]
        assert 151645 in seq["labels"]


def test_padding_collator_builds_block_diagonal_mask_and_reset_positions() -> None:
    torch = pytest.importorskip("torch")
    collator = ChatMLPaddingCollator(pad_token_id=0, mask_dtype=torch.float32)
    batch = collator(
        [
            {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, 2, 3, -100, 5], "doc_lengths": [3, 2]},
            {"input_ids": [6, 7, 8], "labels": [-100, 7, 8], "doc_lengths": [3]},
        ]
    )
    assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1], [0, 1, 2, 0, 0]]
    mask = batch["attention_mask"]
    assert mask.shape == (2, 1, 5, 5)
    # Row 0: doc 1 (3..4) must NOT attend to doc 0 (0..2)
    assert float(mask[0, 0, 3, 0]) < -1e10
    assert float(mask[0, 0, 4, 2]) < -1e10
    assert float(mask[0, 0, 4, 3]) == 0.0
    # Upper triangle within doc 0 is masked
    assert float(mask[0, 0, 0, 1]) < -1e10
    # Row 1: padding columns (3..4) masked from real tokens
    assert float(mask[1, 0, 2, 3]) < -1e10
    assert float(mask[1, 0, 2, 1]) == 0.0


def test_convert_sharegpt_dpo_rows() -> None:
    raw = [
        {
            "slot_id": "rl_1",
            "conversations": [
                {"from": "system", "value": "Sys"},
                {"from": "human", "value": "Prompt"},
            ],
            "chosen": {"from": "gpt", "value": "Good"},
            "rejected": {"from": "gpt", "value": "Bad"},
        }
    ]
    converted = convert_sharegpt_dpo_rows(raw)
    assert converted == [
        {
            "prompt": [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Prompt"}],
            "chosen": [{"role": "assistant", "content": "Good"}],
            "rejected": [{"role": "assistant", "content": "Bad"}],
        }
    ]


# Signatures below mirror the real TRL/transformers surface at the pinned versions, so the
# compatibility layer is tested against what it will actually meet on the server rather than
# against a hand-written set that can never disagree with it.

TRANSFORMERS_4_SFT_PARAMS = {
    "output_dir", "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
    "lr_scheduler_type", "warmup_ratio", "bf16", "gradient_checkpointing", "logging_steps",
    "save_steps", "save_total_limit", "seed", "packing", "max_length", "max_seq_length",
    "max_steps", "num_train_epochs", "remove_unused_columns", "report_to", "dataset_kwargs",
}
# transformers>=5 dropped warmup_ratio from TrainingArguments; only warmup_steps remains.
TRANSFORMERS_5_SFT_PARAMS = (TRANSFORMERS_4_SFT_PARAMS | {"warmup_steps", "skip_prepare_dataset"}) - {
    "warmup_ratio",
    "dataset_kwargs",
}


def test_sft_kwargs_keep_skip_prepare_dataset_at_top_level() -> None:
    cfg = {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70}
    kwargs = build_compatible_sft_kwargs(cfg, TRANSFORMERS_5_SFT_PARAMS, trainer_params=set())
    assert kwargs["skip_prepare_dataset"] is True
    assert kwargs["max_length"] == 3072
    assert kwargs["packing"] is False
    assert kwargs["max_steps"] == 70


def test_sft_kwargs_use_legacy_dataset_kwargs_on_old_trl() -> None:
    """TRL 0.17 carries the bypass inside SFTConfig.dataset_kwargs; trainer must NOT receive dataset_kwargs."""
    cfg = {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70, "warmup_ratio": 0.05}
    kwargs = build_compatible_sft_kwargs(cfg, TRANSFORMERS_4_SFT_PARAMS, trainer_params=set())
    assert kwargs["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert "skip_prepare_dataset" not in kwargs  # not a config field in that release
    assert kwargs["warmup_ratio"] == 0.05
    extra, path_label = resolve_sft_skip_prepare(kwargs, trainer_params={"model", "args", "train_dataset"})
    assert extra == {}
    assert path_label == "config.dataset_kwargs"

    class Args017:
        dataset_kwargs = kwargs["dataset_kwargs"]

    assert_sft_bypass_active(Args017(), "config.dataset_kwargs")

    class BrokenArgs:
        skip_prepare_dataset = False
        dataset_kwargs = None

    with pytest.raises(TRLCompatError):
        assert_sft_bypass_active(BrokenArgs(), "config")
    with pytest.raises(TRLCompatError):
        assert_sft_bypass_active(BrokenArgs(), "config.dataset_kwargs")


def test_sft_kwargs_convert_warmup_ratio_to_steps_when_ratio_is_gone() -> None:
    """transformers>=5 rejects warmup_ratio; without the conversion warmup silently becomes 0."""
    cfg = {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70, "warmup_ratio": 0.05}
    kwargs = build_compatible_sft_kwargs(cfg, TRANSFORMERS_5_SFT_PARAMS, trainer_params=set())
    assert "warmup_ratio" not in kwargs
    assert kwargs["warmup_steps"] == 4  # round(0.05 * 70)
    assert kwargs["skip_prepare_dataset"] is True


def test_sft_kwargs_derive_warmup_steps_from_epoch_budget() -> None:
    cfg = {
        "output_dir": "out",
        "max_seq_len": 3072,
        "num_train_epochs": 2.0,
        "total_train_steps": 143,  # supplied by run_sft from the packed dataset
        "warmup_ratio": 0.05,
    }
    kwargs = build_compatible_sft_kwargs(cfg, TRANSFORMERS_5_SFT_PARAMS, trainer_params=set())
    assert kwargs["warmup_steps"] == 7  # round(0.05 * 143)
    assert kwargs["num_train_epochs"] == 2.0


def test_sft_kwargs_fall_back_to_trainer_level_skip_prepare_dataset() -> None:
    params = TRANSFORMERS_4_SFT_PARAMS - {"dataset_kwargs"}
    kwargs = build_compatible_sft_kwargs(
        {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70},
        params,
        trainer_params={"skip_prepare_dataset"},
    )
    assert "skip_prepare_dataset" not in kwargs  # passed to SFTTrainer instead
    assert "dataset_kwargs" not in kwargs


def test_sft_kwargs_refuse_to_train_without_the_pretokenized_bypass() -> None:
    params = TRANSFORMERS_4_SFT_PARAMS - {"dataset_kwargs"}
    with pytest.raises(TRLCompatError, match="skip_prepare_dataset"):
        build_compatible_sft_kwargs(
            {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70},
            params,
            trainer_params=set(),
        )


def test_sft_kwargs_refuse_to_train_with_warmup_disabled() -> None:
    params = TRANSFORMERS_4_SFT_PARAMS - {"warmup_ratio"}
    with pytest.raises(TRLCompatError, match="warmup"):
        build_compatible_sft_kwargs({"output_dir": "out", "max_steps": 70}, params, trainer_params=set())


def test_sft_kwargs_refuse_unknown_sequence_length_cap() -> None:
    params = TRANSFORMERS_4_SFT_PARAMS - {"max_length", "max_seq_length"}
    with pytest.raises(TRLCompatError, match="max_length"):
        build_compatible_sft_kwargs(
            {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70},
            params,
            trainer_params={"skip_prepare_dataset"},
        )


def test_dpo_kwargs_keep_beta_and_prompt_cap() -> None:
    dpo_params = {
        "output_dir", "beta", "loss_type", "learning_rate", "per_device_train_batch_size",
        "gradient_accumulation_steps", "num_train_epochs", "lr_scheduler_type", "warmup_steps",
        "bf16", "gradient_checkpointing", "max_length", "max_prompt_length", "logging_steps",
        "save_steps", "save_total_limit", "seed", "report_to",
    }
    cfg = {"output_dir": "out_dpo", "beta": 0.1, "max_length": 3072, "total_train_steps": 100}
    dpo_cfg = build_compatible_dpo_kwargs(cfg, dpo_params)
    assert dpo_cfg["beta"] == 0.1
    assert dpo_cfg["max_length"] == 3072
    assert dpo_cfg["max_prompt_length"] == 1536
    assert dpo_cfg["warmup_steps"] == 10  # round(0.1 * 100)


def test_dpo_kwargs_refuse_missing_prompt_cap() -> None:
    with pytest.raises(TRLCompatError, match="max_prompt_length"):
        build_compatible_dpo_kwargs(
            {"output_dir": "out_dpo", "total_train_steps": 100},
            {"output_dir", "beta", "max_length", "warmup_steps"},
        )


def test_real_trl_signatures_honour_the_contract_when_trl_is_installed() -> None:
    """Runs only where TRL exists; guards against the fake-supported-set self-deception."""
    trl = pytest.importorskip("trl")
    from trl import GRPOConfig, SFTConfig, SFTTrainer

    from src.evaluation.grpo_reward import build_compatible_grpo_kwargs

    sft_kwargs = build_compatible_sft_kwargs(
        {"output_dir": "/tmp/x", "max_steps": 70, "warmup_ratio": 0.05, "max_seq_len": 3072},
        set(inspect.signature(SFTConfig.__init__).parameters),
        set(inspect.signature(SFTTrainer.__init__).parameters),
    )
    # On trl 0.18.2 the flag lives in config.dataset_kwargs rather than on SFTTrainer.__init__, so
    # assert the resolver picked a real path and that assert_sft_bypass_active accepts it there.
    _, where = resolve_sft_skip_prepare(
        sft_kwargs, set(inspect.signature(SFTTrainer.__init__).parameters)
    )
    assert where in {"config", "config.dataset_kwargs", "trainer", "trainer.dataset_kwargs"}
    assert_sft_bypass_active(
        SimpleNamespace(
            skip_prepare_dataset=sft_kwargs.get("skip_prepare_dataset", False),
            dataset_kwargs=sft_kwargs.get("dataset_kwargs") or {},
        ),
        where,
    )
    assert sft_kwargs.get("warmup_steps", 0) > 0 or sft_kwargs.get("warmup_ratio", 0) > 0, trl.__version__

    grpo_kwargs = build_compatible_grpo_kwargs(
        {
            "output_dir": "/tmp/y",
            "max_steps": 120,
            "num_generations": 8,
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 4,
            "generation_batch_size": 32,
            "use_vllm": False,
            "beta": 0.04,
        },
        set(inspect.signature(GRPOConfig.__init__).parameters),
    )
    assert grpo_kwargs.get("max_completion_length") or grpo_kwargs.get("max_new_tokens")
    assert grpo_kwargs.get("generation_batch_size") or grpo_kwargs.get("steps_per_generation")


def test_sft_kwargs_declare_label_names_so_peft_does_not_strip_labels() -> None:
    """PeftModel hides the base forward signature; without label_names the labels column is dropped."""
    supported = {
        "output_dir", "learning_rate", "per_device_train_batch_size", "gradient_accumulation_steps",
        "lr_scheduler_type", "bf16", "gradient_checkpointing", "logging_steps", "save_steps",
        "save_total_limit", "seed", "packing", "max_length", "max_seq_length", "skip_prepare_dataset",
        "dataset_kwargs", "remove_unused_columns", "report_to", "label_names", "max_steps",
        "warmup_steps", "warmup_ratio",
    }
    kwargs = build_compatible_sft_kwargs(
        {"output_dir": "/tmp/x", "max_steps": 10, "warmup_ratio": 0.05},
        supported,
        {"dataset_kwargs"},
    )
    assert kwargs["label_names"] == ["labels"]
    # The labels column survives only because column pruning is off for the pre-tokenized dataset.
    assert kwargs["remove_unused_columns"] is False
