from __future__ import annotations

from src.training.trl_utils import (
    QWEN_NO_THINK_CHAT_TEMPLATE,
    build_compatible_dpo_kwargs,
    build_compatible_sft_kwargs,
    configure_chatml_tokenizer,
    convert_sharegpt_dpo_rows,
    pack_chatml_sft_rows,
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
        assert -100 in seq["labels"]
        assert 151645 in seq["labels"]


def test_convert_sharegpt_dpo_rows_and_config_builders() -> None:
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

    sft_cfg = build_compatible_sft_kwargs(
        {"output_dir": "out", "max_seq_len": 3072, "max_steps": 70},
        {"output_dir", "max_length", "max_steps", "packing", "bf16", "dataset_kwargs"},
    )
    assert sft_cfg["max_length"] == 3072
    assert sft_cfg["max_steps"] == 70
    assert sft_cfg["packing"] is False

    dpo_cfg = build_compatible_dpo_kwargs(
        {"output_dir": "out_dpo", "beta": 0.1, "max_length": 3072},
        {"output_dir", "beta", "max_length", "bf16", "num_train_epochs"},
    )
    assert dpo_cfg["beta"] == 0.1
    assert dpo_cfg["max_length"] == 3072
