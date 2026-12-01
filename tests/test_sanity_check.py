from __future__ import annotations

from typing import ClassVar

import pytest

from src.formatting.sanity_check import (
    SanityCheckConfig,
    SanityCheckError,
    build_chatml_ids_and_labels,
    run_blocking_sanity_check,
)


class MockQwenTokenizer:
    bos_token_id = None
    eos_token_id = 151643
    _special: ClassVar[dict[str, int]] = {"<|im_start|>": 151644, "<|im_end|>": 151645}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sp_id in self._special.items():
                if text.startswith(sp, i):
                    ids.append(sp_id)
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            j = i
            while j < len(text) and not any(text.startswith(sp, j) for sp in self._special) and not text[j].isspace():
                j += 1
            if j == i:
                ids.append(10 + (ord(text[i]) % 50))
                i += 1
            else:
                ids.append(100 + (abs(hash(text[i:j])) % 10000))
                i = j
        return ids


def _sample_row(user: str = "Write add(a, b).", asst: str = "```python\ndef add(a, b):\n    return a + b\n```") -> dict:
    return {
        "sample_id": "s1",
        "conversations": [
            {"from": "system", "value": "You are a helpful assistant."},
            {"from": "human", "value": user},
            {"from": "gpt", "value": asst},
        ],
    }


def test_build_chatml_ids_and_labels_masks_prompt_and_supervises_im_end() -> None:
    tok = MockQwenTokenizer()
    item = build_chatml_ids_and_labels(_sample_row()["conversations"], tok)
    assert item.prompt_len > 0
    assert all(lb == -100 for lb in item.labels[: item.prompt_len])
    assert item.im_end_id == 151645
    assert item.input_ids[item.assistant_im_end_index] == 151645
    assert item.labels[item.assistant_im_end_index] == 151645


def test_blocking_sanity_check_passes_clean_and_blocks_bad_truncation() -> None:
    tok = MockQwenTokenizer()
    rows = [_sample_row() for _ in range(10)]
    report = run_blocking_sanity_check(
        arm_name="exp2b_mix_2k",
        rows=rows,
        tokenizer=tok,
        config=SanityCheckConfig(max_seq_len=2048, max_truncation_rate=0.02),
    )
    assert report["passed"] is True
    assert report["im_end_supervised_rate"] == 1.0
    assert report["truncation_rate"] == 0.0

    # Inject overly long sequence exceeding max_seq_len=32 to verify blocking assertion
    long_rows = [_sample_row(asst=" ".join(["token"] * 60)) for _ in range(5)]
    with pytest.raises(SanityCheckError, match="Truncation|P99"):
        run_blocking_sanity_check(
            arm_name="bad_arm",
            rows=long_rows,
            tokenizer=tok,
            config=SanityCheckConfig(max_seq_len=32, max_truncation_rate=0.02),
        )


def test_build_chatml_rejects_multi_turn_instead_of_silently_dropping_history() -> None:
    tok = MockQwenTokenizer()
    multi_turn = [
        {"from": "system", "value": "Sys"},
        {"from": "human", "value": "Turn 1"},
        {"from": "gpt", "value": "Ans 1"},
        {"from": "human", "value": "Turn 2"},
        {"from": "gpt", "value": "Ans 2"},
    ]
    with pytest.raises(SanityCheckError, match="Single-turn"):
        build_chatml_ids_and_labels(multi_turn, tok)
