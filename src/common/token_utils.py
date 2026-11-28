from __future__ import annotations

import re
from typing import Any


class TokenCounter:
    """Count tokens using Hugging Face AutoTokenizer (Qwen/Qwen3-4B-Base) with regex fallback for offline unit tests."""

    def __init__(self, tokenizer_name: str | None = "Qwen/Qwen3-4B-Base") -> None:
        self.tokenizer_name = tokenizer_name
        self._tokenizer: Any = None
        if tokenizer_name:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=False)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        return len(re.findall(r"\w+|[^\w\s]", text))
