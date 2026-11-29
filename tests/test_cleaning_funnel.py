from __future__ import annotations

from src.common.schemas import CodeSample
from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, run_cleaning_funnel


def _mk(sid: str, instr: str, resp: str) -> CodeSample:
    return CodeSample(id=sid, source="test", instruction=instr, response=resp)


def test_cleaning_funnel_preserves_valid_python_and_filters_noise() -> None:
    good = _mk(
        "good_1",
        "Write a Python function to parse key=value tokens using regex and return a dict.",
        "Here is a clean implementation:\n```python\nimport re\n\ndef parse_kv(text: str) -> dict[str, str]:\n    pattern = r'([a-zA-Z_]+)=\\{([^}]+)\\}'\n    result = {}\n    for k, v in re.findall(pattern, text):\n        result[k] = v.strip()\n    return result\n```",
    )
    bad_js = _mk("bad_js", "Sum array in JS.", "```javascript\nconst sum = (arr) => arr.reduce((a, b) => a + b, 0);\n```")
    bad_react_bare = _mk(
        "bad_react_bare",
        "Suggest a React component.",
        "import React from 'react';\nclass MyComponent extends React.Component {\n  render() { return null; }\n}",
    )
    bad_csharp = _mk("bad_csharp", "Count strings in C#.", "```csharp\nusing System;\npublic class App { static void Main() {} }\n```")
    bad_syntax = _mk("bad_syntax", "Compute factorial in Python.", "```python\ndef fact(n):\n    return n * fact(n - 1\n```")
    bad_stub = _mk("bad_stub", "Invert a binary tree in Python.", "```python\ndef invert_tree(root):\n    # TODO\n    pass\n```")
    bad_refusal = _mk("bad_refusal", "Clean whitespace in Python.", "As an AI language model, I cannot write this.\n```python\ndef f(x):\n    y = x.strip()\n    return y\n```")
    pii_sample = _mk(
        "pii_1",
        "Write a Python config loader that builds default headers for an API client.",
        "```python\ndef get_headers():\n    email = 'alice@example.com'\n    token = 'sk-1234567890abcdef1234567890'\n    return {'user': email, 'auth': token}\n```",
    )

    cfg = CleaningConfig(min_prompt_tokens=5, min_response_tokens=10, max_total_tokens=2048, min_effective_code_lines=3)
    res = run_cleaning_funnel(
        [good, bad_js, bad_react_bare, bad_csharp, bad_syntax, bad_stub, bad_refusal, pii_sample],
        cfg,
        TokenCounter(None),
        seed=42,
    )
    assert {s.id for s in res.kept} == {"good_1", "pii_1"}
    # python_dirty_pool captures only Python candidates after Step 1 (excluding JS/React/C#) and is deep-copied before Step 6 PII redaction
    assert {s.id for s in res.python_dirty_pool} == {"good_1", "bad_syntax", "bad_stub", "bad_refusal", "pii_1"}
    pii_dirty = next(s for s in res.python_dirty_pool if s.id == "pii_1")
    assert "alice@example.com" in pii_dirty.response
    pii_kept = next(s for s in res.kept if s.id == "pii_1")
    assert "alice@example.com" not in pii_kept.response
    assert "sk-1234567890abcdef1234567890" not in pii_kept.response
    assert len(res.funnel_steps) == 6
