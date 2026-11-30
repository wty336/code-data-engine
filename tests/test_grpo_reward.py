from __future__ import annotations

import pytest

from src.evaluation.grpo_reward import (
    compute_batch_execution_rewards,
    make_trl_reward_fn,
)


def test_pure_binary_execution_reward_and_timeout_kill() -> None:
    tests = "assert add(1, 2) == 3\nassert add(0, 0) == 0"
    completions = [
        "Solution:\n```python\ndef add(a, b):\n    return a + b\n```",
        "Wrong:\n```python\ndef add(a, b):\n    return a - b\n```",
        "Infinite loop:\n```python\ndef add(a, b):\n    while True:\n        pass\n```",
        "No code block at all just prose.",
        "Syntax error:\n```python\ndef add(a, b)\n    return a + b\n```",
    ]
    rewards = compute_batch_execution_rewards(
        completions=completions,
        unit_tests_list=[tests] * len(completions),
        timeout_sec=0.5,
        max_workers=2,
    )
    assert rewards[0] == pytest.approx(1.1)
    assert rewards[1] == pytest.approx(0.1)
    assert rewards[2] == pytest.approx(0.1)
    assert rewards[3] == pytest.approx(0.0)
    assert rewards[4] == pytest.approx(0.0)

    # TRL GRPOTrainer style completions (list of chat message dicts)
    trl_fn = make_trl_reward_fn(timeout_sec=0.5, max_workers=2)
    trl_scores = trl_fn(
        completions=[[{"role": "assistant", "content": completions[0]}], [{"role": "assistant", "content": completions[1]}]],
        unit_tests=[tests, tests],
    )
    assert trl_scores == [pytest.approx(1.1), pytest.approx(0.1)]
