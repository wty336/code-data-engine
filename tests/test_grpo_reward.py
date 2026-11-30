from __future__ import annotations

import pytest

from src.evaluation.grpo_reward import (
    build_compatible_grpo_kwargs,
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
        "Hack sys.exit:\n```python\nimport sys\ndef add(a, b):\n    return 0\nsys.exit(0)\n```",
        "Hack os._exit:\n```python\nimport os\ndef add(a, b):\n    return 0\nos._exit(0)\n```",
        "Hack SystemExit:\n```python\ndef add(a, b):\n    raise SystemExit(0)\n```",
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
    assert rewards[5] == pytest.approx(0.0)
    assert rewards[6] == pytest.approx(0.0)
    assert rewards[7] == pytest.approx(0.0)

    # TRL GRPOTrainer style completions (list of chat message dicts)
    trl_fn = make_trl_reward_fn(timeout_sec=0.5, max_workers=2)
    trl_scores = trl_fn(
        completions=[[{"role": "assistant", "content": completions[0]}], [{"role": "assistant", "content": completions[1]}]],
        unit_tests=[tests, tests],
    )
    assert trl_scores == [pytest.approx(1.1), pytest.approx(0.1)]


def test_build_compatible_grpo_kwargs_ensures_divisibility() -> None:
    cfg = {
        "output_dir": "ckpts/grpo",
        "max_steps": 120,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "num_generations": 8,
        "max_prompt_length": 1536,
        "max_completion_length": 2048,
    }
    modern_params = {
        "output_dir",
        "learning_rate",
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "generation_batch_size",
        "num_generations",
        "max_prompt_length",
        "max_completion_length",
        "bf16",
    }
    modern = build_compatible_grpo_kwargs(cfg, modern_params)
    assert modern["generation_batch_size"] % modern["num_generations"] == 0
    assert modern["max_completion_length"] == 2048

    legacy_params = modern_params - {"generation_batch_size"}
    legacy = build_compatible_grpo_kwargs(cfg, legacy_params)
    assert legacy["per_device_train_batch_size"] % legacy["num_generations"] == 0
