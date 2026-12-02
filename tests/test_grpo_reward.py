from __future__ import annotations

import pytest

from src.evaluation.grpo_reward import (
    TRLCompatError,
    build_compatible_grpo_kwargs,
    compute_batch_execution_rewards,
    make_trl_reward_fn,
    plan_grpo_batches,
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


def test_build_compatible_grpo_kwargs_keeps_multi_prompt_geometry() -> None:
    cfg = {
        "output_dir": "ckpts/grpo",
        "max_steps": 120,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "generation_batch_size": 32,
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
        "use_vllm",
        "beta",
        "bf16",
    }
    plan = plan_grpo_batches(cfg)
    assert plan["prompts_per_step"] == 4
    assert plan["prompts_seen"] == 480

    modern = build_compatible_grpo_kwargs(cfg, modern_params)
    assert modern["generation_batch_size"] == 32
    assert modern["max_completion_length"] == 2048
    assert modern["per_device_train_batch_size"] % modern["num_generations"] == 0


def test_build_compatible_grpo_kwargs_rejects_degenerate_and_lossy_setups() -> None:
    base = {
        "output_dir": "ckpts/grpo",
        "max_steps": 120,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "generation_batch_size": 32,
        "num_generations": 8,
        "max_prompt_length": 1536,
        "use_vllm": True,
    }
    full = {
        "output_dir",
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "generation_batch_size",
        "num_generations",
        "max_prompt_length",
        "max_completion_length",
        "use_vllm",
        "beta",
    }

    # One prompt per step: the group advantage would come from a single problem.
    single_prompt = {**base, "generation_batch_size": 8}
    with pytest.raises(TRLCompatError, match="prompt"):
        build_compatible_grpo_kwargs(single_prompt, full)

    # A micro-batch smaller than one group splits the group across forward passes.
    with pytest.raises(TRLCompatError, match="multiple of num_generations"):
        build_compatible_grpo_kwargs({**base, "per_device_train_batch_size": 2}, full)

    # Neither completion-length knob: the reward would be structurally 0.
    no_completion_len = full - {"max_completion_length"}
    with pytest.raises(TRLCompatError, match="max_completion_length"):
        build_compatible_grpo_kwargs(base, no_completion_len)

    # Neither generation-batch knob: TRL would silently generate one prompt per step.
    no_gen_batch = full - {"generation_batch_size"}
    with pytest.raises(TRLCompatError, match="generation_batch_size"):
        build_compatible_grpo_kwargs(base, no_gen_batch)

    # use_vllm requested but unsupported: fall back only when explicitly allowed.
    no_vllm = full - {"use_vllm"}
    with pytest.raises(TRLCompatError, match="use_vllm"):
        build_compatible_grpo_kwargs(base, no_vllm)
    allowed = build_compatible_grpo_kwargs({**base, "allow_hf_generate": True}, no_vllm)
    assert "use_vllm" not in allowed


def test_build_compatible_grpo_kwargs_uses_legacy_completion_length_alias() -> None:
    cfg = {
        "output_dir": "ckpts/grpo",
        "max_steps": 10,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "generation_batch_size": 32,
        "num_generations": 8,
        "max_prompt_length": 1536,
        "max_completion_length": 2048,
        "use_vllm": False,
    }
    legacy = {
        "output_dir",
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "generation_batch_size",
        "num_generations",
        "max_prompt_length",
        "max_new_tokens",
        "beta",
    }
    out = build_compatible_grpo_kwargs(cfg, legacy)
    assert out["max_new_tokens"] == 2048
    assert "max_completion_length" not in out


def test_build_compatible_grpo_kwargs_uses_steps_per_generation_when_generation_batch_is_gone() -> None:
    cfg = {
        "output_dir": "ckpts/grpo",
        "max_steps": 10,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "generation_batch_size": 32,
        "num_generations": 8,
        "max_prompt_length": 1536,
        "max_completion_length": 2048,
        "use_vllm": False,
    }
    params = {
        "output_dir",
        "max_steps",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "steps_per_generation",
        "num_generations",
        "max_prompt_length",
        "max_completion_length",
        "beta",
    }
    out = build_compatible_grpo_kwargs(cfg, params)
    assert out["steps_per_generation"] == 1  # 32 completions = 8x4 effective batch, i.e. one cycle


def test_grpo_kwargs_request_colocated_vllm_so_no_server_is_needed() -> None:
    """trl defaults vllm_mode to "server"; on one GPU that turns into a 240 s ConnectionError."""
    supported = {
        "output_dir", "learning_rate", "max_steps", "per_device_train_batch_size",
        "gradient_accumulation_steps", "num_generations", "generation_batch_size", "use_vllm",
        "vllm_mode", "vllm_gpu_memory_utilization", "beta", "max_completion_length",
        "max_prompt_length", "logging_steps", "save_steps", "save_total_limit", "seed", "bf16",
        "report_to",
    }
    kwargs = build_compatible_grpo_kwargs(
        {"output_dir": "/tmp/g", "max_steps": 10, "num_generations": 8,
         "per_device_train_batch_size": 8, "gradient_accumulation_steps": 4,
         "generation_batch_size": 32, "use_vllm": True},
        supported,
    )
    assert kwargs["use_vllm"] is True
    assert kwargs["vllm_mode"] == "colocate"
    assert kwargs["vllm_gpu_memory_utilization"] > 0
