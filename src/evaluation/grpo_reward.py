from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.evaluation.sandbox_guard import check_safe_python_ast, wrap_with_sentinel
from src.synthesis.generator import strip_trailing_asserts
from src.synthesis.sandbox_runner import run_batch_in_sandbox

FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _normalize_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion or "")


def compute_batch_execution_rewards(
    completions: list[Any],
    unit_tests_list: list[str],
    pass_reward: float = 1.0,
    format_reward: float = 0.1,
    timeout_sec: float = 3.0,
    max_workers: int = 8,
) -> list[float]:
    if len(completions) != len(unit_tests_list):
        raise ValueError("completions and unit_tests_list must have identical length")

    rewards = [0.0] * len(completions)
    jobs: list[tuple[str, str]] = []
    sentinels: dict[str, str] = {}

    for idx, (comp, tests) in enumerate(zip(completions, unit_tests_list, strict=True)):
        text = _normalize_completion_text(comp)
        if not FENCED_PY_RE.search(text):
            continue
        code = extract_python_code(text)
        if not code:
            continue
        cleaned = strip_trailing_asserts(code)
        if not cleaned:
            continue
        is_safe, _ = check_safe_python_ast(cleaned)
        if not is_safe:
            continue
        rewards[idx] = format_reward
        script, sentinel = wrap_with_sentinel(cleaned, tests)
        jid = str(idx)
        jobs.append((jid, script))
        sentinels[jid] = sentinel

    outcomes = run_batch_in_sandbox(
        jobs,
        timeout_sec=timeout_sec,
        max_workers=max_workers,
        expected_sentinels=sentinels,
    )
    for jid, outcome in outcomes.items():
        if outcome.passed:
            rewards[int(jid)] = round(format_reward + pass_reward, 4)
    return rewards


def build_compatible_grpo_kwargs(cfg: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    """Build TRL GRPOConfig kwargs while ensuring generation batch divisibility and Qwen ChatML lengths."""
    num_gen = int(cfg.get("num_generations", 8))
    per_bs = int(cfg.get("per_device_train_batch_size", 2))
    grad_acc = int(cfg.get("gradient_accumulation_steps", 4))
    global_bs = per_bs * grad_acc

    if "generation_batch_size" in supported_params:
        gen_bs = int(cfg.get("generation_batch_size", max(num_gen, global_bs)))
        if gen_bs % num_gen != 0 or gen_bs % global_bs != 0:
            # Find smallest common multiple >= max(num_gen, global_bs)
            import math

            lcm = math.lcm(num_gen, global_bs)
            gen_bs = lcm
    else:
        gen_bs = None
        if per_bs % num_gen != 0:
            per_bs = num_gen
            grad_acc = 1

    raw_kwargs: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "learning_rate": float(cfg.get("learning_rate", 5e-6)),
        "max_steps": int(cfg["max_steps"]),
        "per_device_train_batch_size": per_bs,
        "gradient_accumulation_steps": grad_acc,
        "num_generations": num_gen,
        "max_prompt_length": int(cfg.get("max_prompt_length", 1536)),
        "max_completion_length": int(cfg.get("max_completion_length", 2048)),
        "beta": float(cfg.get("beta", 0.04)),
        "bf16": True,
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "seed": int(cfg.get("seed", 42)),
        "use_vllm": bool(cfg.get("use_vllm", True)),
        "vllm_gpu_memory_utilization": float(cfg.get("vllm_gpu_memory_utilization", 0.35)),
        "report_to": "none",
    }
    if gen_bs is not None:
        raw_kwargs["generation_batch_size"] = gen_bs
    return {k: v for k, v in raw_kwargs.items() if k in supported_params}


def make_trl_reward_fn(
    pass_reward: float = 1.0,
    format_reward: float = 0.1,
    timeout_sec: float = 3.0,
    max_workers: int = 8,
) -> Callable[..., list[float]]:
    def _reward_fn(completions: list[Any], unit_tests: list[str], **kwargs: Any) -> list[float]:
        del kwargs
        return compute_batch_execution_rewards(
            completions=completions,
            unit_tests_list=unit_tests,
            pass_reward=pass_reward,
            format_reward=format_reward,
            timeout_sec=timeout_sec,
            max_workers=max_workers,
        )

    return _reward_fn
