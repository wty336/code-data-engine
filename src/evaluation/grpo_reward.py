from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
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
        try:
            ast.parse(cleaned)
        except SyntaxError:
            continue
        rewards[idx] = format_reward
        jobs.append((str(idx), f"{cleaned}\n\n{tests}\n"))

    outcomes = run_batch_in_sandbox(jobs, timeout_sec=timeout_sec, max_workers=max_workers)
    for jid, outcome in outcomes.items():
        if outcome.passed:
            rewards[int(jid)] = round(format_reward + pass_reward, 4)
    return rewards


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
