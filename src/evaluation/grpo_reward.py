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
    """Verifiable reward: pass_reward for executing correctly, plus format_reward for a fenced block.

    Formatting is a *bonus on top of* execution, never a substitute for it. Before this, the reward
    was gated on a fenced code block and `extract_python_code` already accepts unfenced code, so a
    correct unfenced answer scored 0.0 while a wrong fenced answer scored 0.1 — the reward gradient
    pointed at backticks. Now: correct unfenced = 1.0, correct fenced = 1.1, wrong fenced = 0.1.
    """
    if len(completions) != len(unit_tests_list):
        raise ValueError("completions and unit_tests_list must have identical length")

    rewards = [0.0] * len(completions)
    jobs: list[tuple[str, str]] = []
    sentinels: dict[str, str] = {}
    fenced: list[bool] = [False] * len(completions)

    for idx, (comp, tests) in enumerate(zip(completions, unit_tests_list, strict=True)):
        text = _normalize_completion_text(comp)
        # Judging mode: `sys`/`pathlib` are allowed, termination shortcuts are not.
        code = extract_python_code(text)
        if not code:
            continue
        cleaned = strip_trailing_asserts(code)
        if not cleaned:
            continue
        is_safe, _ = check_safe_python_ast(cleaned, strict=False)
        if not is_safe:
            continue
        fenced[idx] = bool(FENCED_PY_RE.search(text))
        script, sentinel = wrap_with_sentinel(cleaned, tests)
        jid = str(idx)
        jobs.append((jid, script))
        sentinels[jid] = sentinel

    outcomes = run_batch_in_sandbox(
        jobs,
        timeout_sec=timeout_sec,
        max_workers=max_workers,
        expected_sentinels=sentinels,
        require_sentinel=True,
    )
    for jid, outcome in outcomes.items():
        idx = int(jid)
        if outcome.passed:
            rewards[idx] = round(pass_reward + (format_reward if fenced[idx] else 0.0), 4)
        else:
            rewards[idx] = format_reward if fenced[idx] else 0.0
    return rewards


class TRLCompatError(RuntimeError):
    """Raised when the installed TRL can only honour a GRPO setting by silently degrading it."""


# Switches that change what GRPO actually optimises on. Losing any of them silently produces a run
# that reports success while training on truncated prompts, 256-token completions, or a batch that
# contains a single group (zero reward variance -> zero gradient).
_GRPO_REQUIRED_KEYS = ("num_generations", "beta", "max_prompt_length")


def plan_grpo_batches(cfg: dict[str, Any]) -> dict[str, int]:
    """Validate the GRPO batch geometry and return the derived generation plan.

    TRL feeds ``num_generations`` completions of the *same* prompt into one advantage group. That
    makes two things matter:

    * ``per_device_train_batch_size`` must be a multiple of ``num_generations`` (a micro-batch must
      contain whole groups, otherwise the group is split across forward passes);
    * the generation batch must contain several prompts, or every optimizer step scores a single
      problem and the group-relative advantage is estimated from one sample.

    ``generation_batch_size=8`` with ``num_generations=8`` is the degenerate case: one prompt per
    step, so 120 steps only ever see 120 problems. We require at least two prompts per generation.
    """
    num_gen = int(cfg.get("num_generations", 8))
    per_bs = int(cfg.get("per_device_train_batch_size", 2))
    grad_acc = int(cfg.get("gradient_accumulation_steps", 4))
    if num_gen < 2:
        raise TRLCompatError(f"num_generations={num_gen} gives no within-group variance to learn from.")
    if per_bs % num_gen != 0:
        raise TRLCompatError(
            f"per_device_train_batch_size={per_bs} is not a multiple of num_generations={num_gen}. "
            f"Set per_device_train_batch_size to {num_gen} (one group per micro-batch) or a multiple."
        )
    global_bs = per_bs * grad_acc
    if global_bs % num_gen != 0:
        raise TRLCompatError(
            f"effective batch ({per_bs}x{grad_acc}={global_bs}) is not a multiple of num_generations={num_gen}."
        )

    gen_bs = int(cfg.get("generation_batch_size", global_bs))
    if gen_bs % num_gen != 0:
        raise TRLCompatError(f"generation_batch_size={gen_bs} is not a multiple of num_generations={num_gen}.")
    prompts_per_step = gen_bs // num_gen
    if prompts_per_step < 2:
        raise TRLCompatError(
            f"generation_batch_size={gen_bs} with num_generations={num_gen} means {prompts_per_step} "
            "prompt(s) per optimizer step. Each step would estimate the group advantage from a "
            "single problem; set generation_batch_size >= 2*num_generations "
            f"(e.g. {2 * num_gen}) and scale per_device_train_batch_size/gradient_accumulation_steps "
            "so that generation_batch_size is a multiple of the effective batch."
        )
    if gen_bs % global_bs != 0:
        raise TRLCompatError(
            f"generation_batch_size={gen_bs} is not a multiple of the effective batch {global_bs}; "
            "gradient accumulation would straddle two generation batches."
        )

    max_steps = int(cfg.get("max_steps") or 0)
    return {
        "num_generations": num_gen,
        "per_device_train_batch_size": per_bs,
        "gradient_accumulation_steps": grad_acc,
        "global_batch_size": global_bs,
        "generation_batch_size": gen_bs,
        "prompts_per_step": prompts_per_step,
        "steps_per_generation": gen_bs // global_bs,
        "max_steps": max_steps,
        "prompts_seen": max_steps * prompts_per_step,
    }


def build_compatible_grpo_kwargs(cfg: dict[str, Any], supported_params: set[str]) -> dict[str, Any]:
    """Build TRL GRPOConfig kwargs, raising instead of silently dropping a semantic switch."""
    plan = plan_grpo_batches(cfg)
    max_steps = plan["max_steps"]
    if max_steps <= 0:
        raise TRLCompatError("GRPO requires an explicit max_steps (equal-step ablation depends on it).")

    max_completion_length = int(cfg.get("max_completion_length", 2048))
    if "max_completion_length" in supported_params:
        completion_key = "max_completion_length"
    elif "max_new_tokens" in supported_params:
        completion_key = "max_new_tokens"
    else:
        raise TRLCompatError(
            "Neither 'max_completion_length' nor 'max_new_tokens' is accepted by this GRPOConfig. "
            "Completions would fall back to a small default (typically 256 tokens), which cannot "
            "contain a full fenced solution and makes the execution reward permanently 0."
        )

    raw_kwargs: dict[str, Any] = {
        "output_dir": str(cfg["output_dir"]),
        "learning_rate": float(cfg.get("learning_rate", 5e-6)),
        "max_steps": max_steps,
        "per_device_train_batch_size": plan["per_device_train_batch_size"],
        "gradient_accumulation_steps": plan["gradient_accumulation_steps"],
        "num_generations": plan["num_generations"],
        "max_prompt_length": int(cfg.get("max_prompt_length", 1536)),
        completion_key: max_completion_length,
        "beta": float(cfg.get("beta", 0.04)),
        "bf16": True,
        # GRPO cannot shrink per_device_train_batch_size below num_generations (a prompt's whole
        # group must share one micro-batch to compute its advantage), so activations have to be
        # checkpointed for colocated vLLM plus a 2048-token completion batch to fit 80 GiB.
        "gradient_checkpointing": bool(cfg.get("gradient_checkpointing", True)),
        # Reentrant checkpointing raises "expected to mark a variable ready only once" on Qwen3
        # (shared embeddings get wrapped by more than one checkpoint); the non-reentrant path saves
        # the same activations without running the same parameters twice in backward.
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": int(cfg.get("logging_steps", 5)),
        "save_steps": int(cfg.get("save_steps", 50)),
        "save_total_limit": int(cfg.get("save_total_limit", 2)),
        "seed": int(cfg.get("seed", 42)),
        "report_to": "none",
    }

    want_vllm = bool(cfg.get("use_vllm", True))
    if want_vllm:
        if "use_vllm" in supported_params:
            raw_kwargs["use_vllm"] = True
            # trl 0.18 defaults vllm_mode to "server", which then waits 240 s for a `trl vllm-serve`
            # instance at 0.0.0.0:8000 and dies with ConnectionError. This campaign has a single GPU,
            # so the vLLM engine has to live in the trainer process; vllm_gpu_memory_utilization only
            # has an effect in that mode anyway.
            if "vllm_mode" in supported_params:
                raw_kwargs["vllm_mode"] = str(cfg.get("vllm_mode", "colocate"))
            raw_kwargs["vllm_gpu_memory_utilization"] = float(cfg.get("vllm_gpu_memory_utilization", 0.35))
        elif not bool(cfg.get("allow_hf_generate", False)):
            raise TRLCompatError(
                "use_vllm=true but this GRPOConfig has no 'use_vllm'. Falling back to HF generate "
                "raises generation wall-clock 5-10x while looking like a normal run. Set "
                "'allow_hf_generate: true' in the YAML if that fallback is intended."
            )

    # Without this the generation batch silently reverts to the effective batch, i.e. one prompt.
    if "generation_batch_size" in supported_params:
        raw_kwargs["generation_batch_size"] = plan["generation_batch_size"]
        gen_key = "generation_batch_size"
    elif "steps_per_generation" in supported_params:
        raw_kwargs["steps_per_generation"] = plan["steps_per_generation"]
        gen_key = "steps_per_generation"
    else:
        raise TRLCompatError(
            "This GRPOConfig accepts neither 'generation_batch_size' nor 'steps_per_generation', so "
            f"the {plan['prompts_per_step']}-prompts-per-step geometry cannot be expressed and TRL "
            "would generate one prompt per step. Pin trl>=0.17 or map the batch explicitly."
        )

    out = {k: v for k, v in raw_kwargs.items() if k in supported_params}
    missing = [k for k in _GRPO_REQUIRED_KEYS if k not in out]
    if missing:
        raise TRLCompatError(f"GRPOConfig dropped required switches {missing}; refusing to train.")
    if completion_key not in out or gen_key not in out:
        raise TRLCompatError(
            f"GRPOConfig dropped {completion_key!r} or {gen_key!r} after signature filtering."
        )
    return out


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
