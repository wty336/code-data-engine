from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from openai import AsyncOpenAI
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)
from tqdm import tqdm

from src.common.io import append_jsonl, load_completed_ids


class BudgetExceededError(RuntimeError):
    """Raised when estimated RMB spend exceeds configured soft budget cap."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLMBackend(Protocol):
    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse: ...


class OpenAICompatibleBackend:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        reasoning_effort: str | None = None,
    ) -> None:
        # Disable SDK-level retries so tenacity in AsyncBatchLLMRunner is the single retry authority
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self._model = model
        self._reasoning_effort = reasoning_effort

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        resp = await self._client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            text=msg,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
        )


class AsyncBatchLLMRunner:
    def __init__(
        self,
        backend: LLMBackend,
        concurrency: int = 20,
        max_budget_rmb: float = 50.0,
        input_rmb_per_1m: float = 2.0,
        output_rmb_per_1m: float = 8.0,
        max_retries: int = 5,
    ) -> None:
        self.backend = backend
        self.concurrency = concurrency
        self.max_budget_rmb = max_budget_rmb
        self.input_rmb_per_1m = input_rmb_per_1m
        self.output_rmb_per_1m = output_rmb_per_1m
        self.max_retries = max_retries
        self.cumulative_prompt_tokens = 0
        self.cumulative_completion_tokens = 0
        self._budget_tripped = False

    def estimate_rmb(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1_000_000.0) * self.input_rmb_per_1m + (
            completion_tokens / 1_000_000.0
        ) * self.output_rmb_per_1m

    async def run_batch(
        self,
        items: list[dict[str, Any]],
        output_path: Path,
        system_prompt: str,
        id_key: str = "id",
        prompt_key: str = "user_prompt",
        temperature: float = 0.0,
        show_progress: bool = False,
        backend: LLMBackend | None = None,
    ) -> dict[str, Any]:
        active_backend = backend or self.backend
        if self._budget_tripped:
            cumulative_rmb = self.estimate_rmb(self.cumulative_prompt_tokens, self.cumulative_completion_tokens)
            raise BudgetExceededError(
                f"Budget cap {self.max_budget_rmb} RMB already exceeded (cumulative: {cumulative_rmb:.4f} RMB)"
            )

        done_ids = load_completed_ids(output_path, key=id_key)
        pending = [it for it in items if str(it[id_key]) not in done_ids]
        sem = asyncio.Semaphore(self.concurrency)
        write_lock = asyncio.Lock()
        pbar = tqdm(total=len(pending), desc="LLM batch", disable=not show_progress)

        total_prompt = 0
        total_completion = 0
        processed = 0
        failed = 0

        async def _worker(item: dict[str, Any]) -> None:
            nonlocal total_prompt, total_completion, processed, failed
            item_id = str(item[id_key])
            async with sem:
                if self._budget_tripped:
                    return
                try:
                    async for attempt in AsyncRetrying(
                        stop=stop_after_attempt(self.max_retries),
                        wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                        retry=retry_if_exception_type(Exception),
                        reraise=True,
                    ):
                        with attempt:
                            res = await active_backend.complete(item_id, system_prompt, str(item[prompt_key]), temperature)
                except Exception as exc:  # noqa: BLE001
                    async with write_lock:
                        failed += 1
                        append_jsonl(output_path, {id_key: item_id, "error": str(exc), "raw_output": None})
                        pbar.update(1)
                    return

                async with write_lock:
                    total_prompt += res.prompt_tokens
                    total_completion += res.completion_tokens
                    self.cumulative_prompt_tokens += res.prompt_tokens
                    self.cumulative_completion_tokens += res.completion_tokens
                    processed += 1
                    append_jsonl(
                        output_path,
                        {
                            id_key: item_id,
                            "raw_output": res.text,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "error": None,
                        },
                    )
                    pbar.update(1)
                    if self.estimate_rmb(self.cumulative_prompt_tokens, self.cumulative_completion_tokens) > self.max_budget_rmb:
                        self._budget_tripped = True

        try:
            await asyncio.gather(*(_worker(it) for it in pending))
        finally:
            pbar.close()
        cost_rmb = self.estimate_rmb(total_prompt, total_completion)
        cumulative_rmb = self.estimate_rmb(self.cumulative_prompt_tokens, self.cumulative_completion_tokens)
        if self._budget_tripped:
            raise BudgetExceededError(
                f"Budget cap {self.max_budget_rmb} RMB exceeded "
                f"(batch: {cost_rmb:.4f} RMB, cumulative: {cumulative_rmb:.4f} RMB)"
            )
        return {
            "total_input": len(items),
            "skipped": len(items) - len(pending),
            "processed": processed,
            "failed": failed,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "estimated_rmb": round(cost_rmb, 4),
            "cumulative_rmb": round(cumulative_rmb, 4),
        }
