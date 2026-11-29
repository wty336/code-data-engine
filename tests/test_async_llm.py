from __future__ import annotations

from pathlib import Path

import pytest

from src.common.async_llm import AsyncBatchLLMRunner, BudgetExceededError, LLMResponse


class FlakyMockBackend:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        self.calls[item_id] = self.calls.get(item_id, 0) + 1
        if item_id == "item_2" and self.calls[item_id] == 1:
            raise RuntimeError("429 Too Many Requests")
        return LLMResponse(text=f'{{"id": "{item_id}", "score": 4}}', prompt_tokens=100, completion_tokens=50)


@pytest.mark.asyncio
async def test_async_runner_retries_and_resumes(tmp_path: Path) -> None:
    out_file = tmp_path / "out.jsonl"
    backend = FlakyMockBackend()
    runner = AsyncBatchLLMRunner(backend=backend, concurrency=2, max_budget_rmb=10.0)
    items = [
        {"id": "item_1", "user_prompt": "p1"},
        {"id": "item_2", "user_prompt": "p2"},
    ]
    stats1 = await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats1["processed"] == 2
    assert backend.calls["item_2"] == 2

    items2 = items + [{"id": "item_3", "user_prompt": "p3"}]
    stats2 = await runner.run_batch(items=items2, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats2["skipped"] == 2
    assert stats2["processed"] == 1


@pytest.mark.asyncio
async def test_async_runner_budget_guard(tmp_path: Path) -> None:
    out_file = tmp_path / "budget.jsonl"
    backend = FlakyMockBackend()
    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=1,
        max_budget_rmb=0.001,
        input_rmb_per_1m=10000.0,
        output_rmb_per_1m=10000.0,
    )
    items = [{"id": f"i{i}", "user_prompt": "p"} for i in range(5)]
    with pytest.raises(BudgetExceededError):
        await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")


@pytest.mark.asyncio
async def test_async_runner_cumulative_budget_across_batches(tmp_path: Path) -> None:
    backend = FlakyMockBackend()
    # Each call costs (100+50)/1e6 * 10000 = 1.5 RMB; cap 2.0 RMB allows batch 1 (1.5) but trips on batch 2 (3.0)
    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=1,
        max_budget_rmb=2.0,
        input_rmb_per_1m=10000.0,
        output_rmb_per_1m=10000.0,
    )
    stats1 = await runner.run_batch(
        items=[{"id": "b1_1", "user_prompt": "p1"}],
        output_path=tmp_path / "b1.jsonl",
        system_prompt="sys",
        id_key="id",
    )
    assert stats1["cumulative_rmb"] == pytest.approx(1.5)

    with pytest.raises(BudgetExceededError):
        await runner.run_batch(
            items=[{"id": "b2_1", "user_prompt": "p2"}],
            output_path=tmp_path / "b2.jsonl",
            system_prompt="sys",
            id_key="id",
            backend=FlakyMockBackend(),
        )
