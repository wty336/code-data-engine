from __future__ import annotations

from pathlib import Path

from src.common.io import save_parquet
from src.curation.loader import (
    load_offline_fixture,
    load_or_cache_raw_samples,
    normalize_source_rows,
    sample_dirty_baseline,
)


def test_normalize_multi_source_rows_and_baselines() -> None:
    alpaca = [{"instruction": "Write add", "input": "a=1, b=2", "output": "def add(a,b): return a+b"}]
    magicoder = [{"problem": "Sort list", "solution": "```python\ndef s(x): return sorted(x)\n```"}]

    s1 = normalize_source_rows(alpaca, "code_alpaca", "instruction", "input", "output")
    s2 = normalize_source_rows(magicoder, "magicoder_oss", "problem", None, "solution")
    assert s1[0].id == "code_alpaca_000000" and "a=1, b=2" in s1[0].instruction
    assert s2[0].id == "magicoder_oss_000000"

    rows = [{"id": f"id_{i}", "instruction": f"q{i}", "response": f"r{i}"} for i in range(50)]
    a = sample_dirty_baseline(rows, n=10, seed=42)
    b = sample_dirty_baseline(rows, n=10, seed=42)
    assert [x["id"] for x in a] == [x["id"] for x in b]


def test_loader_prefers_local_cache_and_reads_offline_fixture(tmp_path: Path) -> None:
    cache_pq = tmp_path / "raw_dirty_pool.parquet"
    save_parquet(cache_pq, [{"id": "cached_1", "source": "local", "instruction": "q", "response": "r"}])
    # Should load directly from cache without touching HF network
    samples = load_or_cache_raw_samples(source_configs=[], cache_path=cache_pq, force_reload=False)
    assert len(samples) == 1 and samples[0].id == "cached_1"

    fixture_path = Path("tests/fixtures/offline_code_samples.jsonl")
    offline = load_offline_fixture(fixture_path)
    assert len(offline) >= 20
