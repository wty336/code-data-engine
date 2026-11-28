from __future__ import annotations

import random
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from src.common.io import read_jsonl, read_parquet, save_parquet
from src.common.schemas import CodeSample


def normalize_source_rows(
    rows: Iterable[dict[str, Any]],
    source_name: str,
    instruction_col: str,
    input_col: str | None,
    output_col: str,
    limit: int | None = None,
) -> list[CodeSample]:
    samples: list[CodeSample] = []
    for idx, row in enumerate(rows):
        if limit is not None and len(samples) >= limit:
            break
        instr = str(row.get(instruction_col) or "").strip()
        extra = str(row.get(input_col) or "").strip() if input_col else ""
        if extra:
            instr = f"{instr}\n\nInput:\n{extra}"
        resp = str(row.get(output_col) or "").strip()
        samples.append(CodeSample(id=f"{source_name}_{idx:06d}", source=source_name, instruction=instr, response=resp))
    return samples


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0), reraise=True)
def _load_single_hf_source(cfg: dict[str, Any], seed: int) -> list[CodeSample]:
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_path"], split=cfg.get("split", "train"), streaming=True)
    shuffled = ds.shuffle(seed=seed, buffer_size=5000)
    return normalize_source_rows(
        shuffled,
        source_name=cfg["name"],
        instruction_col=cfg["instruction_col"],
        input_col=cfg.get("input_col"),
        output_col=cfg["output_col"],
        limit=int(cfg["sample_size"]),
    )


def load_offline_fixture(path: Path) -> list[CodeSample]:
    return [CodeSample(**row) for row in read_jsonl(path)]


def load_or_cache_raw_samples(
    source_configs: list[dict[str, Any]],
    cache_path: Path,
    seed: int = 42,
    force_reload: bool = False,
    offline_fixture: Path | None = None,
) -> list[CodeSample]:
    if offline_fixture is not None:
        samples = load_offline_fixture(offline_fixture)
        save_parquet(cache_path, [s.model_dump() for s in samples])
        return samples

    if cache_path.exists() and not force_reload:
        return [CodeSample(**r) for r in read_parquet(cache_path)]

    all_samples: list[CodeSample] = []
    errors: list[str] = []
    for cfg in source_configs:
        try:
            all_samples.extend(_load_single_hf_source(cfg, seed=seed))
        except Exception as exc:  # noqa: BLE001
            msg = f"Failed to load HF source '{cfg.get('name')}' ({cfg.get('hf_path')}): {exc}"
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
            errors.append(msg)

    if not all_samples and errors:
        raise RuntimeError("All Hugging Face sources failed to load:\n" + "\n".join(errors))

    save_parquet(cache_path, [s.model_dump() for s in all_samples])
    return all_samples


def sample_dirty_baseline(rows: list[dict[str, Any]], n: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows)))
