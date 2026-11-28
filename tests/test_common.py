from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.io import (
    append_jsonl,
    load_completed_ids,
    load_embeddings_npz,
    read_jsonl,
    read_parquet,
    save_embeddings_npz,
    save_parquet,
)
from src.common.repro import StageTimer, sha256_file, write_manifest
from src.common.schemas import CodeSample, SynthesisRecord
from src.common.token_utils import TokenCounter


def test_jsonl_parquet_and_embedding_cache_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "samples.jsonl"
    s1 = CodeSample(id="a1", source="code_alpaca", instruction="sum two ints", response="def f(a,b): return a+b")
    s2 = CodeSample(id="a2", source="evol_instruct_code", instruction="reverse str", response="def g(s): return s[::-1]")
    append_jsonl(p, s1.model_dump())
    append_jsonl(p, s2.model_dump())
    assert load_completed_ids(p, key="id") == {"a1", "a2"}
    assert len(read_jsonl(p)) == 2

    rec = SynthesisRecord(slot_id="synth_00001", reference_response="```python\ndef f(): return 1\n```")
    assert rec.tests_locked is True
    assert "def f" in rec.reference_response

    pq = tmp_path / "pool.parquet"
    save_parquet(pq, [s1.model_dump(), s2.model_dump()])
    loaded = read_parquet(pq)
    assert [r["id"] for r in loaded] == ["a1", "a2"]

    emb_path = tmp_path / "embeddings.npz"
    embs = {"a1": np.asarray([1.0, 0.0], dtype=np.float32), "a2": np.asarray([0.0, 1.0], dtype=np.float32)}
    save_embeddings_npz(emb_path, embs)
    loaded_embs = load_embeddings_npz(emb_path)
    assert set(loaded_embs.keys()) == {"a1", "a2"}
    assert np.allclose(loaded_embs["a1"], embs["a1"])


def test_token_counter_timer_and_manifest(tmp_path: Path) -> None:
    counter = TokenCounter(tokenizer_name=None)
    assert counter.count("def add(a, b):\n    return a + b") > 0

    timer = StageTimer()
    with timer.track("step_a"):
        _ = sum(range(1000))
    assert "step_a" in timer.records
    assert timer.records["step_a"]["elapsed_sec"] >= 0.0

    data_file = tmp_path / "a.txt"
    data_file.write_text("hello", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, stage="test", config={"seed": 42}, outputs={"a": data_file}, metrics={"runtime": timer.records})
    assert manifest_path.exists()
    assert len(sha256_file(data_file)) == 64
