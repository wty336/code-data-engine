from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_completed_ids(path: Path, key: str = "id") -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if key in obj and obj.get("error") is None:
                    ids.add(str(obj[key]))
            except json.JSONDecodeError:
                continue
    return ids


def save_parquet(path: Path, records: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    df = pd.DataFrame(records)
    if "meta" in df.columns:
        df["meta"] = df["meta"].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else (x or "{}"))
    df.to_parquet(path, index=False)


def read_parquet(path: Path) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    rows = df.to_dict(orient="records")
    for r in rows:
        if isinstance(r.get("meta"), str):
            try:
                r["meta"] = json.loads(r["meta"])
            except json.JSONDecodeError:
                r["meta"] = {}
    return rows


def save_embeddings_npz(path: Path, embeddings: dict[str, np.ndarray]) -> None:
    ensure_parent(path)
    ids = np.asarray(list(embeddings.keys()), dtype=object)
    mat = np.vstack([embeddings[k] for k in embeddings]).astype(np.float32) if embeddings else np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(path, ids=ids, vectors=mat)


def load_embeddings_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=True)
    ids = data["ids"]
    vecs = data["vectors"]
    return {str(ids[i]): np.asarray(vecs[i], dtype=np.float32) for i in range(len(ids))}
