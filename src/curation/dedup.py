from __future__ import annotations

import hashlib
import io
import keyword
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from datasketch import MinHash, MinHashLSH

from src.common.io import load_embeddings_npz, save_embeddings_npz
from src.common.schemas import CodeSample


class TextEncoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 128) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=True)
        return np.asarray(vecs, dtype=np.float32)


@dataclass
class DedupConfig:
    minhash_num_perm: int = 256
    minhash_shingle_k: int = 5
    minhash_threshold: float = 0.80
    semantic_threshold: float = 0.90
    sensitivity_thresholds: list[float] = field(default_factory=lambda: [0.85, 0.88, 0.90, 0.92, 0.95])


@dataclass
class DedupResult:
    kept: list[CodeSample]
    embeddings: dict[str, np.ndarray]
    stats: dict[str, Any]
    duplicate_examples: list[dict[str, str]]
    sensitivity_table: list[dict[str, Any]]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def normalize_code_identifiers(code: str) -> list[str]:
    """Normalize Python code into variable-name-invariant token sequence (non-keyword NAME -> ID)."""
    tokens: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.ENDMARKER):
                continue
            if tok.type == tokenize.NAME:
                tokens.append(tok.string if keyword.iskeyword(tok.string) else "ID")
            elif tok.type == tokenize.STRING:
                tokens.append("STR")
            elif tok.type == tokenize.NUMBER:
                tokens.append("NUM")
            else:
                tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError):
        tokens = re.findall(r"\w+|[^\w\s]", code)
    return tokens


def _token_shingles(tokens: list[str], k: int) -> set[str]:
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else {""}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def mean_nearest_neighbor_distance(vecs: np.ndarray, max_points: int = 2000) -> float:
    if len(vecs) < 2:
        return 0.0
    sub = vecs[:max_points]
    sub = sub / np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8, None)
    sim = sub @ sub.T
    np.fill_diagonal(sim, -1.0)
    return float(np.mean(1.0 - sim.max(axis=1)))


def encode_with_cache(samples: list[CodeSample], encoder: TextEncoder, cache_path: Path | None = None) -> dict[str, np.ndarray]:
    cached = load_embeddings_npz(cache_path) if cache_path else {}
    missing = [s for s in samples if s.id not in cached]
    if missing:
        new_vecs = encoder.encode([s.instruction for s in missing])
        new_vecs = new_vecs / np.clip(np.linalg.norm(new_vecs, axis=1, keepdims=True), 1e-8, None)
        for s, v in zip(missing, new_vecs):
            cached[s.id] = v.astype(np.float32)
        if cache_path:
            save_embeddings_npz(cache_path, cached)
    return {s.id: cached[s.id] for s in samples}


def run_three_stage_dedup(
    samples: list[CodeSample],
    config: DedupConfig,
    encoder: TextEncoder,
    embedding_cache_path: Path | None = None,
) -> DedupResult:
    dup_examples: list[dict[str, str]] = []

    # L1: Exact SHA-256
    seen_hashes: dict[str, str] = {}
    l1_kept: list[CodeSample] = []
    for s in samples:
        h = hashlib.sha256(_normalize_text(f"{s.instruction}\n{s.extracted_code}").encode("utf-8")).hexdigest()
        if h in seen_hashes:
            if len(dup_examples) < 10:
                dup_examples.append({"level": "L1_exact", "kept_id": seen_hashes[h], "dropped_id": s.id})
            continue
        seen_hashes[h] = s.id
        l1_kept.append(s)

    # L2: Identifier-normalized structural MinHash + LSH (256 perm)
    lsh = MinHashLSH(threshold=config.minhash_threshold, num_perm=config.minhash_num_perm)
    l2_kept: list[CodeSample] = []
    for s in l1_kept:
        mh = MinHash(num_perm=config.minhash_num_perm)
        code_tokens = normalize_code_identifiers(s.extracted_code)
        for sh in _token_shingles(code_tokens, config.minhash_shingle_k):
            mh.update(sh.encode("utf-8"))
        hits = lsh.query(mh)
        if hits:
            if len(dup_examples) < 20:
                dup_examples.append({"level": "L2_structural_minhash", "kept_id": hits[0], "dropped_id": s.id})
            continue
        lsh.insert(s.id, mh)
        l2_kept.append(s)

    if not l2_kept:
        return DedupResult(kept=[], embeddings={}, stats={}, duplicate_examples=dup_examples, sensitivity_table=[])

    # L3: Cached semantic cosine dedup + threshold sensitivity sweep
    emb_map = encode_with_cache(l2_kept, encoder=encoder, cache_path=embedding_cache_path)
    vecs = np.vstack([emb_map[s.id] for s in l2_kept]).astype(np.float32)
    div_before = mean_nearest_neighbor_distance(vecs)

    keep_indices: list[int] = []
    kept_mat = np.empty_like(vecs)
    n_kept = 0
    max_prev_sims: list[float] = []

    for idx in range(len(l2_kept)):
        v = vecs[idx]
        max_sim = 0.0
        if n_kept > 0:
            sims = kept_mat[:n_kept] @ v
            max_pos = int(np.argmax(sims))
            max_sim = float(sims[max_pos])
            if max_sim >= config.semantic_threshold:
                max_prev_sims.append(max_sim)
                if len(dup_examples) < 30:
                    dup_examples.append(
                        {
                            "level": "L3_semantic",
                            "kept_id": l2_kept[keep_indices[max_pos]].id,
                            "dropped_id": l2_kept[idx].id,
                            "cosine": f"{max_sim:.4f}",
                        }
                    )
                continue
        max_prev_sims.append(max_sim)
        keep_indices.append(idx)
        kept_mat[n_kept] = v
        n_kept += 1

    l3_kept = [l2_kept[i] for i in keep_indices]
    final_emb_map = {s.id: emb_map[s.id] for s in l3_kept}
    div_after = mean_nearest_neighbor_distance(kept_mat[:n_kept])

    arr_max_sim = np.asarray(max_prev_sims, dtype=np.float32)
    sensitivity_table = [
        {"threshold": thr, "dropped_count": int(np.sum(arr_max_sim >= thr)), "drop_rate": round(float(np.mean(arr_max_sim >= thr)), 4)}
        for thr in config.sensitivity_thresholds
    ]

    stats = {
        "input_count": len(samples),
        "l1_exact_dropped": len(samples) - len(l1_kept),
        "l2_minhash_dropped": len(l1_kept) - len(l2_kept),
        "l3_semantic_dropped": len(l2_kept) - len(l3_kept),
        "kept_count": len(l3_kept),
        "diversity_before_l3": round(div_before, 4),
        "diversity_after_l3": round(div_after, 4),
    }
    return DedupResult(
        kept=l3_kept,
        embeddings=final_emb_map,
        stats=stats,
        duplicate_examples=dup_examples,
        sensitivity_table=sensitivity_table,
    )
