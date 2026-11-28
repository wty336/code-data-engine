from __future__ import annotations

import numpy as np

from src.common.schemas import CodeSample
from src.curation.dedup import (
    DedupConfig,
    normalize_code_identifiers,
    run_three_stage_dedup,
)


class MockEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "prime" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            elif "two sum" in t.lower():
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_normalize_code_identifiers_invariant_to_renaming() -> None:
    c1 = "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n"
    c2 = "def pair_idx(arr, goal):\n    memo = {}\n    for idx, val in enumerate(arr):\n        if goal - val in memo:\n            return [memo[goal - val], idx]\n        memo[val] = idx\n"
    assert normalize_code_identifiers(c1) == normalize_code_identifiers(c2)


def test_three_stage_dedup_dict_embeddings_and_sensitivity() -> None:
    c1 = "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n"
    c2 = "def pair_idx(arr, goal):\n    memo = {}\n    for idx, val in enumerate(arr):\n        if goal - val in memo:\n            return [memo[goal - val], idx]\n        memo[val] = idx\n"
    samples = [
        CodeSample(id="1", source="a", instruction="Check if a number is prime", response="r1", extracted_code="def is_prime(n):\n    return n > 1"),
        CodeSample(id="2", source="b", instruction="Check if a number is prime  ", response="r2", extracted_code="def is_prime(n):\n  return n > 1"),
        CodeSample(id="3", source="b", instruction="Find two indices adding to target (two sum)", response="r3", extracted_code=c1),
        CodeSample(id="4", source="c", instruction="Return pair indices summing to goal (two sum)", response="r4", extracted_code=c2),
        CodeSample(id="5", source="c", instruction="Test whether an integer is prime value", response="r5", extracted_code="def check(x):\n    return all(x % i for i in range(2, x))"),
        CodeSample(id="6", source="c", instruction="Implement an LRU cache using OrderedDict", response="r6", extracted_code="class LRU:\n    pass"),
    ]
    res = run_three_stage_dedup(samples, DedupConfig(minhash_num_perm=256, minhash_threshold=0.75, semantic_threshold=0.90), encoder=MockEncoder())
    assert len(res.kept) == 3
    assert set(res.embeddings.keys()) == {s.id for s in res.kept}
    assert res.stats["l1_exact_dropped"] == 1
    assert res.stats["l2_minhash_dropped"] == 1
    assert res.stats["l3_semantic_dropped"] == 1
    assert len(res.sensitivity_table) >= 3
