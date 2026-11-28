from __future__ import annotations

import numpy as np

from src.common.schemas import CodeSample
from src.curation.decontamination import (
    BenchmarkProblem,
    DecontamConfig,
    run_dual_decontamination,
)


class MockDecontamEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            if "close elements" in t.lower() or "two numbers closer" in t.lower():
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return np.asarray(out, dtype=np.float32)


def test_dual_decontamination_catches_leaks_and_reports_sensitivity() -> None:
    benchmarks = [
        BenchmarkProblem(
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            entry_point="has_close_elements",
            prompt="Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]
    samples = [
        CodeSample(
            id="leak_ngram",
            source="evol",
            instruction="Check if in given list of numbers, are any two numbers closer to each other than given threshold in Python.",
            response="r",
            extracted_code="def has_close_elements(a,t): pass",
        ),
        CodeSample(
            id="leak_sem",
            source="magicoder",
            instruction="Determine whether a float array has two numbers closer than a tolerance value.",
            response="r",
            extracted_code="def check_gap(a,e): pass",
        ),
        CodeSample(
            id="clean_1",
            source="code_alpaca",
            instruction="Parse an INI configuration string into nested dictionaries.",
            response="r",
            extracted_code="def parse_ini(s): return {}",
        ),
    ]
    enc = MockDecontamEncoder()
    emb_map = {s.id: enc.encode([s.instruction])[0] for s in samples}

    res = run_dual_decontamination(samples, benchmarks, DecontamConfig(), encoder=enc, sample_embeddings=emb_map)
    assert [s.id for s in res.kept] == ["clean_1"]
    assert res.stats["ngram_hits"] == 1
    assert res.stats["semantic_only_hits"] == 1
    assert len(res.sensitivity_table) == 4
