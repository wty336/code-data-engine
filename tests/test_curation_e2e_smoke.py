from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, run_cleaning_funnel
from src.curation.decontamination import (
    BenchmarkProblem,
    DecontamConfig,
    run_dual_decontamination,
)
from src.curation.dedup import DedupConfig, run_three_stage_dedup
from src.curation.loader import load_offline_fixture
from src.curation.quality_classifier import (
    ClassifierConfig,
    stratified_sample_by_source,
    train_and_filter_quality,
)
from src.curation.report_writer import write_all_stage1_reports


class DeterministicEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "close elements" in t.lower() or "two numbers closer" in t.lower():
                vecs.append(np.asarray([1.0] + [0.0] * 15, dtype=np.float32))
            else:
                rng = np.random.default_rng(abs(hash(t)) % (2**32))
                vecs.append(rng.normal(size=16).astype(np.float32))
        return np.asarray(vecs, dtype=np.float32)


def test_stage1_offline_fixture_e2e_generates_all_4_reports(tmp_path: Path) -> None:
    samples = load_offline_fixture(Path("tests/fixtures/offline_code_samples.jsonl"))
    clean_res = run_cleaning_funnel(samples, CleaningConfig(min_prompt_tokens=5, min_response_tokens=10), TokenCounter(None))
    enc = DeterministicEncoder()
    dedup_res = run_three_stage_dedup(clean_res.kept, DedupConfig(minhash_num_perm=256), encoder=enc, embedding_cache_path=tmp_path / "embs.npz")
    teacher_pool = stratified_sample_by_source(dedup_res.kept, n=min(12, len(dedup_res.kept)), seed=42)
    teacher_scores = {s.id: (4.2 if idx >= 4 else 1.5) for idx, s in enumerate(teacher_pool)}
    clf_res = train_and_filter_quality(dedup_res.kept, dedup_res.embeddings, teacher_scores, ClassifierConfig(cv_folds=4))
    benchmarks = [
        BenchmarkProblem(
            "HumanEval/0",
            "humaneval_plus",
            "has_close_elements",
            "Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]
    decontam_res = run_dual_decontamination(clf_res.kept, benchmarks, DecontamConfig(), encoder=enc, sample_embeddings=dedup_res.embeddings)

    paths = write_all_stage1_reports(
        tmp_path / "reports",
        clean_res,
        dedup_res,
        clf_res,
        decontam_res,
        runtime_records={"cleaning": {"elapsed_sec": 0.1, "peak_python_mb": 1.0}},
    )
    assert len(clean_res.python_dirty_pool) >= len(clean_res.kept)
    assert len(paths) == 4
    assert "阈值敏感性" in paths["dedup_report"].read_text(encoding="utf-8")
    assert "阈值敏感性" in paths["decontamination_report"].read_text(encoding="utf-8")
