from __future__ import annotations

import numpy as np

from src.common.schemas import CodeSample
from src.curation.quality_classifier import (
    ClassifierConfig,
    extract_ast_features,
    extract_code_quality_features,
    parse_teacher_score,
    stratified_sample_by_source,
    train_and_filter_quality,
)


def test_stratified_sample_covers_all_sources_proportionally() -> None:
    samples = (
        [CodeSample(id=f"a_{i}", source="code_alpaca", instruction="q", response="r") for i in range(60)]
        + [CodeSample(id=f"e_{i}", source="evol_instruct_code", instruction="q", response="r") for i in range(30)]
        + [CodeSample(id=f"m_{i}", source="magicoder_oss", instruction="q", response="r") for i in range(10)]
    )
    picked = stratified_sample_by_source(samples, n=20, seed=42)
    assert len(picked) == 20
    counts = {src: sum(1 for s in picked if s.source == src) for src in ("code_alpaca", "evol_instruct_code", "magicoder_oss")}
    assert counts["code_alpaca"] >= 10 and counts["evol_instruct_code"] >= 5 and counts["magicoder_oss"] >= 2


def test_no_in_sample_leakage_labeled_uses_oof_and_unlabeled_uses_full_fit() -> None:
    assert parse_teacher_score('{"score": 4, "reason": "ok"}') == 4.0
    assert extract_ast_features("def f(x):\n    return x\n").shape == (5,)
    probe = CodeSample(
        id="probe",
        source="test",
        instruction="Solve task",
        response="Explanation\n```python\ndef f(x: int) -> int:\n    '''doc'''\n    return x\n```",
        extracted_code="def f(x: int) -> int:\n    '''doc'''\n    return x\n",
        prompt_tokens=10,
        response_tokens=30,
    )
    assert extract_code_quality_features(probe).shape == (19,)

    rng = np.random.default_rng(42)
    samples, emb_map, teacher_scores = [], {}, {}
    for i in range(60):
        high = i >= 20
        code = (
            "def solve(nums):\n    res = 0\n    for x in nums:\n        if x > 0:\n            res += x\n    return res\n"
            if high
            else "def f(x):\n    return x\n"
        )
        sid = f"s_{i}"
        samples.append(
            CodeSample(
                id=sid,
                source="test",
                instruction=f"Task {i}",
                response=code,
                extracted_code=code,
                prompt_tokens=20,
                response_tokens=80 if high else 25,
            )
        )
        emb_map[sid] = rng.normal(loc=1.0 if high else -1.0, scale=0.25, size=8).astype(np.float32)
        if i < 40:
            teacher_scores[sid] = 4.5 if high else 1.2

    res = train_and_filter_quality(samples, emb_map, teacher_scores, ClassifierConfig(min_predicted_score=2.5, drop_bottom_quantile=0.30, cv_folds=5))
    assert res.cv_metrics["spearman"] > 0.7
    assert res.cv_metrics["binary_f1"] > 0.8

    # Critical anti-leakage regression check: labeled samples MUST be tagged "oof", unlabeled MUST be tagged "full_fit"
    all_scored = res.kept + res.dropped
    for s in all_scored:
        if s.id in teacher_scores:
            assert s.meta["quality_score_source"] == "oof"
        else:
            assert s.meta["quality_score_source"] == "full_fit"
