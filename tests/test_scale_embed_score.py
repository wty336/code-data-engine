"""Stage 3A/3B 的单测（M3）。

这个文件刻意**不加载任何真模型、不连任何真 API**：

* 编码器用一个按文本 CRC32 播种的确定性假编码器 —— 同一段代码永远得到同一个向量，
  这样「同文本同向量」这条 L3 依赖的性质可以被断言；
* 教师打分用一个假 backend，只验证 prompt 渲染、断点续传、解析与双打分一致性；
* LightGBM 只用几十行合成数据跑通 OOF 与全量打分两条路径，不等真教师标签。

真数字（docs/s、GPU 利用率、OOF Spearman、教师 κ）等云端 M3 跑完再进报告 03。
"""

from __future__ import annotations

import json
import math
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from src.common.async_llm import LLMResponse
from src.scale.ray_embed_score import (
    AST_FEATURE_KEYS,
    DEFAULT_MAX_CHARS,
    EMBEDDING_ARROW_SCHEMA,
    EMBEDDING_DIM,
    QualityModel,
    apply_quality_scores,
    build_feature_matrix,
    build_quality_features,
    build_teacher_prompt,
    calibrate_language_thresholds,
    cohens_kappa,
    double_score_agreement,
    encode_rows,
    evaluate_quality_by_lang,
    load_teacher_scores,
    make_oof_predictions,
    parse_teacher_score,
    quality_feature_names,
    quality_metrics,
    run_local_embed,
    run_ray_embed,
    score_shards,
    score_teacher_pool,
    stratified_teacher_sample,
    summarise_scores,
    table_to_vectors,
    train_quality_model,
    truncate_for_embedding,
)
from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA, hash_content
from src.scale.semdedup_faiss import load_embeddings
from src.scale.sharded_io import commit_shard, read_shard_rows, shard_paths


# --------------------------------------------------------------------------- #
# 测试替身
# --------------------------------------------------------------------------- #
class HashEncoder:
    """Deterministic fake encoder: same text → same unit vector."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim

    def encode(self, texts):
        rows = []
        for text in texts:
            rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
            vector = rng.standard_normal(self.dim).astype(np.float32)
            rows.append(vector / np.linalg.norm(vector))
        return np.vstack(rows)


class WrongDimEncoder(HashEncoder):
    def __init__(self) -> None:
        super().__init__(dim=8)


class NanEncoder(HashEncoder):
    def encode(self, texts):
        vectors = super().encode(texts)
        vectors[0, 0] = float("nan")
        return vectors


class FakeTeacherBackend:
    """Always answers ``{"score": 4, ...}`` and counts how often it was asked."""

    def __init__(self, score: int = 4) -> None:
        self.score = score
        self.calls = 0

    async def complete(self, item_id, system_prompt, user_prompt, temperature):
        self.calls += 1
        text = json.dumps({"score": self.score, "reason": "fake"})
        return LLMResponse(text=text, prompt_tokens=10, completion_tokens=5)


# --------------------------------------------------------------------------- #
# 夹具
# --------------------------------------------------------------------------- #
def _row(
    doc_id: str,
    *,
    lang: str = "python",
    content: str | None = None,
    repo_name: str = "owner/repo",
    repo_path: str = "src/mod.py",
    ast_metrics_json: str = "{}",
    size_bytes: int | None = None,
) -> dict:
    content = content if content is not None else f"def f_{doc_id}():\n    return 1\n"
    return {
        "doc_id": doc_id,
        "lang": lang,
        "content": content,
        "repo_name": repo_name,
        "repo_path": repo_path,
        "license": "mit",
        "size_bytes": len(content.encode("utf-8")) if size_bytes is None else size_bytes,
        "content_sha256": hash_content(content),
        "ast_metrics_json": ast_metrics_json,
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def _write_stage1(stage1_dir: Path, rows: list[dict], *, per_shard: int = 4) -> int:
    """Commit ``rows`` as ``per_shard``-row Stage 1 shards; return the shard count."""
    stage1_dir.mkdir(parents=True, exist_ok=True)
    shard_count = 0
    for index in range(0, len(rows), per_shard):
        commit_shard(
            stage1_dir,
            shard_count,
            rows[index : index + per_shard],
            schema=CODE_FILE_RECORD_ARROW_SCHEMA,
        )
        shard_count += 1
    return shard_count


# --------------------------------------------------------------------------- #
# 1. 文本准备
# --------------------------------------------------------------------------- #
def test_truncate_keeps_short_text() -> None:
    text = "def f():\n    return 1\n"
    assert truncate_for_embedding(text) == text.strip()


def test_truncate_cuts_at_line_boundary_within_budget() -> None:
    lines = [f"line_{index:04d} = '{'x' * 40}'" for index in range(200)]
    text = "\n".join(lines)
    assert len(text) > DEFAULT_MAX_CHARS
    head = truncate_for_embedding(text, max_chars=DEFAULT_MAX_CHARS)
    assert len(head) <= DEFAULT_MAX_CHARS
    # 截断落在行边界：最后一行必须与原文某一行完全一致，不能是半行。
    assert head.splitlines()[-1] in lines


def test_truncate_rejects_non_positive_budget() -> None:
    with pytest.raises(ValueError, match="max_chars"):
        truncate_for_embedding("x", max_chars=0)


def test_truncate_with_tokenizer_uses_token_budget() -> None:
    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

        def decode(self, ids):
            return " ".join(f"tok{index}" for index in ids)

    text = " ".join(f"word{index}" for index in range(50))
    head = truncate_for_embedding(text, tokenizer=FakeTokenizer(), max_tokens=10)
    assert head.split() == [f"tok{index}" for index in range(10)]


# --------------------------------------------------------------------------- #
# 2. 记录 → 向量
# --------------------------------------------------------------------------- #
def test_encode_rows_emits_one_record_per_row() -> None:
    rows = [_row(f"p_00001_{index:06d}") for index in range(5)]
    records = list(encode_rows(rows, HashEncoder(), batch_size=2))
    assert [record["doc_id"] for record in records] == [row["doc_id"] for row in rows]
    assert [record["lang"] for record in records] == ["python"] * 5
    assert all(len(record["embedding"]) == EMBEDDING_DIM for record in records)
    assert all(math.isnan(record["quality_score"]) for record in records)
    for record in records:
        norm = float(np.linalg.norm(np.asarray(record["embedding"], dtype=np.float32)))
        assert abs(norm - 1.0) < 5e-3  # float16 落盘的量化误差


def test_encode_rows_is_deterministic_per_text() -> None:
    row = _row("p_00001_000000", content="print('hello')\n")
    first = next(iter(encode_rows([row], HashEncoder())))["embedding"]
    second = next(iter(encode_rows([row], HashEncoder())))["embedding"]
    assert first == second


def test_encode_rows_attaches_known_quality_scores() -> None:
    rows = [_row("p_00001_000000"), _row("p_00001_000001")]
    records = list(
        encode_rows(rows, HashEncoder(), quality_scores={"p_00001_000001": 4.25})
    )
    assert math.isnan(records[0]["quality_score"])
    assert records[1]["quality_score"] == pytest.approx(4.25)


def test_encode_rows_rejects_wrong_dimension() -> None:
    with pytest.raises(ValueError, match="expected 384"):
        list(encode_rows([_row("p_00001_000000")], WrongDimEncoder()))


def test_encode_rows_rejects_non_finite_vector() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        list(encode_rows([_row("p_00001_000000")], NanEncoder()))


# --------------------------------------------------------------------------- #
# 3. 分片写出 / 本地全量路径
# --------------------------------------------------------------------------- #
def test_local_embed_roundtrips_through_semdedup_loader(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    rows = [_row(f"p_00001_{index:06d}") for index in range(9)]
    _write_stage1(stage1, rows, per_shard=4)

    summary = run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    assert summary["rows_encoded"] == 9
    assert summary["shards_written"] == 3
    assert summary["layout"].startswith("1:1")

    doc_ids, matrix, quality = load_embeddings(emb)
    assert matrix.shape == (9, EMBEDDING_DIM)
    assert set(doc_ids) == {row["doc_id"] for row in rows}
    assert quality == {}


def test_local_embed_resumes_at_shard_granularity(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(6)], per_shard=3)
    first = run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    assert first["shards_written"] == 2

    before = {path.name: path.read_bytes() for path in emb.glob("*.parquet")}
    second = run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    assert second["shards_written"] == 0
    assert second["shards_skipped"] == 2
    assert second["rows_encoded"] == 0
    after = {path.name: path.read_bytes() for path in emb.glob("*.parquet")}
    assert before == after  # 续跑不重写，字节也不变


def test_local_embed_filters_languages(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    rows = [
        _row("p_00001_000000", lang="python"),
        _row("j_00001_000000", lang="javascript"),
        _row("p_00001_000001", lang="python"),
    ]
    _write_stage1(stage1, rows, per_shard=3)

    summary = run_local_embed(
        stage1, emb, encoder=HashEncoder(), languages=["python"], show_progress=False
    )
    assert summary["rows_encoded"] == 2
    doc_ids, matrix, _ = load_embeddings(emb)
    assert doc_ids == ["p_00001_000000", "p_00001_000001"]
    assert matrix.shape == (2, EMBEDDING_DIM)


def test_local_embed_limit_rows_requires_fresh_directory(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(6)])
    with pytest.raises(ValueError, match="limit_rows"):
        run_local_embed(
            stage1,
            tmp_path / "emb",
            encoder=HashEncoder(),
            limit_rows=2,
            show_progress=False,
        )


def test_local_embed_limit_rows_writes_partial_but_honest_shard(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(6)])
    summary = run_local_embed(
        stage1,
        emb,
        encoder=HashEncoder(),
        limit_rows=2,
        resume=False,
        show_progress=False,
    )
    assert summary["rows_encoded"] == 2
    doc_ids, _, _ = load_embeddings(emb)
    assert doc_ids == ["p_00001_000000", "p_00001_000001"]


def test_local_embed_rejects_unknown_language(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    _write_stage1(stage1, [_row("p_00001_000000")])
    with pytest.raises(ValueError, match="unknown languages"):
        run_local_embed(
            stage1, tmp_path / "emb", encoder=HashEncoder(), languages=["rust"]
        )


def test_local_embed_requires_committed_stage1_shards(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_local_embed(tmp_path / "missing", tmp_path / "emb", encoder=HashEncoder())


# --------------------------------------------------------------------------- #
# 4. 质量特征
# --------------------------------------------------------------------------- #
def test_feature_names_cover_embedding_static_and_language() -> None:
    names = quality_feature_names()
    assert len(names) == EMBEDDING_DIM + len(AST_FEATURE_KEYS) + 4 + 3
    assert names[-3:] == ["lang_python", "lang_javascript", "lang_cpp"]


def test_build_quality_features_one_hot_and_log_counts() -> None:
    metrics = {
        "n_functions": 10,
        "n_lines": 100,
        "n_bytes": 400,
        "n_identifiers": 20,
        "n_unique_identifiers": 10,
        "comment_ratio": 0.25,
    }
    features = build_quality_features(
        np.full(EMBEDDING_DIM, 0.01, dtype=np.float32), metrics, "cpp"
    )
    assert features.shape == (len(quality_feature_names()),)
    offset = EMBEDDING_DIM
    assert features[offset + AST_FEATURE_KEYS.index("n_functions")] == pytest.approx(
        math.log1p(10)
    )
    assert features[offset + AST_FEATURE_KEYS.index("comment_ratio")] == pytest.approx(0.25)
    derived = offset + len(AST_FEATURE_KEYS)
    assert features[derived + 0] == pytest.approx(10.0)  # functions_per_100_lines
    assert features[derived + 1] == pytest.approx(0.5)  # identifier_diversity
    assert features[derived + 2] == pytest.approx(4.0)  # bytes_per_line
    assert features[derived + 3] == pytest.approx(0.0)
    assert list(features[-3:]) == [0.0, 0.0, 1.0]


def test_build_quality_features_parses_stored_json() -> None:
    stored = json.dumps({"n_functions": 3, "n_lines": 30, "parse_error": "boom"})
    features = build_quality_features(np.zeros(EMBEDDING_DIM), stored, "python")
    offset = EMBEDDING_DIM
    assert features[offset + AST_FEATURE_KEYS.index("n_functions")] == pytest.approx(
        math.log1p(3)
    )
    assert features[offset + len(AST_FEATURE_KEYS) + 3] == pytest.approx(1.0)


@pytest.mark.parametrize("ast_metrics", ["{}", "", None, "not json", {"n_lines": 5}])
def test_build_quality_features_is_total_over_metrics(ast_metrics) -> None:
    features = build_quality_features(np.zeros(EMBEDDING_DIM), ast_metrics, "javascript")
    assert np.all(np.isfinite(features))


def test_build_feature_matrix_rejects_misalignment() -> None:
    embeddings = np.zeros((2, EMBEDDING_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="length mismatch"):
        build_feature_matrix(embeddings, ["{}"], ["python", "python"])


# --------------------------------------------------------------------------- #
# 5. OOF 蒸馏与指标
# --------------------------------------------------------------------------- #
def _synthetic_quality_data(
    n: int = 200, *, dim: int = 12, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    features = rng.standard_normal((n, dim)).astype(np.float32)
    labels = np.clip(2.5 + 1.2 * features[:, 0] + rng.normal(0, 0.3, n), 0.0, 5.0)
    return features, labels.astype(np.float32)


def test_oof_predictions_cover_every_row_and_track_labels() -> None:
    features, labels = _synthetic_quality_data(160)
    report = make_oof_predictions(features, labels, folds=4, n_estimators=40)
    assert report.predictions.shape == (160,)
    assert not np.isnan(report.predictions).any()
    assert report.folds == 4
    assert len(report.per_fold) == 4
    assert all(entry["spearman"] > 0.3 for entry in report.per_fold)


def test_oof_respects_repo_groups() -> None:
    features, labels = _synthetic_quality_data(120)
    groups = [f"repo{index % 3}" for index in range(120)]
    report = make_oof_predictions(features, labels, groups=groups, folds=5, n_estimators=40)
    assert report.folds == 3  # 只有 3 个仓库 → 只能切 3 折


def test_oof_reports_per_language_metrics() -> None:
    features, labels = _synthetic_quality_data(120)
    langs = ["python"] * 60 + ["cpp"] * 60
    report = make_oof_predictions(features, labels, langs=langs, folds=3, n_estimators=40)
    assert set(report.per_lang) == {"python", "cpp"}
    assert report.per_lang["python"]["n"] == 60.0


def test_oof_rejects_non_finite_labels() -> None:
    features, labels = _synthetic_quality_data(50)
    labels[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        make_oof_predictions(features, labels, folds=2, n_estimators=20)


def test_quality_metrics_perfect_prediction() -> None:
    labels = np.array([0, 1, 2, 3, 4, 5], dtype=np.float32)
    metrics = quality_metrics(labels, labels)
    assert metrics["spearman"] == pytest.approx(1.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_quality_metrics_handles_constant_slice() -> None:
    metrics = quality_metrics([3.0, 3.0], [3.0, 3.0])
    assert math.isnan(metrics["spearman"])


def test_evaluate_quality_by_lang_groups_rows() -> None:
    labels = [4.0, 4.0, 3.0, 3.0]
    predictions = [4.0, 4.0, 3.0, 3.0]
    per_lang = evaluate_quality_by_lang(labels, predictions, ["python", "python", "cpp", "cpp"])
    assert set(per_lang) == {"python", "cpp"}
    assert per_lang["python"]["n"] == 2.0


def test_train_quality_model_predicts_in_range() -> None:
    features, labels = _synthetic_quality_data(120, dim=len(quality_feature_names()))
    model = train_quality_model(features, labels, n_estimators=40)
    assert isinstance(model, QualityModel)
    predictions = model.predict(features[:10])
    assert predictions.shape == (10,)
    assert np.all((predictions >= 0.0) & (predictions <= 5.0))


# --------------------------------------------------------------------------- #
# 6. 教师打分与双打分信度
# --------------------------------------------------------------------------- #
def test_build_teacher_prompt_fences_and_truncates() -> None:
    long_code = "x = 1\n" * 2000
    prompt = build_teacher_prompt(_row("p_00001_000000", content=long_code), max_chars=500)
    assert "```python" in prompt
    assert prompt.count("```") == 2
    assert len(prompt) < len(long_code)
    assert "仓库：owner/repo" in prompt


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"score": 4, "reason": "ok"}', 4),
        ("评分：3", 3),
        ("score: 2", 2),
        ("5", 5),
        ("0", 0),
        ("no score here", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_teacher_score_variants(text, expected) -> None:
    assert parse_teacher_score(text) == expected


def test_stratified_teacher_sample_respects_quota_and_size_spread() -> None:
    rows = [
        _row(f"p_00001_{index:06d}", size_bytes=100 + index * 100) for index in range(100)
    ]
    picked = stratified_teacher_sample(rows, per_lang={"python": 10}, seed=7)
    assert len(picked) == 10
    sizes = [row["size_bytes"] for row in picked]
    assert min(sizes) <= 2000 and max(sizes) >= 8000


def test_stratified_teacher_sample_returns_whole_pool_when_quota_exceeds() -> None:
    rows = [_row(f"p_00001_{index:06d}") for index in range(3)]
    picked = stratified_teacher_sample(rows, per_lang={"python": 10})
    assert len(picked) == 3


def test_teacher_pool_scores_and_resumes(tmp_path: Path) -> None:
    rows = [_row(f"p_00001_{index:06d}") for index in range(4)]
    output = tmp_path / "teacher.jsonl"
    backend = FakeTeacherBackend(score=4)

    stats = score_teacher_pool(
        rows,
        backend=backend,
        output_path=output,
        concurrency=2,
        max_budget_rmb=1.0,
        show_progress=False,
    )
    assert stats["scored"] == 4
    assert backend.calls == 4
    scores = load_teacher_scores(output)
    assert set(scores.values()) == {4}

    resumed = score_teacher_pool(
        rows,
        backend=backend,
        output_path=output,
        concurrency=2,
        max_budget_rmb=1.0,
        show_progress=False,
    )
    assert resumed["skipped"] == 4
    assert backend.calls == 4  # 没有重复调用


def test_cohens_kappa_degenerate_cases() -> None:
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == pytest.approx(1.0)
    assert math.isnan(cohens_kappa([3, 3, 3], [3, 3, 3]))
    assert cohens_kappa([0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 0]) < 1.0


def test_double_score_agreement_reports_kappa_and_exact_rate() -> None:
    first = {"a": 4, "b": 3, "c": 2}
    second = {"a": 4, "b": 3, "c": 1}
    agreement = double_score_agreement(first, second)
    assert agreement["n"] == 3.0
    assert agreement["exact_agreement"] == pytest.approx(2 / 3)
    assert agreement["cohens_kappa_quadratic"] > 0.0


def test_double_score_agreement_refuses_disjoint_raters() -> None:
    with pytest.raises(ValueError, match="share no doc_id"):
        double_score_agreement({"a": 3}, {"b": 3})


# --------------------------------------------------------------------------- #
# 7. 阈值校准与回写
# --------------------------------------------------------------------------- #
def test_calibrate_thresholds_applies_floor() -> None:
    thresholds = calibrate_language_thresholds(
        {"python": [1.0, 1.0, 1.0, 1.0], "cpp": [3.0, 3.2, 3.4, 3.6]}
    )
    assert thresholds["python"] == pytest.approx(2.2)  # 分位数 1.0 被 floor 抬起
    assert thresholds["cpp"] == pytest.approx(float(np.quantile([3.0, 3.2, 3.4, 3.6], 0.25)))


def test_calibrate_thresholds_rejects_bad_quantile() -> None:
    with pytest.raises(ValueError, match="bottom_quantile"):
        calibrate_language_thresholds({"python": [3.0]}, bottom_quantile=1.0)


def test_summarise_scores_reports_quantiles() -> None:
    report = summarise_scores({"python": [1.0, 2.0, 3.0, 4.0], "cpp": []})
    assert report["python"]["p50"] == pytest.approx(2.5)
    assert "cpp" not in report


def test_apply_quality_scores_filters_and_keeps_unscored(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    out = tmp_path / "out"
    rows = [
        _row("p_00001_000000", content="good code\n"),
        _row("p_00001_000001", content="bad code\n"),
        _row("p_00001_000002", content="unscored code\n"),
        _row("j_00001_000000", lang="javascript", content="js code\n"),
        _row("j_00001_000001", lang="javascript", content="js worse\n"),
    ]
    _write_stage1(stage1, rows, per_shard=5)
    scores = {
        "p_00001_000000": 4.0,
        "p_00001_000001": 1.5,
        "j_00001_000000": 3.0,
        "j_00001_000001": 2.0,
    }
    summary = apply_quality_scores(
        stage1,
        out,
        scores=scores,
        thresholds={"python": 3.0, "javascript": 2.5},
        show_progress=False,
    )
    assert summary["rows_in"] == 5
    assert summary["rows_out"] == 3
    assert summary["rows_dropped"] == 2
    assert summary["retention"] == pytest.approx(3 / 5)
    assert summary["dropped_by_lang"] == {"python": 1, "javascript": 1}

    written = {row["doc_id"]: row for row in read_shard_rows(out / "shard_00000.parquet")}
    assert set(written) == {"p_00001_000000", "p_00001_000002", "j_00001_000000"}
    assert written["p_00001_000000"]["quality_score"] == pytest.approx(4.0)
    assert math.isnan(written["p_00001_000002"]["quality_score"])


def test_apply_quality_scores_is_resumable(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    out = tmp_path / "out"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(6)], per_shard=3)
    scores = {f"p_00001_{index:06d}": 4.0 for index in range(6)}
    first = apply_quality_scores(stage1, out, scores=scores, show_progress=False)
    assert first["shards_written"] == 2
    second = apply_quality_scores(stage1, out, scores=scores, show_progress=False)
    assert second["shards_written"] == 0
    assert second["shards_skipped"] == 2


# --------------------------------------------------------------------------- #
# 8. 全量打分（逐分片 join）
# --------------------------------------------------------------------------- #
def test_score_shards_joins_ast_metrics_per_shard(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    metrics = json.dumps({"n_functions": 2, "n_lines": 20, "n_bytes": 200})
    rows = [
        _row(f"p_00001_{index:06d}", ast_metrics_json=metrics) for index in range(4)
    ]
    _write_stage1(stage1, rows, per_shard=4)
    run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)

    feature_dim = len(quality_feature_names())
    rng = np.random.default_rng(3)
    train_x = rng.standard_normal((40, feature_dim)).astype(np.float32)
    train_y = np.clip(2.5 + train_x[:, 0], 0.0, 5.0).astype(np.float32)
    model = train_quality_model(train_x, train_y, n_estimators=40)

    scores = score_shards(stage1, emb, model, show_progress=False)
    assert len(scores.scores) == 4
    assert all(0.0 <= value <= 5.0 for value in scores.scores.values())
    assert scores.by_lang["python"].__len__() == 4


def test_score_shards_refuses_missing_alignment(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(6)], per_shard=3)
    run_local_embed(
        stage1, emb, encoder=HashEncoder(), limit_rows=3, resume=False, show_progress=False
    )
    feature_dim = len(quality_feature_names())
    model = train_quality_model(
        np.zeros((4, feature_dim), dtype=np.float32), np.ones(4, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="embedding 分片缺"):
        score_shards(stage1, emb, model, show_progress=False)


def test_table_to_vectors_rejects_dim_mismatch() -> None:
    table = pa.table(
        {
            "doc_id": ["p_00001_000000"],
            "lang": ["python"],
            "embedding": pa.array([[0.1, 0.2, 0.3]], type=pa.list_(pa.float16())),
        }
    )
    with pytest.raises(ValueError, match="embedding dim mismatch"):
        table_to_vectors(table)


def test_table_to_vectors_reads_empty_table() -> None:
    table = pa.table(
        {
            "doc_id": pa.array([], type=pa.string()),
            "lang": pa.array([], type=pa.string()),
            "embedding": pa.array([], type=pa.list_(pa.float16())),
        }
    )
    doc_ids, langs, matrix = table_to_vectors(table)
    assert doc_ids == [] and langs == []
    assert matrix.shape == (0, EMBEDDING_DIM)


# --------------------------------------------------------------------------- #
# 9. Ray 路径：缺依赖时必须给出可执行的报错，而不是 ImportError 深栈
# --------------------------------------------------------------------------- #
def test_run_ray_embed_without_ray_raises_actionable_error(tmp_path: Path) -> None:
    try:
        import ray  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="Ray"):
            run_ray_embed(tmp_path, tmp_path / "emb")
    else:  # pragma: no cover - 云端有 ray
        pytest.skip("ray 已安装，本用例只覆盖缺依赖的提示文案")


def test_embedding_shard_schema_is_stable() -> None:
    """向量分片的列名是 `semdedup_faiss.load_embeddings` 的隐式契约。"""
    assert EMBEDDING_ARROW_SCHEMA.names == ["doc_id", "lang", "embedding", "quality_score"]
    assert EMBEDDING_ARROW_SCHEMA.field("embedding").type == pa.list_(pa.float16())
    # 1:1 分片命名与 .done 提交由 sharded_io 保证
    assert shard_paths(Path("x"), 7)[0].name == "shard_00007.parquet"


def test_stage3_cli_fails_fast_before_loading_the_model(tmp_path: Path) -> None:
    """空 Stage 1 目录必须在下载模型权重之前就报错。"""
    from scripts.run_scale_stage import main

    with pytest.raises(SystemExit, match="没有已提交分片"):
        main(["--stage", "3", "--stage1-dir", str(tmp_path)])
