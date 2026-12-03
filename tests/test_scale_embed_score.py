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
    assert summary["layout"].startswith("flat output")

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
    # rows_encoded 只算本次新写；磁盘上实际有多少必须单独给出，否则"全续跑=0 条"会误导。
    assert second["rows_on_disk"] == first["rows_encoded"] == 6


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
    assert (out / "quality_manifest.json").is_file()
    second = apply_quality_scores(stage1, out, scores=scores, show_progress=False)
    assert second["shards_written"] == 0
    assert second["shards_skipped"] == 2


def test_apply_quality_scores_refuses_resume_after_model_changed(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    out = tmp_path / "out"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(4)], per_shard=2)
    scores = {f"p_00001_{index:06d}": 4.0 for index in range(4)}
    apply_quality_scores(stage1, out, scores=scores, show_progress=False)
    rescored = {f"p_00001_{index:06d}": 1.0 for index in range(4)}
    with pytest.raises(ValueError, match="分数指纹"):
        apply_quality_scores(stage1, out, scores=rescored, show_progress=False)


def test_apply_quality_scores_refuses_resume_after_threshold_changed(
    tmp_path: Path,
) -> None:
    stage1 = tmp_path / "stage1"
    out = tmp_path / "out"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(4)], per_shard=2)
    scores = {f"p_00001_{index:06d}": 2.5 for index in range(4)}
    apply_quality_scores(
        stage1, out, scores=scores, thresholds={"python": 2.0}, show_progress=False
    )
    with pytest.raises(ValueError, match="阈值"):
        apply_quality_scores(
            stage1, out, scores=scores, thresholds={"python": 3.0}, show_progress=False
        )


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


def test_score_shards_refuses_incomplete_embedding_run(tmp_path: Path) -> None:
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
    with pytest.raises(ValueError, match="3A 未完成"):
        score_shards(stage1, emb, model, show_progress=False)


def test_score_shards_refuses_embedding_without_manifest(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row("p_00001_000000")], per_shard=1)
    # 手工造一个看起来"已完成"的 emb 分片，但没有 manifest —— Ray 路径的形态。
    commit_shard(
        emb,
        0,
        [
            {
                "doc_id": "p_00001_000000",
                "lang": "python",
                "embedding": [0.0] * EMBEDDING_DIM,
                "quality_score": float("nan"),
            }
        ],
        schema=EMBEDDING_ARROW_SCHEMA,
    )
    feature_dim = len(quality_feature_names())
    model = train_quality_model(
        np.zeros((4, feature_dim), dtype=np.float32), np.ones(4, dtype=np.float32)
    )
    with pytest.raises(ValueError, match="embed_manifest"):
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
# 9. M2 的真实输入形态：语言目录 + datatrove part 目录 + 1:1 映射清单
# --------------------------------------------------------------------------- #
def _write_nested(
    root: Path, groups: dict[str, list[dict]], *, per_shard: int = 2
) -> None:
    """Create ``root/<group>/shard_XXXXX.parquet`` shards for each group."""
    for group, rows in groups.items():
        directory = root / group
        for offset in range(0, len(rows), per_shard):
            commit_shard(
                directory,
                offset // per_shard,
                rows[offset : offset + per_shard],
                schema=CODE_FILE_RECORD_ARROW_SCHEMA,
            )


def test_discover_shard_groups_handles_flat_part_and_language_layouts(
    tmp_path: Path,
) -> None:
    from src.scale.ray_embed_score import discover_shard_groups

    flat = tmp_path / "flat"
    _write_stage1(flat, [_row("p_00001_000000")])
    assert [group.name for group in discover_shard_groups(flat)] == [""]

    nested = tmp_path / "l2"
    _write_nested(
        nested,
        {
            "python/part-00000": [_row("p_00001_000000")],
            "python/part-00001": [_row("p_00001_000001")],
            "cpp/part-00000": [_row("c_00001_000000", lang="cpp")],
        },
    )
    names = [group.name for group in discover_shard_groups(nested)]
    assert names == ["cpp/part-00000", "python/part-00000", "python/part-00001"]


def test_local_embed_reads_nested_part_dirs_with_global_indexes(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import plan_shard_units, read_embed_manifest

    stage1 = tmp_path / "l2"
    emb = tmp_path / "emb" / "python"
    _write_nested(
        stage1,
        {
            "python/part-00000": [_row("p_00001_000000"), _row("p_00001_000001")],
            "python/part-00001": [_row("p_00001_000002")],
        },
    )
    summary = run_local_embed(
        stage1 / "python", emb, encoder=HashEncoder(), show_progress=False
    )
    assert summary["shards_planned"] == 2
    assert summary["shards_written"] == 2
    assert summary["rows_encoded"] == 3
    assert summary["input_groups"] == 2

    doc_ids, matrix, _ = load_embeddings(emb)
    assert doc_ids == ["p_00001_000000", "p_00001_000001", "p_00001_000002"]
    assert matrix.shape == (3, EMBEDDING_DIM)

    manifest = read_embed_manifest(emb)
    assert manifest is not None
    assert [entry["output_index"] for entry in manifest["mapping"]] == [0, 1]
    assert [entry["group"] for entry in manifest["mapping"]] == [
        "part-00000",
        "part-00001",
    ]
    # 全局索引与 plan 一致（续跑语义靠它）
    assert [unit.output_index for unit in plan_shard_units(stage1 / "python")] == [0, 1]


def test_local_embed_resume_reports_reused_existing_truthfully(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(4)], per_shard=2)
    run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    second = run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    assert second["reused_existing"] is True
    assert second["docs_per_sec"] is None  # 没干活就不能报吞吐


def test_local_embed_refuses_resume_after_input_shard_set_changed(
    tmp_path: Path,
) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(2)], per_shard=1)
    run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    # 输入多了一个分片：旧 .done 的索引会指向不同文档，必须拒绝而不是接着跑。
    commit_shard(
        stage1,
        2,
        [_row("p_00001_000099")],
        schema=CODE_FILE_RECORD_ARROW_SCHEMA,
    )
    with pytest.raises(ValueError, match="输入指纹"):
        run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)


def test_local_embed_refuses_resume_after_encoding_config_changed(
    tmp_path: Path,
) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row(f"p_00001_{index:06d}") for index in range(2)], per_shard=1)
    run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    with pytest.raises(ValueError, match="编码配置"):
        run_local_embed(
            stage1, emb, encoder=HashEncoder(), max_chars=512, show_progress=False
        )


def test_local_embed_refuses_shards_without_manifest(tmp_path: Path) -> None:
    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(stage1, [_row("p_00001_000000")], per_shard=1)
    commit_shard(
        emb,
        0,
        [
            {
                "doc_id": "p_00001_000000",
                "lang": "python",
                "embedding": [0.0] * EMBEDDING_DIM,
                "quality_score": float("nan"),
            }
        ],
        schema=EMBEDDING_ARROW_SCHEMA,
    )
    with pytest.raises(ValueError, match="embed_manifest"):
        run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)


def test_score_shards_works_on_nested_input(tmp_path: Path) -> None:
    stage1 = tmp_path / "l2"
    emb = tmp_path / "emb" / "python"
    metrics = json.dumps({"n_functions": 2, "n_lines": 20})
    rows = [
        _row(f"p_00001_{index:06d}", ast_metrics_json=metrics) for index in range(4)
    ]
    _write_nested(stage1, {"python/part-00000": rows[:2], "python/part-00001": rows[2:]})
    run_local_embed(stage1 / "python", emb, encoder=HashEncoder(), show_progress=False)

    feature_dim = len(quality_feature_names())
    rng = np.random.default_rng(5)
    model = train_quality_model(
        rng.standard_normal((40, feature_dim)).astype(np.float32),
        np.clip(2.5 + rng.standard_normal(40), 0.0, 5.0).astype(np.float32),
        n_estimators=40,
    )
    scores = score_shards(stage1 / "python", emb, model, show_progress=False)
    assert len(scores.scores) == 4


def test_apply_quality_scores_flattens_nested_input(tmp_path: Path) -> None:
    stage1 = tmp_path / "l2"
    out = tmp_path / "scored"
    rows = [_row(f"p_00001_{index:06d}") for index in range(4)]
    _write_nested(stage1, {"python/part-00000": rows[:2], "python/part-00001": rows[2:]})
    summary = apply_quality_scores(
        stage1 / "python",
        out,
        scores={row["doc_id"]: 4.0 for row in rows},
        show_progress=False,
    )
    assert summary["rows_in"] == 4
    assert summary["rows_out"] == 4
    assert sorted(path.name for path in out.glob("shard_*.parquet")) == [
        "shard_00000.parquet",
        "shard_00001.parquet",
    ]


def test_group_keys_prefers_cluster_then_repo_then_doc() -> None:
    from src.scale.ray_embed_score import group_keys

    rows = [
        {"doc_id": "a", "cluster_id": 7, "repo_name": "r/a"},
        {"doc_id": "b", "cluster_id": None, "repo_name": "r/b"},
        {"doc_id": "c", "cluster_id": None, "repo_name": ""},
    ]
    assert group_keys(rows) == ["cluster_7", "repo_r/b", "doc_c"]


# --------------------------------------------------------------------------- #
# 10. Ray 路径：缺依赖时必须给出可执行的报错，而不是 ImportError 深栈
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


# --------------------------------------------------------------------------- #
# 11. Ray 预处理的语言过滤 + 3B 分数读取 + 流式教师抽样
# --------------------------------------------------------------------------- #
def test_prepare_ray_batch_filters_languages_before_the_gpu() -> None:
    """`--embed-ray --langs python` 若不在此过滤，会静默把三语言一起编码。"""
    from src.scale.ray_embed_score import _prepare_ray_batch

    batch = pa.table(
        {
            "doc_id": ["a", "b", "c"],
            "lang": ["python", "javascript", "python"],
            "content": ["x" * 10, "y" * 10, "z" * 3],
        }
    )
    out = _prepare_ray_batch(batch, max_chars=4, languages=["python"])
    assert out.column("doc_id").to_pylist() == ["a", "c"]
    assert out.column("text").to_pylist() == ["xxxx", "zzz"]
    # 全部被过滤掉的 batch 也要返回合法空表，而不是让 Ray 拿到 None
    empty = _prepare_ray_batch(batch, languages=["cpp"])
    assert empty.num_rows == 0
    assert empty.column_names == ["doc_id", "lang", "text"]


def test_load_scored_quality_keeps_unscored_as_nan(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import load_scored_quality

    scored = tmp_path / "scored"
    good = _row("p_00001_000000")
    good["quality_score"] = 4.25
    unscored = _row("p_00001_000001")  # 保持 NaN：未打分 ≠ 低分
    commit_shard(
        scored, 0, [good, unscored], schema=CODE_FILE_RECORD_ARROW_SCHEMA
    )
    scores = load_scored_quality(scored)
    assert scores["p_00001_000000"] == pytest.approx(4.25)
    assert math.isnan(scores["p_00001_000001"])


def test_load_scored_quality_rejects_empty_dir(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import load_scored_quality

    with pytest.raises(FileNotFoundError, match="apply_quality_scores"):
        load_scored_quality(tmp_path)


def test_stream_teacher_sample_reads_nested_layout(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import stream_teacher_sample

    stage1 = tmp_path / "l2"
    py_rows = [
        _row(f"p_00001_{index:06d}", size_bytes=100 + index * 100) for index in range(50)
    ]
    js_rows = [
        _row(f"j_00001_{index:06d}", lang="javascript", size_bytes=100 + index * 100)
        for index in range(30)
    ]
    _write_nested(
        stage1,
        {
            "python/part-00000": py_rows[:25],
            "python/part-00001": py_rows[25:],
            "javascript/part-00000": js_rows,
        },
        per_shard=10,
    )

    sample = stream_teacher_sample(
        stage1, per_lang={"python": 5, "javascript": 3}, seed=7
    )
    assert len(sample) == 8
    assert {row["lang"] for row in sample} == {"python", "javascript"}
    assert all("content" in row for row in sample)  # 回捞的是完整行
    py_sizes = sorted(row["size_bytes"] for row in sample if row["lang"] == "python")
    assert py_sizes[0] <= 600  # 覆盖小体积分位
    assert py_sizes[-1] >= 4000  # 覆盖大体积分位


def test_stream_teacher_sample_quota_above_pool_returns_whole_language(
    tmp_path: Path,
) -> None:
    from src.scale.ray_embed_score import stream_teacher_sample

    stage1 = tmp_path / "l2"
    _write_nested(
        stage1, {"cpp/part-00000": [_row("c_00001_000000", lang="cpp")]}, per_shard=1
    )
    sample = stream_teacher_sample(stage1, per_lang={"cpp": 10})
    assert [row["doc_id"] for row in sample] == ["c_00001_000000"]

# --------------------------------------------------------------------------- #
# 12. 3B 全链路：蒸馏 → 全量打分 → 阈值回写（无 API）
# --------------------------------------------------------------------------- #
def _make_quality_pool(
    tmp_path: Path,
) -> tuple[Path, Path, dict[str, float], list[dict], list[dict]]:
    """Tiny 2-language pool + embeddings + fake teacher labels."""
    l2 = tmp_path / "l2"
    emb = tmp_path / "emb"
    py = [
        _row(
            f"p_00001_{index:06d}",
            repo_name=f"owner/repo{index % 3}",
            ast_metrics_json=json.dumps({"n_functions": index % 4, "n_lines": 10 + index}),
        )
        for index in range(8)
    ]
    js = [
        _row(
            f"j_00001_{index:06d}",
            lang="javascript",
            repo_name=f"owner/js{index % 2}",
            ast_metrics_json=json.dumps({"n_functions": index % 3, "n_lines": 8 + index}),
        )
        for index in range(6)
    ]
    _write_nested(l2, {"python/part-00000": py, "javascript/part-00000": js}, per_shard=4)
    for lang in ("python", "javascript"):
        run_local_embed(l2 / lang, emb / lang, encoder=HashEncoder(), show_progress=False)
    labels = {
        **{row["doc_id"]: float(index % 5) for index, row in enumerate(py[:6])},
        **{row["doc_id"]: float(index % 5) for index, row in enumerate(js[:4])},
    }
    return l2, emb, labels, py, js


def test_parse_stage3_only_defaults_and_validation() -> None:
    from scripts.run_scale_stage import _parse_stage3_only

    assert _parse_stage3_only(None) == ["embed"]
    assert _parse_stage3_only("teacher, score") == ["teacher", "score"]
    with pytest.raises(SystemExit, match="未知"):
        _parse_stage3_only("l1")


def test_parse_teacher_sample_respects_language_alignment() -> None:
    from scripts.run_scale_stage import _parse_teacher_sample

    assert _parse_teacher_sample(None, ["python", "cpp"]) == {
        "python": 1200,
        "cpp": 600,
    }
    assert _parse_teacher_sample("10,20", ["python", "cpp"]) == {
        "python": 10,
        "cpp": 20,
    }
    with pytest.raises(SystemExit, match="语言"):
        _parse_teacher_sample("10", ["python", "cpp"])


def test_save_and_load_quality_scores_roundtrip(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import (
        QualityScores,
        load_quality_scores,
        save_quality_scores,
    )

    scores = QualityScores(
        scores={"a": 1.23456789, "b": 2.0},
        by_lang={"python": [1.23456789, 2.0]},
    )
    path = save_quality_scores(tmp_path / "quality_scores.json", scores)
    assert not (tmp_path / "quality_scores.json.tmp").exists()
    back = load_quality_scores(path)
    assert back.scores["a"] == pytest.approx(1.234568, abs=1e-6)
    assert back.scores["b"] == pytest.approx(2.0)
    assert back.by_lang["python"] == [pytest.approx(1.234568), 2.0]


def test_train_quality_model_from_pool_and_score_pool(tmp_path: Path) -> None:
    from src.scale.ray_embed_score import (
        score_pool,
        train_quality_model_from_pool,
    )

    l2, emb, labels, py, js = _make_quality_pool(tmp_path)
    result = train_quality_model_from_pool(
        l2,
        emb,
        labels,
        langs=["python", "javascript"],
        folds=2,
        n_estimators=20,
    )
    assert result.labelled_by_lang == {"javascript": 4, "python": 6}
    assert set(result.oof.per_lang) == {"python", "javascript"}
    assert not np.isnan(result.oof.predictions).any()

    scores = score_pool(l2, emb, result.model, langs=["python", "javascript"])
    assert len(scores.scores) == len(py) + len(js)
    assert len(scores.by_lang["python"]) == len(py)
    assert all(0.0 <= value <= 5.0 for value in scores.scores.values())


def test_stage3_apply_cli_writes_scored_dirs(tmp_path: Path) -> None:
    from scripts.run_scale_stage import main
    from src.scale.ray_embed_score import (
        save_quality_scores,
        score_pool,
        train_quality_model_from_pool,
    )

    l2, emb, labels, _py, _ = _make_quality_pool(tmp_path)
    result = train_quality_model_from_pool(
        l2, emb, labels, langs=["python", "javascript"], folds=2, n_estimators=20
    )
    scores = score_pool(l2, emb, result.model, langs=["python", "javascript"])
    scores_path = save_quality_scores(tmp_path / "quality_scores.json", scores)

    exit_code = main(
        [
            "--stage", "3", "--only", "apply",
            "--l2-dir", str(l2),
            "--scored-dir", str(tmp_path / "scored"),
            "--quality-scores-out", str(scores_path),
            "--langs", "python,javascript",
            "--quality-floor", "0.0",
        ]
    )
    assert exit_code == 0
    scored_py = list((tmp_path / "scored" / "python").glob("shard_*.parquet"))
    assert scored_py and scores_path.is_file()


def test_parse_stage3_cli_accepts_teacher_flags(tmp_path: Path) -> None:
    from scripts.run_scale_stage import build_parser

    args = build_parser().parse_args(
        [
            "--stage", "3", "--only", "teacher,score,apply",
            "--teacher-sample", "1200,600,600",
            "--teacher-model", "deepseek-chat",
            "--teacher-double-model", "qwen-max",
            "--teacher-budget", "12.5",
            "--quality-folds", "4",
        ]
    )
    assert args.only == "teacher,score,apply"
    assert args.teacher_sample == "1200,600,600"
    assert args.teacher_budget == pytest.approx(12.5)
    assert args.quality_folds == 4


def test_stage3_teacher_without_api_key_fails_clearly(
    tmp_path: Path, monkeypatch
) -> None:
    from scripts.run_scale_stage import main

    l2, _, _, _, _ = _make_quality_pool(tmp_path)
    for name in ("LLM_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="API key"):
        main(
            [
                "--stage", "3", "--only", "teacher",
                "--l2-dir", str(l2),
                "--langs", "python",
                "--teacher-sample", "2",
            ]
        )


def test_quality_order_treats_nan_as_lowest() -> None:
    """NaN 表示"未打分"：必须排在所有已打分文档之后，而不是让排序结果未定义。"""
    from src.scale.semdedup_faiss import _quality_order

    order = _quality_order(3, np.array([1.0, np.nan, 3.0]))
    assert order == [2, 0, 1], "应按质量降序，NaN 降级为 0.0 排最后"


def test_discover_shard_groups_orders_by_posix_relative_name(tmp_path: Path) -> None:
    """分组名含目录分隔符时，排序键必须是 POSIX 相对路径。

    用 ``x/part-00000`` 与 ``x0part`` 这一对：POSIX 下 ``/``(47) < ``0``(48)，
    Windows 下 ``\\``(92) > ``0``(48) —— 若按 `str(path)` 排序，两台机器会给出相反的
    output_index，进而算出不同的 input_digest（续跑就会错配）。
    """
    from src.scale.ray_embed_score import plan_shard_units

    root = tmp_path / "pool"
    _write_stage1(root / "x" / "part-00000", [_row("p_00001_000000")], per_shard=1)
    _write_stage1(root / "x0part", [_row("p_00001_000001")], per_shard=1)

    units = plan_shard_units(root)
    assert [unit.group for unit in units] == ["x/part-00000", "x0part"]
    assert [unit.output_index for unit in units] == [0, 1]


def test_apply_quality_scores_reports_per_language_retention(tmp_path: Path) -> None:
    """某语言被阈值清空时必须给出 retention_by_lang 与告警，不能只体现在总数上。"""
    stage1 = tmp_path / "stage1"
    rows = [
        _row("p_00001_000000", lang="python"),
        _row("p_00001_000001", lang="python"),
        _row("c_00001_000000", lang="cpp"),
        _row("c_00001_000001", lang="cpp"),
    ]
    _write_stage1(stage1, rows, per_shard=2)
    scores = {
        "p_00001_000000": 4.5,
        "p_00001_000001": 4.0,
        "c_00001_000000": 1.0,
        "c_00001_000001": 0.5,
    }
    summary = apply_quality_scores(
        stage1,
        tmp_path / "scored",
        scores=scores,
        thresholds={"python": 2.2, "cpp": 2.2},
        show_progress=False,
    )
    assert summary["retention_by_lang"] == {"cpp": 0.0, "python": 1.0}
    assert summary["rows_on_disk"] == summary["rows_out"] == 2
    assert any("cpp" in warning for warning in summary["warnings"]), summary["warnings"]


def test_local_embed_collapses_all_languages_to_none_for_manifest_resume(
    tmp_path: Path,
) -> None:
    """`--langs python,javascript,cpp` 与省略（None）必须算同一配置，且兼容旧冒烟 manifest。"""
    from src.scale.ray_embed_score import EMBED_MANIFEST_NAME, read_embed_manifest

    stage1 = tmp_path / "stage1"
    emb = tmp_path / "emb"
    _write_stage1(
        stage1,
        [
            _row("p_00001_000000", lang="python"),
            _row("j_00001_000000", lang="javascript"),
            _row("c_00001_000000", lang="cpp"),
        ],
        per_shard=3,
    )
    first = run_local_embed(
        stage1,
        emb,
        encoder=HashEncoder(),
        languages=["python", "javascript", "cpp"],
        show_progress=False,
    )
    manifest = read_embed_manifest(emb)
    assert manifest is not None
    assert manifest["config"]["languages"] is None

    # 不传 languages 续跑（Python 默认）应直接复用；子集仍必须拒绝。
    resumed = run_local_embed(stage1, emb, encoder=HashEncoder(), show_progress=False)
    assert resumed["reused_existing"] is True
    assert resumed["rows_on_disk"] == first["rows_encoded"] == 3
    with pytest.raises(ValueError, match="编码配置"):
        run_local_embed(
            stage1, emb, encoder=HashEncoder(), languages=["python"], show_progress=False
        )

    # 兼容之前冒烟已经写进盘里的 `["cpp", "javascript", "python"]`。
    manifest["config"]["languages"] = ["cpp", "javascript", "python"]
    (emb / EMBED_MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    resumed_legacy = run_local_embed(
        stage1, emb, encoder=HashEncoder(), show_progress=False
    )
    assert resumed_legacy["reused_existing"] is True


def test_stage3_combo_embed_score_apply_uses_per_language_roots(
    tmp_path: Path, monkeypatch
) -> None:
    """`--stage 3 --only embed,score,apply` 应按 `<l2>/<lang> → <emb>/<lang>` 联跑并拒混 `--stage1-dir`。"""
    import scripts.run_scale_stage as cli

    l2 = tmp_path / "l2"
    emb = tmp_path / "emb"
    scored = tmp_path / "scored"
    py = [
        _row(
            f"p_00001_{i:06d}",
            repo_name=f"owner/repo{i % 3}",
            ast_metrics_json=json.dumps({"n_functions": i % 4, "n_lines": 10 + i}),
        )
        for i in range(6)
    ]
    js = [
        _row(
            f"j_00001_{i:06d}",
            lang="javascript",
            repo_name=f"owner/js{i % 2}",
            ast_metrics_json=json.dumps({"n_functions": i % 3, "n_lines": 8 + i}),
        )
        for i in range(6)
    ]
    _write_nested(l2, {"python/part-00000": py, "javascript/part-00000": js}, per_shard=3)

    teacher_path = tmp_path / "teacher_scores.jsonl"
    teacher_rows = [
        {"id": row["doc_id"], "raw_output": json.dumps({"score": (idx % 4) + 2})}
        for idx, row in enumerate(py + js)
    ]
    teacher_path.write_text(
        "\n".join(json.dumps(item) for item in teacher_rows) + "\n", encoding="utf-8"
    )

    monkeypatch.setattr(cli, "SentenceTransformerEncoder", lambda *a, **kw: HashEncoder())
    q_scores = tmp_path / "quality_scores.json"
    q_oof = tmp_path / "quality_oof.json"

    with pytest.raises(SystemExit, match="不能同时用单目录的 --stage1-dir"):
        cli.main(
            [
                "--stage", "3", "--only", "embed,score",
                "--stage1-dir", str(l2 / "python"),
                "--l2-dir", str(l2),
                "--emb-dir", str(emb),
                "--teacher-scores", str(teacher_path),
            ]
        )

    exit_code = cli.main(
        [
            "--stage", "3", "--only", "embed,score,apply",
            "--l2-dir", str(l2),
            "--emb-dir", str(emb),
            "--scored-dir", str(scored),
            "--teacher-scores", str(teacher_path),
            "--quality-scores-out", str(q_scores),
            "--quality-oof-out", str(q_oof),
            "--langs", "python,javascript",
            "--quality-folds", "2",
            "--quality-floor", "0.0",
        ]
    )
    assert exit_code == 0
    assert (emb / "python" / "embed_manifest.json").is_file()
    assert (emb / "javascript" / "embed_manifest.json").is_file()
    assert q_scores.is_file() and q_oof.is_file()
    assert list((scored / "python").glob("shard_*.parquet"))
    assert list((scored / "javascript").glob("shard_*.parquet"))


def test_teacher_backend_uses_double_credentials_and_base_url(monkeypatch) -> None:
    from scripts.run_scale_stage import _teacher_backend

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    monkeypatch.setenv("DOUBLE_LLM_API_KEY", "qwen-key")
    monkeypatch.setenv("DOUBLE_LLM_API_BASE_URL", "https://dashscope.example/v1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_BASE_URL", raising=False)

    primary = _teacher_backend("deepseek-chat")
    assert primary._model == "deepseek-chat"
    assert primary._client.api_key == "ds-key"
    assert str(primary._client.base_url).startswith("https://api.deepseek.com")

    double = _teacher_backend("qwen-max", double=True)
    assert double._model == "qwen-max"
    assert double._client.api_key == "qwen-key"
    assert str(double._client.base_url).startswith("https://dashscope.example/v1")

    overridden = _teacher_backend(
        "qwen-max", double=True, base_url_override="https://override.example/v1"
    )
    assert str(overridden._client.base_url).startswith("https://override.example/v1")
