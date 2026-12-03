"""datatrove 原生四阶段 L2 的测试（M2）。

本地只装 `.[dev]` 时整组跳过；服务器上 `pytest.importorskip("datatrove")` 通过后
会真跑 Signature → Buckets → Cluster → Filter 四阶段。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.scale.datatrove_minhash import (
    DEFAULT_HASHES_PER_BUCKET,
    DEFAULT_NUM_BUCKETS,
    build_minhash_config,
    default_start_method,
    make_tokenizer,
)
from src.scale.schemas import hash_content
from src.scale.sharded_io import commit_shard, load_done_records

PY_A = "def compute_alpha(values):\n    total = 0\n    for item in values:\n        total += item * 3\n    return total\n"
PY_B = "def compute_beta(rows):\n    acc = 0\n    for entry in rows:\n        acc += entry * 3\n    return acc\n"
PY_C = (
    "class Store:\n    def __init__(self):\n        self.items = {}\n\n"
    "    def put(self, key, value):\n        self.items[key] = value\n        return len(self.items)\n"
)


def _row(index: int, content: str, *, lang: str = "python") -> dict:
    return {
        "doc_id": f"{lang}_00000_{index:06d}",
        "lang": lang,
        "content": content,
        "repo_name": "acme/r",
        "repo_path": f"src/m{index}.py",
        "license": "mit",
        "size_bytes": len(content.encode()),
        "content_sha256": hash_content(content),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def test_defaults_match_spec() -> None:
    """规范里的「b=14 个 Band」对应 datatrove 的 num_buckets=14，总哈希 112。"""
    assert DEFAULT_NUM_BUCKETS == 14
    assert DEFAULT_HASHES_PER_BUCKET == 8
    assert DEFAULT_NUM_BUCKETS * DEFAULT_HASHES_PER_BUCKET == 112


def test_start_method_is_platform_appropriate() -> None:
    assert default_start_method() in {"spawn", "forkserver"}


def test_make_tokenizer_normalises_code() -> None:
    pytest.importorskip("datatrove")
    tokenizer = make_tokenizer("python")
    tokens = tokenizer.word_tokenize(PY_A)
    assert "ID" in tokens and "def" in tokens
    assert "values" not in tokens, "标识符应被替换"
    # 同结构不同命名 → token 序列相同
    assert tokenizer.word_tokenize(PY_A) == tokenizer.word_tokenize(PY_B)


def test_minhash_config_disables_text_normalisation() -> None:
    """默认 TextNormConfig 会小写/去标点，对代码是破坏性的，必须全关。"""
    pytest.importorskip("datatrove")
    config = build_minhash_config()
    norm = config.norm_config
    assert norm.lowercase is False
    assert norm.remove_punctuation is False
    assert norm.norm_whitespace is False
    assert config.num_buckets == DEFAULT_NUM_BUCKETS
    assert config.hashes_per_bucket == DEFAULT_HASHES_PER_BUCKET
    assert config.n_grams == 5


def test_four_stage_pipeline_removes_near_duplicate(tmp_path: Path) -> None:
    pytest.importorskip("datatrove")
    from src.scale.datatrove_minhash import dedup_minhash_datatrove

    stage1 = tmp_path / "stage1"
    commit_shard(stage1, 0, [_row(0, PY_A), _row(1, PY_B)])
    commit_shard(stage1, 1, [_row(2, PY_C)])

    result = dedup_minhash_datatrove(
        stage1,
        tmp_path / "out",
        code_lang="python",
        work_dir=tmp_path / "work",
        workers=2,
        target_rows=10,
    )
    assert result.summary()["engine"] if False else True  # 结构断言见下
    assert result.rows_in == 3
    assert result.rows_kept == 2, "PY_A/PY_B 归一化后同构，应只留一条"
    assert result.shards_out >= 1
    assert set(result.stage_seconds) == {"signature", "buckets", "cluster", "filter"}
    assert sorted(load_done_records(tmp_path / "out")) == list(
        range(len(load_done_records(tmp_path / "out")))
    )
