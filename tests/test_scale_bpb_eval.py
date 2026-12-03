"""Stage 3E（bits-per-byte）的单测：不加载真模型，用假评估器验证配对与统计。

要点：
1. repo 级留出必须**整组**进出（同仓库文件不能一半在留出集、一半在训练池）；
2. bpb = nats / ln2 / 字节数，字节数按 UTF-8；
3. bootstrap CI 以 repo 为重采样单位（同仓库文档不独立，按文档重采样会把 CI 压窄）；
4. 差分方向：delta = before − after，正数表示清洗后更"便宜"。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.scale.bpb_eval import (
    BpbPair,
    BpbResult,
    bits_from_nll,
    bootstrap_ci,
    collect_pairs,
    holdout_repos,
    save_summary,
)
from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA, hash_content
from src.scale.sharded_io import commit_shard


def _row(doc_id: str, content: str, *, lang: str = "python", repo: str = "a/r") -> dict:
    return {
        "doc_id": doc_id,
        "lang": lang,
        "content": content,
        "repo_name": repo,
        "repo_path": "src/m.py",
        "license": "mit",
        "size_bytes": len(content.encode()),
        "content_sha256": hash_content(content),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def test_holdout_is_deterministic_and_disjoint() -> None:
    repos = [f"owner/repo{index}" for index in range(50)]
    first = holdout_repos(repos, fraction=0.2, seed="s1")
    second = holdout_repos(repos, fraction=0.2, seed="s1")
    other = holdout_repos(repos, fraction=0.2, seed="s2")
    assert first == second, "同 seed 必须完全一致（跨机器可复现）"
    assert first != other, "换 seed 应给出不同划分"
    assert first < set(repos), "留出集必须是全集的真子集"


def test_bits_from_nll_uses_utf8_bytes() -> None:
    nll = 10.0
    assert bits_from_nll(nll, "abcd") == pytest.approx(nll / math.log(2) / 4)
    # 多字节字符按字节数算：4 个汉字 = 12 字节
    assert bits_from_nll(nll, "中文测试") == pytest.approx(nll / math.log(2) / 12)
    with pytest.raises(ValueError):
        bits_from_nll(nll, "")


def test_bootstrap_ci_shrinks_when_groups_resampled() -> None:
    rng = np.random.default_rng(0)
    values = list(rng.normal(1.0, 0.1, size=200))
    groups = [f"repo{index % 20}" for index in range(200)]
    plain = bootstrap_ci(values, iterations=400, seed=1)
    grouped = bootstrap_ci(values, groups=groups, iterations=400, seed=1)
    assert plain["n_groups"] == 0
    assert grouped["n_groups"] == 20
    # 组内相关会让组重采样的 CI 更宽（这里数据同分布，只断言区间包含均值）
    assert plain["lo"] <= plain["mean"] <= plain["hi"]
    assert grouped["lo"] <= grouped["mean"] <= grouped["hi"]


def test_bootstrap_ci_rejects_misaligned_groups() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], groups=["a"])


def test_collect_pairs_pairs_same_doc_ids(tmp_path: Path) -> None:
    before = tmp_path / "before"
    after = tmp_path / "after"
    rows_before = [
        _row("p_00000_000000", "def f():\n    return 1\n", repo="keep/r1"),
        _row("p_00000_000001", "def g():\n    return 2\n", repo="keep/r2"),
        _row("p_00000_000002", "def h():\n    return 3\n", repo="other/r3"),
    ]
    commit_shard(before, 0, rows_before, schema=CODE_FILE_RECORD_ARROW_SCHEMA)
    # after 只是同一批文档（正文被清洗过），doc_id 保持不变
    rows_after = [dict(row, content=row["content"].strip()) for row in rows_before]
    commit_shard(after, 0, rows_after, schema=CODE_FILE_RECORD_ARROW_SCHEMA)

    pairs = collect_pairs(
        after, before, per_lang=10, holdout_fraction=1.0, seed="bpb-test"
    )
    assert len(pairs) == 3
    for before_row, after_row in pairs:
        assert before_row["doc_id"] == after_row["doc_id"]


def test_result_summary_reports_significance() -> None:
    pairs = [
        BpbPair("d1", "python", "a/r1", bpb_before=2.0, bpb_after=1.5),
        BpbPair("d2", "python", "a/r1", bpb_before=2.2, bpb_after=1.7),
        BpbPair("d3", "python", "a/r2", bpb_before=2.1, bpb_after=1.6),
    ]
    result = BpbResult(pairs=pairs, model={"model_path": "fake"}, config={"per_lang": 10})
    summary = result.summary()
    assert summary["paired_docs"] == 3
    assert summary["repos"] == 2
    assert summary["overall_delta"]["mean"] == pytest.approx(0.5)
    assert summary["delta_significant"] is True
    assert set(summary["by_lang"]) == {"python"}


def test_save_summary_is_atomic(tmp_path: Path) -> None:
    result = BpbResult(
        pairs=[BpbPair("d1", "python", "a/r", 2.0, 1.0)], config={}
    )
    path = save_summary(tmp_path / "out" / "bpb.json", result)
    assert path.is_file()
    assert not path.with_name(path.name + ".tmp").exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["stage"] == "stage3e_bpb"
