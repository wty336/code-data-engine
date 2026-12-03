"""Stage 0/1 记录契约与分片 IO 的单测（M1）。

覆盖三件事：

1. **列契约**：`CodeFileRecord` 的 Parquet 布局必须与设计规范 §3.1 的 11 列逐列一致；
2. **原子写**：分片要么完整且带 `.done`，要么不存在，永不留下中间态；
3. **断点续跑**：模拟 `kill -9` 中断后重跑，必须跳过已完成分片且最终产物逐字节一致
   （规范 §1.2 验收项 2 的硬指标）。

全部测试使用临时目录，不触碰 `data/`，且只依赖 `pyarrow`（核心依赖），CI 可直接跑。
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow as pa
import pytest

from src.scale.schemas import (
    ALLOWED_LANGUAGES,
    CODE_FILE_RECORD_ARROW_SCHEMA,
    COLUMN_NAMES,
    SCHEMA_VERSION,
    CodeFileRecord,
    StageOutput,
    config_hash,
    hash_content,
    make_doc_id,
    normalise_content,
)
from src.scale.sharded_io import (
    ShardRecord,
    build_stage_manifest,
    clean_partial_shards,
    commit_shard,
    count_shard_rows,
    iter_parquet_batches,
    iter_shard_rows,
    load_done_records,
    peak_rss_mb,
    plan_shards,
    read_shard_rows,
    read_stage_manifest,
    shard_dir_inputs,
    shard_paths,
    shard_set_digest,
    write_shards,
    write_stage_manifest,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "scale_sample"


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _row(index: int, *, content: str | None = None, lang: str = "python") -> dict:
    """Build one valid ``CodeFileRecord``-shaped row."""
    text = content if content is not None else f"def f{index}():\n    return {index}\n"
    return {
        "doc_id": make_doc_id(lang, 0, index),
        "lang": lang,
        "content": text,
        "repo_name": "acme/demo",
        "repo_path": f"src/mod_{index}.py",
        "license": "mit",
        "size_bytes": len(text.encode("utf-8")),
        "content_sha256": hash_content(text),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def _rows(count: int) -> list[dict]:
    return [_row(index) for index in range(count)]


def _shard_hashes(shard_dir: Path, indexes: range) -> dict[int, str]:
    return {index: shard_paths(shard_dir, index)[0].read_bytes() for index in indexes}


def _done_texts(shard_dir: Path, indexes: range) -> dict[int, str]:
    return {index: shard_paths(shard_dir, index)[2].read_text() for index in indexes}


# --------------------------------------------------------------------------- #
# 1. 列契约
# --------------------------------------------------------------------------- #
def test_arrow_schema_matches_the_spec_columns() -> None:
    """规范 §3.1 的 11 列，顺序、类型、可空性都必须逐项吻合。"""
    expected = [
        ("doc_id", pa.string(), False),
        ("lang", pa.string(), False),
        ("content", pa.string(), False),
        ("repo_name", pa.string(), False),
        ("repo_path", pa.string(), False),
        ("license", pa.string(), False),
        ("size_bytes", pa.int32(), False),
        ("content_sha256", pa.string(), False),
        ("ast_metrics_json", pa.string(), False),
        ("quality_score", pa.float32(), False),
        ("cluster_id", pa.int32(), True),
    ]
    actual = [
        (field.name, field.type, field.nullable)
        for field in CODE_FILE_RECORD_ARROW_SCHEMA
    ]
    assert actual == expected
    assert COLUMN_NAMES == tuple(name for name, _, _ in expected)


def test_allowed_languages_match_the_three_language_subset() -> None:
    assert ALLOWED_LANGUAGES == ("python", "javascript", "cpp")


def test_make_doc_id_pads_and_validates() -> None:
    assert make_doc_id("python", 0, 0) == "python_00000_000000"
    assert make_doc_id("cpp", 23, 49999) == "cpp_00023_049999"
    with pytest.raises(ValueError):
        make_doc_id("python", -1, 0)
    with pytest.raises(ValueError):
        make_doc_id("python", 0, -1)


# --------------------------------------------------------------------------- #
# 2. 归一化与内容指纹
# --------------------------------------------------------------------------- #
def test_normalisation_ignores_trailing_space_and_line_endings() -> None:
    base = "def f():\n    return 1\n"
    assert normalise_content(base) == normalise_content(base.replace("\n", "\r\n"))
    assert normalise_content(base) == normalise_content(
        "def f():   \n    return 1   \n\n\n"
    )
    assert hash_content(base) == hash_content(base.replace("\n", "\r\n"))
    assert hash_content(base) == hash_content("def f():   \n    return 1   \n")


def test_normalisation_preserves_inline_spacing() -> None:
    """行内空格可能有语义（对齐的字符串字面量），不能被折叠。"""
    assert hash_content("x = 'a  b'\n") != hash_content("x = 'a b'\n")


def test_m0_fixture_duplicate_pairs_share_a_content_hash() -> None:
    """M0 fixture 的重复对只差行尾空白，必须被归一化抹平 —— 这是 L1 去重的前提。"""
    manifest = [
        json.loads(line)
        for line in (FIXTURE_ROOT / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    groups: dict[str, list[dict]] = {}
    for row in manifest:
        if row["duplicate_group"]:
            groups.setdefault(row["duplicate_group"], []).append(row)
    assert len(groups) == 3, "每语言一组重复对"
    for name, members in groups.items():
        hashes = {
            hash_content((FIXTURE_ROOT / member["path"]).read_text(encoding="utf-8"))
            for member in members
        }
        assert len(hashes) == 1, f"{name}: 重复对归一化后哈希不一致"


# --------------------------------------------------------------------------- #
# 3. 记录模型
# --------------------------------------------------------------------------- #
def test_from_content_derives_size_and_hash() -> None:
    record = CodeFileRecord.from_content(
        doc_id="python_00000_000001",
        lang="python",
        content="def add(a, b):\n    return a + b\n",
        repo_name="acme/demo",
        repo_path="src/math.py",
        license="mit",
    )
    assert record.size_bytes == len(record.content.encode("utf-8"))
    assert record.content_sha256 == hash_content(record.content)
    assert record.quality_score is None
    assert record.ast_metrics_json == "{}"
    record.verify_consistency()


def test_with_content_recomputes_size_and_hash() -> None:
    record = CodeFileRecord.from_content(
        doc_id="python_00000_000000",
        lang="python",
        content="EMAIL = 'alice@example.org'\n",
    )
    redacted = record.with_content("EMAIL = '[REDACTED]'\n")
    assert redacted.content != record.content
    assert redacted.size_bytes == len(redacted.content.encode("utf-8"))
    assert redacted.content_sha256 != record.content_sha256
    redacted.verify_consistency()
    # 原记录不被就地修改（pydantic 模型返回新实例）
    record.verify_consistency()


def test_verify_consistency_catches_tampering() -> None:
    record = CodeFileRecord.from_content(
        doc_id="python_00000_000000", lang="python", content="x = 1\n"
    )
    tampered = record.model_copy(update={"size_bytes": 999})
    with pytest.raises(ValueError, match="size_bytes"):
        tampered.verify_consistency()
    bad_hash = record.model_copy(update={"content_sha256": "0" * 64})
    with pytest.raises(ValueError, match="content_sha256"):
        bad_hash.verify_consistency()


def test_unknown_language_is_rejected() -> None:
    with pytest.raises(ValueError):
        CodeFileRecord.from_content(doc_id="x_00000_000000", lang="rust", content="")


def test_to_arrow_row_materialises_nan_for_unscored() -> None:
    record = CodeFileRecord.from_content(
        doc_id="python_00000_000000", lang="python", content="x = 1\n"
    )
    row = record.to_arrow_row()
    assert math.isnan(row["quality_score"])
    assert row["cluster_id"] is None
    table = pa.Table.from_pylist([row], schema=CODE_FILE_RECORD_ARROW_SCHEMA)
    assert table.num_rows == 1
    assert math.isnan(table.to_pylist()[0]["quality_score"])


# --------------------------------------------------------------------------- #
# 4. 分片写入与读回
# --------------------------------------------------------------------------- #
def test_commit_shard_round_trips(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    rows = _rows(5)
    record = commit_shard(shard_dir, 0, rows)

    assert isinstance(record, ShardRecord)
    assert record.index == 0
    assert record.rows == 5
    assert record.schema_version == SCHEMA_VERSION

    parquet_path, tmp_path_, done_path = shard_paths(shard_dir, 0)
    assert parquet_path.is_file()
    assert done_path.is_file()
    assert not tmp_path_.exists(), "成功提交后不得残留 .tmp"

    read_back = read_shard_rows(parquet_path)
    assert len(read_back) == 5
    assert [row["doc_id"] for row in read_back] == [row["doc_id"] for row in rows]
    assert [row["content"] for row in read_back] == [row["content"] for row in rows]


def test_done_file_records_content_facts_without_a_timestamp(tmp_path: Path) -> None:
    """`.done` 必须是纯内容事实，带时间戳就无法断言「重跑逐字节一致」。"""
    shard_dir = tmp_path / "shards"
    commit_shard(shard_dir, 0, _rows(2))
    payload = json.loads(shard_paths(shard_dir, 0)[2].read_text())
    assert set(payload) == {
        "shard_index",
        "rows",
        "size_bytes",
        "sha256",
        "schema_version",
        "writer",
    }
    assert payload["rows"] == 2
    assert payload["sha256"] == load_done_records(shard_dir)[0].sha256


def test_empty_shard_is_valid(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    record = commit_shard(shard_dir, 0, [])
    assert record.rows == 0
    assert read_shard_rows(shard_paths(shard_dir, 0)[0]) == []
    assert load_done_records(shard_dir)[0].rows == 0


def test_write_shards_rolls_at_target_rows(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    result = write_shards(_rows(10), shard_dir, target_rows=3, target_bytes=None)
    assert [record.rows for record in result.committed] == [3, 3, 3, 1]
    assert result.rows_written == 10
    assert result.shards_written == 4
    assert count_shard_rows(shard_dir) == 10
    assert [path.name for path in shard_dir.glob("*.tmp")] == []


def test_write_shards_empty_input_writes_nothing(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    result = write_shards([], shard_dir, target_rows=3)
    assert result.committed == []
    assert result.rows_written == 0
    assert list(shard_dir.glob("*.parquet")) == []


def test_plan_shards_closes_early_on_payload_bytes() -> None:
    rows = [_row(index, content="x" * 100) for index in range(6)]
    batches = list(plan_shards(rows, target_rows=1000, target_bytes=250))
    assert [len(batch) for batch in batches] == [3, 3]


def test_plan_shards_rejects_bad_targets() -> None:
    with pytest.raises(ValueError):
        list(plan_shards(_rows(1), target_rows=0))
    with pytest.raises(ValueError):
        list(plan_shards(_rows(1), target_bytes=0))


def test_iter_parquet_batches_respects_batch_size(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    write_shards(_rows(10), shard_dir, target_rows=10, target_bytes=None)
    parquet_path = shard_paths(shard_dir, 0)[0]
    sizes = [len(batch) for batch in iter_parquet_batches(parquet_path, batch_size=4)]
    assert sizes == [4, 4, 2]
    assert sum(sizes) == 10


def test_iter_shard_rows_streams_only_committed_shards(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    write_shards(_rows(6), shard_dir, target_rows=3, target_bytes=None)
    assert count_shard_rows(shard_dir) == 6
    docs = [row["doc_id"] for row in iter_shard_rows(shard_dir)]
    assert len(docs) == 6
    assert docs == sorted(docs)


# --------------------------------------------------------------------------- #
# 5. 完整性与部分写入的清理
# --------------------------------------------------------------------------- #
def test_done_verification_detects_a_corrupted_parquet(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    write_shards(_rows(6), shard_dir, target_rows=3, target_bytes=None)
    assert set(load_done_records(shard_dir)) == {0, 1}

    parquet_path, _, _ = shard_paths(shard_dir, 1)
    parquet_path.write_bytes(parquet_path.read_bytes()[:64])  # 模拟落盘损坏

    assert set(load_done_records(shard_dir)) == {0}, "损坏分片必须被判定为未完成"
    assert set(load_done_records(shard_dir, verify=False)) == {0, 1}, "关掉校验则只看 .done"


def test_clean_partial_shards_removes_tmp_and_orphans(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    write_shards(_rows(6), shard_dir, target_rows=3, target_bytes=None)

    # 模拟两种中间态：写到一半的 .tmp，以及原子替换后没来得及写 .done 的孤儿
    shard_paths(shard_dir, 5)[1].write_text("garbage")
    orphan = shard_paths(shard_dir, 1)[0]
    shard_paths(shard_dir, 1)[2].unlink()
    assert orphan.is_file()

    removed = clean_partial_shards(shard_dir)
    assert removed == [1]
    assert not orphan.exists()
    assert [path.name for path in shard_dir.glob("*.tmp")] == []
    assert set(load_done_records(shard_dir)) == {0}


# --------------------------------------------------------------------------- #
# 6. 断点续跑：kill -9 后重跑必须收敛到逐字节一致
# --------------------------------------------------------------------------- #
def test_resume_skips_completed_shards_and_rewrites_the_rest(
    tmp_path: Path,
) -> None:
    shard_dir = tmp_path / "shards"
    rows = _rows(10)
    first = write_shards(rows, shard_dir, target_rows=3, target_bytes=None)
    assert [record.rows for record in first.committed] == [3, 3, 3, 1]
    baseline_bytes = _shard_hashes(shard_dir, range(4))
    baseline_done = _done_texts(shard_dir, range(4))

    # 模拟 kill -9：分片 2 的 .done 没写出来且字节被截断；分片 3 留下半个 .tmp
    broken_path, _, broken_done = shard_paths(shard_dir, 2)
    broken_done.unlink()
    broken_path.write_bytes(broken_path.read_bytes()[:128])
    shard_paths(shard_dir, 3)[1].write_text("half written")

    assert clean_partial_shards(shard_dir) == [2]

    second = write_shards(rows, shard_dir, target_rows=3, target_bytes=None, resume=True)
    assert second.skipped == [0, 1, 3], "已完成分片必须跳过"
    assert [record.index for record in second.committed] == [2]
    assert second.rows_written == 3, "只重写被中断的那一片（shard 2 含 3 行）"

    assert _shard_hashes(shard_dir, range(4)) == baseline_bytes, "分片必须逐字节一致"
    assert _done_texts(shard_dir, range(4)) == baseline_done, ".done 也必须一致"


def test_resume_repairs_a_shard_whose_bytes_went_bad(tmp_path: Path) -> None:
    """`.done` 还在但内容已损坏时，resume 必须重写而不是沿用。"""
    shard_dir = tmp_path / "shards"
    rows = _rows(6)
    write_shards(rows, shard_dir, target_rows=3, target_bytes=None)
    baseline = _shard_hashes(shard_dir, range(2))

    damaged, _, _ = shard_paths(shard_dir, 0)
    damaged.write_bytes(damaged.read_bytes()[:64])
    assert clean_partial_shards(shard_dir) == [], "有 .done 的孤儿不算孤儿"

    result = write_shards(rows, shard_dir, target_rows=3, target_bytes=None, resume=True)
    assert result.skipped == [1]
    assert [record.index for record in result.committed] == [0]
    assert _shard_hashes(shard_dir, range(2)) == baseline


def test_two_fresh_runs_produce_identical_bytes(tmp_path: Path) -> None:
    """确定性基线：同样的输入、两条独立路径，输出必须完全一致。"""
    rows = _rows(7)
    first_dir = tmp_path / "run_a"
    second_dir = tmp_path / "run_b"
    write_shards(rows, first_dir, target_rows=3, target_bytes=None)
    write_shards(rows, second_dir, target_rows=3, target_bytes=None)

    assert _shard_hashes(first_dir, range(3)) == _shard_hashes(second_dir, range(3))
    assert _done_texts(first_dir, range(3)) == _done_texts(second_dir, range(3))


# --------------------------------------------------------------------------- #
# 7. 阶段清单
# --------------------------------------------------------------------------- #
def test_config_hash_is_order_and_whitespace_insensitive() -> None:
    left = {"a": 1, "b": {"c": 2, "d": [3, 4]}}
    right = {"b": {"d": [3, 4], "c": 2}, "a": 1}
    assert config_hash(left) == config_hash(right)
    assert config_hash(left) != config_hash({"a": 2, "b": {"c": 2, "d": [3, 4]}})


def test_stage_manifest_round_trips(tmp_path: Path) -> None:
    shard_dir = tmp_path / "out"
    write_shards(_rows(5), shard_dir, target_rows=5, target_bytes=None)
    outputs = [
        StageOutput(
            name="out/0",
            path=str(shard_paths(shard_dir, 0)[0]),
            sha256=load_done_records(shard_dir)[0].sha256,
            rows=5,
        )
    ]
    manifest = build_stage_manifest(
        "stage0_ingest",
        config={"langs": list(ALLOWED_LANGUAGES)},
        elapsed_sec=2.0,
        inputs=[shard_dir_inputs(tmp_path / "in", name="raw")],
        outputs=outputs,
    )
    path = write_stage_manifest(tmp_path, manifest)
    assert path.name == "stage_manifest.json"

    loaded = read_stage_manifest(path)
    assert loaded.stage == "stage0_ingest"
    assert loaded.metrics.elapsed_sec == 2.0
    assert loaded.metrics.docs_per_sec == 2.5, "rows_out / elapsed_sec"
    assert loaded.metrics.rows_out == 5
    assert loaded.schema_version == SCHEMA_VERSION


def test_content_address_ignores_time_and_tracks_content() -> None:
    base = build_stage_manifest("s", config={"k": 1}, elapsed_sec=1.0)
    same_content = build_stage_manifest("s", config={"k": 1}, elapsed_sec=99.0)
    different_config = build_stage_manifest("s", config={"k": 2}, elapsed_sec=1.0)
    assert base.content_address() == same_content.content_address()
    assert base.content_address() != different_config.content_address()


def test_shard_set_digest_is_order_insensitive() -> None:
    alpha = ShardRecord(index=0, rows=1, size_bytes=1, sha256="a" * 64)
    beta = ShardRecord(index=1, rows=2, size_bytes=2, sha256="b" * 64)
    assert shard_set_digest({0: alpha, 1: beta}) == shard_set_digest({1: beta, 0: alpha})
    assert shard_set_digest({0: alpha}) != shard_set_digest({0: alpha, 1: beta})


def test_peak_rss_is_available_or_explicitly_unknown() -> None:
    value = peak_rss_mb()
    assert value is None or value > 0.0
