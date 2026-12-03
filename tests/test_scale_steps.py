"""DataTrove 适配层与 Stage 0/1 驱动的单测（M1 并行外壳）。

依赖 `[scale]` 里的 datatrove：CI 只装 `.[dev]`，整份模块用 ``pytest.importorskip``
跳过。注意 `src.scale.steps` 本身**可以**在无 datatrove 时 import（可选依赖降级），
只有真正跑 step 才需要它。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("datatrove")

from datatrove.executor import LocalPipelineExecutor

from src.scale.code_cleaner import CleanerConfig
from src.scale.schemas import hash_content
from src.scale.sharded_io import (
    commit_shard,
    load_done_records,
    read_shard_rows,
    shard_paths,
)
from src.scale.steps import (
    DATATROVE_AVAILABLE,
    CodeCleanerStep,
    ShardedParquetWriterStep,
    StageShardReader,
    count_output_rows,
    document_from_row,
    merge_rank_stats,
    part_dir_name,
    part_dirs,
    record_from_document,
    row_from_document,
    stage1_pipeline,
)

CLEAN_BODY = '"""Utilities for ledger maths."""\nimport os\n\n\ndef total(values):\n    """Sum values."""\n    running = 0\n    for value in values:\n        running += value\n    return running\n'
SECRET_BODY = 'OPERATOR = "j.rivera@acme-corp.io"\n\n\n' + CLEAN_BODY.split("\n\n\n", 1)[1]
GARBLED_BODY = (
    '"""Configuration defaults written before the disk filled up."""\n\n\n'
    "DEFAULTS = {\n"
    '    "shard_size": 50_000,\n'
    '    "compression": "zstd",\n'
)


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _row(index: int, *, lang: str = "python", body: str = CLEAN_BODY) -> dict[str, Any]:
    return {
        "doc_id": f"{lang}_00000_{index:06d}",
        "lang": lang,
        "content": body,
        "repo_name": "acme/demo",
        "repo_path": f"src/mod_{index}.{'py' if lang == 'python' else 'js'}",
        "license": "mit",
        "size_bytes": len(body.encode("utf-8")),
        "content_sha256": hash_content(body),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


def _make_stage0(directory: Path, shard_bodies: list[list[str]]) -> Path:
    """Write Stage 0 shards, one per entry in ``shard_bodies``."""
    directory.mkdir(parents=True, exist_ok=True)
    for index, bodies in enumerate(shard_bodies):
        rows = [_row(position, body=body) for position, body in enumerate(bodies)]
        commit_shard(directory, index, rows)
    return directory


# --------------------------------------------------------------------------- #
# 依赖降级
# --------------------------------------------------------------------------- #
def test_datatrove_is_available_here() -> None:
    assert DATATROVE_AVAILABLE is True


def test_module_imports_without_datatrove(monkeypatch: pytest.MonkeyPatch) -> None:
    """缺依赖时必须仍能 import（CI 场景），只是不能运行 step。"""
    import builtins

    from src.scale import steps

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("datatrove"):
            raise ImportError("simulated missing datatrove")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    import importlib

    reloaded = importlib.reload(steps)
    try:
        assert reloaded.DATATROVE_AVAILABLE is False
        with pytest.raises(RuntimeError, match="datatrove"):
            # run() 是生成器：必须消费到第一个元素才会执行函数体
            next(iter(reloaded.StageShardReader("nowhere").run(None, 0, 1)))
    finally:
        monkeypatch.undo()
        importlib.reload(steps)


# --------------------------------------------------------------------------- #
# Document ↔ 行 往返
# --------------------------------------------------------------------------- #
def test_row_document_round_trip_preserves_fields() -> None:
    row = _row(3)
    document = document_from_row(row)
    assert document.text == row["content"]
    assert document.id == row["doc_id"]
    assert document.metadata["lang"] == "python"
    back = row_from_document(document)
    assert back["doc_id"] == row["doc_id"]
    assert back["content"] == row["content"]
    assert back["content_sha256"] == row["content_sha256"]
    assert back["size_bytes"] == row["size_bytes"]
    assert math.isnan(back["quality_score"])


def test_quality_score_nan_becomes_none_in_metadata() -> None:
    """NaN 不是合法 JSON，metadata 里必须换成 None。"""
    document = document_from_row(_row(0))
    assert document.metadata["quality_score"] is None
    json.dumps(document.metadata)  # 不抛异常即说明没有 NaN


def test_scored_document_keeps_its_score() -> None:
    row = _row(0) | {"quality_score": 3.5}
    document = document_from_row(row)
    assert document.metadata["quality_score"] == 3.5
    assert row_from_document(document)["quality_score"] == 3.5


def test_record_from_document_rebuilds_a_record() -> None:
    document = document_from_row(_row(1))
    record = record_from_document(document)
    assert record.doc_id == "python_00000_000001"
    assert record.lang == "python"
    assert record.license == "mit"


def test_row_from_document_recomputes_hash_when_missing() -> None:
    """脱敏后的文本没有可信指纹，必须重算而不是沿用旧值。"""
    document = document_from_row(_row(0))
    document.metadata["content_sha256"] = ""
    row = row_from_document(document)
    assert row["content_sha256"] == hash_content(row["content"])


# --------------------------------------------------------------------------- #
# Reader：按 rank 均分
# --------------------------------------------------------------------------- #
def test_reader_partitions_shards_disjointly_and_completely(tmp_path: Path) -> None:
    stage0 = _make_stage0(tmp_path / "stage0", [[CLEAN_BODY]] * 5)
    reader = StageShardReader(stage0)

    per_rank = [reader.selected_indexes(rank, 2) for rank in range(2)]
    assert per_rank[0] == [0, 2, 4]
    assert per_rank[1] == [1, 3]
    flat = sorted(index for part in per_rank for index in part)
    assert flat == [0, 1, 2, 3, 4], "各 rank 的分片必须互不重叠且覆盖全部"


def test_reader_respects_world_size_one(tmp_path: Path) -> None:
    stage0 = _make_stage0(tmp_path / "stage0", [[CLEAN_BODY]] * 3)
    assert StageShardReader(stage0).selected_indexes(0, 1) == [0, 1, 2]


def test_reader_emits_documents_with_max_rows_cap(tmp_path: Path) -> None:
    stage0 = _make_stage0(tmp_path / "stage0", [[CLEAN_BODY] * 4])
    reader = StageShardReader(stage0, max_rows=2)
    docs = list(reader.run(None, 0, 1))
    assert len(docs) == 2


def test_reader_indexes_filter_is_honoured(tmp_path: Path) -> None:
    stage0 = _make_stage0(tmp_path / "stage0", [[CLEAN_BODY]] * 4)
    reader = StageShardReader(stage0, indexes=[3])
    assert reader.selected_indexes(0, 1) == [3]


# --------------------------------------------------------------------------- #
# Cleaner step
# --------------------------------------------------------------------------- #
def _docs(bodies: list[str]) -> list[Any]:
    return [document_from_row(_row(index, body=body)) for index, body in enumerate(bodies)]


def test_cleaner_step_drops_garbled_and_keeps_clean(tmp_path: Path) -> None:
    # 该用例验证"淘汰路径"，因此显式开启 syntax_reject：生产默认已改为只标记不淘汰。
    step = CodeCleanerStep(
        config=CleanerConfig(syntax_reject=True),
        stats_dir=tmp_path / "stats",
    )
    kept = list(step.run(iter(_docs([CLEAN_BODY, GARBLED_BODY, SECRET_BODY])), 0, 1))
    assert len(kept) == 2, "语法残缺的文档应被丢弃"
    assert step.counts["docs_in"] == 3
    assert step.counts["docs_kept"] == 2
    assert step.counts[f"drop:{'tree_sitter_error_ratio'}"] == 1
    assert step.counts["redacted"] == 1


def test_cleaner_step_writes_rank_stats(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    step = CodeCleanerStep(config=CleanerConfig(syntax_reject=True), stats_dir=stats_dir)
    list(step.run(iter(_docs([CLEAN_BODY, GARBLED_BODY])), 3, 4))
    path = stats_dir / "stats-00003.json"
    assert path.is_file()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["rank"] == 3
    assert payload["counts"]["docs_in"] == 2


def test_cleaner_step_survives_a_malformed_document(tmp_path: Path) -> None:
    """metadata 缺 lang 会让 pydantic 校验失败；必须计数跳过而不是炸掉整片。"""
    malformed = document_from_row(_row(0))
    malformed.metadata.pop("lang")
    step = CodeCleanerStep(config=CleanerConfig(syntax_reject=True), stats_dir=tmp_path / "s")
    kept = list(step.run(iter([malformed, *_docs([CLEAN_BODY])]), 0, 1))
    assert len(kept) == 1
    assert step.counts["drop:malformed"] == 1


def test_cleaner_step_writes_audit_samples(tmp_path: Path) -> None:
    sink_dir = tmp_path / "audit"
    step = CodeCleanerStep(
        config=CleanerConfig(syntax_reject=True), sink_dir=sink_dir, sink_per_rule=2
    )
    list(step.run(iter(_docs([GARBLED_BODY])), 0, 1))
    files = sorted(sink_dir.glob("exclusions-*.jsonl"))
    assert len(files) == 1
    assert files[0].read_text(encoding="utf-8").strip()


def test_cleaner_step_applies_redaction_to_output(tmp_path: Path) -> None:
    step = CodeCleanerStep(config=CleanerConfig(syntax_reject=True), stats_dir=tmp_path / "s")
    kept = list(step.run(iter(_docs([SECRET_BODY])), 0, 1))
    assert len(kept) == 1
    assert "j.rivera@acme-corp.io" not in kept[0].text
    assert "REDACTED" in kept[0].text


# --------------------------------------------------------------------------- #
# Writer step
# --------------------------------------------------------------------------- #
def test_writer_commits_atomic_shards(tmp_path: Path) -> None:
    out = tmp_path / "out"
    writer = ShardedParquetWriterStep(out, target_rows=2, target_bytes=None)
    consumed = list(writer.run(iter(_docs([CLEAN_BODY] * 5)), 0, 1))
    assert len(consumed) == 5, "writer 必须 pass-through，否则 executor 会丢掉下游"

    part = out / part_dir_name(0)
    records = load_done_records(part)
    assert sorted(records) == [0, 1, 2]
    assert [records[index].rows for index in sorted(records)] == [2, 2, 1]
    assert [path.name for path in part.glob("*.tmp")] == []


def test_writer_is_a_generator() -> None:
    """非生成器的 run() 会被 executor 静默跳过（模块文档第 3 条）。"""
    import inspect

    assert inspect.isgeneratorfunction(ShardedParquetWriterStep.run)


def test_writer_resume_skips_completed_shards(tmp_path: Path) -> None:
    out = tmp_path / "out"
    bodies = [CLEAN_BODY] * 5
    list(ShardedParquetWriterStep(out, target_rows=2, target_bytes=None).run(iter(_docs(bodies)), 0, 1))
    part = out / part_dir_name(0)
    baseline = {index: shard_paths(part, index)[0].read_bytes() for index in range(3)}

    writer = ShardedParquetWriterStep(out, target_rows=2, target_bytes=None, resume=True)
    list(writer.run(iter(_docs(bodies)), 0, 1))
    assert {index: shard_paths(part, index)[0].read_bytes() for index in range(3)} == baseline
    assert sorted(load_done_records(part)) == [0, 1, 2]


def test_writer_repairs_a_partial_shard(tmp_path: Path) -> None:
    out = tmp_path / "out"
    bodies = [CLEAN_BODY] * 4
    list(ShardedParquetWriterStep(out, target_rows=2, target_bytes=None).run(iter(_docs(bodies)), 0, 1))
    part = out / part_dir_name(0)
    baseline = {index: shard_paths(part, index)[0].read_bytes() for index in range(2)}

    # 模拟 kill -9：最后一片的 .done 没写出来
    shard_paths(part, 1)[2].unlink()
    list(ShardedParquetWriterStep(out, target_rows=2, target_bytes=None).run(iter(_docs(bodies)), 0, 1))
    assert {index: shard_paths(part, index)[0].read_bytes() for index in range(2)} == baseline


def test_writer_invalidates_part_dir_when_input_changes(tmp_path: Path) -> None:
    """输入指纹变了必须作废旧分片，而不是按索引跳过（会静默丢数据）。"""
    out = tmp_path / "out"
    first = [document_from_row(_row(index, body=CLEAN_BODY)) for index in range(3)]
    list(
        ShardedParquetWriterStep(
            out, target_rows=2, target_bytes=None, input_fingerprint="input-A"
        ).run(iter(first), 0, 1)
    )
    part = out / part_dir_name(0)
    assert sorted(load_done_records(part)) == [0, 1]
    stale_rows = count_output_rows(out)
    assert stale_rows == 3

    # 换成另一份输入（同样 3 条），指纹不同 -> 必须重写而不是沿用
    second = [document_from_row(_row(index, body=SECRET_BODY)) for index in range(4)]
    list(
        ShardedParquetWriterStep(
            out, target_rows=2, target_bytes=None, input_fingerprint="input-B"
        ).run(iter(second), 0, 1)
    )
    assert sorted(load_done_records(part)) == [0, 1]
    assert count_output_rows(out) == 4, "旧输入的分片必须被丢弃"


def test_writer_keeps_part_dir_when_input_fingerprint_matches(tmp_path: Path) -> None:
    out = tmp_path / "out"
    docs = [document_from_row(_row(index, body=CLEAN_BODY)) for index in range(3)]
    for _ in range(2):
        list(
            ShardedParquetWriterStep(
                out, target_rows=2, target_bytes=None, input_fingerprint="same"
            ).run(iter(docs), 0, 1)
        )
    part = out / part_dir_name(0)
    assert sorted(load_done_records(part)) == [0, 1]
    assert count_output_rows(out) == 3, "同输入不得重复写入"


def test_count_output_rows_ignores_orphan_parquet(tmp_path: Path) -> None:
    """没有 .done 的孤儿 parquet 不算输出（这是"输出行数 == 保留行数"校验的前提）。"""
    out = tmp_path / "out"
    list(
        ShardedParquetWriterStep(out, target_rows=2, target_bytes=None).run(
            iter([document_from_row(_row(index, body=CLEAN_BODY)) for index in range(2)]), 0, 1
        )
    )
    part = out / part_dir_name(0)
    assert count_output_rows(out) == 2

    orphan = shard_paths(part, 7)[0]
    orphan.write_bytes(shard_paths(part, 0)[0].read_bytes())
    assert count_output_rows(out) == 2, "孤儿分片不得计入"


def test_writer_separates_ranks_into_part_dirs(tmp_path: Path) -> None:
    out = tmp_path / "out"
    for rank in range(2):
        list(
            ShardedParquetWriterStep(out, target_rows=5, target_bytes=None).run(
                iter(_docs([CLEAN_BODY])), rank, 2
            )
        )
    assert [path.name for path in part_dirs(out)] == ["part-00000", "part-00001"]
    assert count_output_rows(out) == 2


# --------------------------------------------------------------------------- #
# 端到端：LocalPipelineExecutor
# --------------------------------------------------------------------------- #
def test_end_to_end_pipeline_writes_partitioned_output(tmp_path: Path) -> None:
    stage0 = _make_stage0(
        tmp_path / "stage0",
        [[CLEAN_BODY, CLEAN_BODY], [GARBLED_BODY, CLEAN_BODY], [SECRET_BODY, CLEAN_BODY]],
    )
    out = tmp_path / "stage1"
    stats = tmp_path / "stats"
    executor = LocalPipelineExecutor(
        pipeline=stage1_pipeline(
            stage0,
            out,
            config=CleanerConfig(syntax_reject=True),
            stats_dir=stats,
            target_rows=2,
        ),
        tasks=3,
        workers=1,
        logging_dir=str(tmp_path / "logs"),
        start_method="spawn" if __import__("sys").platform == "win32" else "forkserver",
    )
    executor.run()

    assert len(part_dirs(out)) == 3
    merged = merge_rank_stats(stats)
    assert merged["rows_in"] == 6
    assert merged["rows_kept"] == 5
    assert merged["rows_dropped"] == 1
    assert merged["conserved"] is True
    assert merged["per_rule"] == {"tree_sitter_error_ratio": 1}
    assert count_output_rows(out) == 5


def test_end_to_end_pipeline_is_resumable(tmp_path: Path) -> None:
    stage0 = _make_stage0(tmp_path / "stage0", [[CLEAN_BODY, CLEAN_BODY], [CLEAN_BODY]])
    out = tmp_path / "stage1"
    stats = tmp_path / "stats"

    def run_once() -> None:
        LocalPipelineExecutor(
            pipeline=stage1_pipeline(
            stage0,
            out,
            config=CleanerConfig(syntax_reject=True),
            stats_dir=stats,
            target_rows=2,
        ),
            tasks=2,
            workers=1,
            logging_dir=str(tmp_path / "logs"),
            skip_completed=False,
            start_method="spawn" if __import__("sys").platform == "win32" else "forkserver",
        ).run()

    run_once()
    baseline = {
        directory.name: {
            index: shard_paths(directory, index)[0].read_bytes()
            for index in sorted(load_done_records(directory))
        }
        for directory in part_dirs(out)
    }
    run_once()
    after = {
        directory.name: {
            index: shard_paths(directory, index)[0].read_bytes()
            for index in sorted(load_done_records(directory))
        }
        for directory in part_dirs(out)
    }
    assert after == baseline, "重跑必须逐字节一致"


# --------------------------------------------------------------------------- #
# 聚合
# --------------------------------------------------------------------------- #
def test_merge_rank_stats_merges_and_reports_conservation(tmp_path: Path) -> None:
    stats = tmp_path / "stats"
    stats.mkdir()
    (stats / "stats-00000.json").write_text(
        json.dumps({"rank": 0, "counts": {"docs_in": 10, "docs_kept": 7, "redacted": 1, "drop:alpha_frac": 3}}),
        encoding="utf-8",
    )
    (stats / "stats-00001.json").write_text(
        json.dumps({"rank": 1, "counts": {"docs_in": 5, "docs_kept": 4, "drop:size_too_small": 1}}),
        encoding="utf-8",
    )
    merged = merge_rank_stats(stats)
    assert merged["rows_in"] == 15
    assert merged["rows_kept"] == 11
    assert merged["rows_dropped"] == 4
    assert merged["conserved"] is True
    assert merged["per_rule"] == {"alpha_frac": 3, "size_too_small": 1}
    assert merged["per_level"] == {"R2": 3, "R3": 1}
    assert merged["ranks_seen"] == [0, 1]


def test_merge_rank_stats_detects_a_missing_rank(tmp_path: Path) -> None:
    stats = tmp_path / "stats"
    stats.mkdir()
    (stats / "stats-00000.json").write_text(
        json.dumps({"rank": 0, "counts": {"docs_in": 4, "docs_kept": 1, "drop:alpha_frac": 1}}),
        encoding="utf-8",
    )
    merged = merge_rank_stats(stats)
    assert merged["conserved"] is False, "4 != 1 + 1，必须报不守恒"


def test_merge_rank_stats_on_empty_dir(tmp_path: Path) -> None:
    merged = merge_rank_stats(tmp_path / "missing")
    assert merged["rows_in"] == 0
    assert merged["retention"] == 0.0
    assert merged["ranks_total"] == 0


def test_count_output_rows_reads_every_part(tmp_path: Path) -> None:
    out = tmp_path / "out"
    for rank in range(2):
        list(
            ShardedParquetWriterStep(out, target_rows=2, target_bytes=None).run(
                iter(_docs([CLEAN_BODY] * 3)), rank, 2
            )
        )
    assert count_output_rows(out) == 6
    assert read_shard_rows(shard_paths(out / "part-00000", 0)[0])


def test_stage2_cli_exposes_l2_engine_and_workers() -> None:
    """计划里的 `--l2-workers` / `--l2-engine` 必须真的存在，否则命令直接报错。"""
    from scripts.run_scale_stage import build_parser

    args = build_parser().parse_args(["--stage", "2", "--l2-workers", "8", "--l2-engine", "internal"])
    assert args.l2_workers == 8
    assert args.l2_engine == "internal"
    # 缺省值
    default = build_parser().parse_args(["--stage", "2"])
    assert default.l2_engine == "datatrove"
    assert default.minhash_num_buckets == 14
    assert default.minhash_hashes_per_bucket == 8
