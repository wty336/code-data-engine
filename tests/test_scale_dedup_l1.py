"""L1 Spark 去重与压测工具的单测（M2）。

`spark_dedup` 里除了 `dedup_shards` 之外的部件都不需要真 Spark：EventLog 解析、
Spark 输出收养、输入文件列举、配置序列化都可以纯本地验证 —— 这几块恰恰是最容易
写错的部分（EventLog 的字段名、`.done` 的写入顺序）。真正的去重端到端测试用
`pytest.importorskip("pyspark")` 保护，CI 不装该依赖时跳过。
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.scale.benchmark_v1_vs_v2 import (
    _synthetic_code_docs,
    compare_kept,
    make_clustered_vectors,
    run_timed,
)
from src.scale.sharded_io import load_done_records, shard_paths
from src.scale.spark_dedup import (
    DedupResult,
    SparkDedupConfig,
    SpillMetrics,
    adopt_spark_output,
    list_input_parquet,
    parse_eventlog,
)


# --------------------------------------------------------------------------- #
# EventLog 解析
# --------------------------------------------------------------------------- #
def _task_end(
    *,
    remote: int = 0,
    local: int = 0,
    written: int = 0,
    mem_spill: int = 0,
    disk_spill: int = 0,
    records_read: int = 0,
    records_written: int = 0,
) -> str:
    payload = {
        "Event": "SparkListenerTaskEnd",
        "Task Metrics": {
            "Shuffle Read Metrics": {
                "Remote Bytes Read": remote,
                "Local Bytes Read": local,
                "Total Records Read": records_read,
            },
            "Shuffle Write Metrics": {
                "Shuffle Bytes Written": written,
                "Shuffle Records Written": records_written,
            },
            "Memory Bytes Spilled": mem_spill,
            "Disk Bytes Spilled": disk_spill,
            "Input Metrics": {"Bytes Read": 100},
            "Output Metrics": {"Bytes Written": 200},
        },
    }
    return json.dumps(payload)


def test_parse_eventlog_sums_task_metrics(tmp_path: Path) -> None:
    log = tmp_path / "app-1"
    log.write_text(
        "\n".join(
            [
                _task_end(remote=10, local=5, written=20, mem_spill=7, disk_spill=3, records_read=4, records_written=6),
                _task_end(remote=1, local=2, written=4, mem_spill=1, disk_spill=1),
                json.dumps({"Event": "SparkListenerJobStart"}),  # 无关事件
            ]
        ),
        encoding="utf-8",
    )
    metrics = parse_eventlog(tmp_path)
    assert metrics.task_count == 2
    assert metrics.shuffle_read_bytes == 18
    assert metrics.shuffle_write_bytes == 24
    assert metrics.memory_bytes_spilled == 8
    assert metrics.disk_bytes_spilled == 4
    assert metrics.shuffle_records_read == 4
    assert metrics.shuffle_records_written == 6
    assert metrics.input_bytes == 200
    assert metrics.output_bytes == 400
    assert metrics.spilled is True


def test_parse_eventlog_skips_truncated_lines(tmp_path: Path) -> None:
    """被 kill 掉的作业会留下半行 JSON，不能因此丢掉已采到的指标。"""
    log = tmp_path / "app-2"
    log.write_text(
        _task_end(remote=5) + "\n" + '{"Event": "SparkListenerTaskEnd", "Task Metri',
        encoding="utf-8",
    )
    metrics = parse_eventlog(tmp_path)
    assert metrics.task_count == 1
    assert metrics.shuffle_read_bytes == 5


def test_parse_eventlog_on_missing_dir_returns_zero(tmp_path: Path) -> None:
    metrics = parse_eventlog(tmp_path / "nope")
    assert metrics.task_count == 0
    assert metrics.spilled is False


def test_spill_metrics_as_dict_has_human_readable_fields() -> None:
    payload = SpillMetrics(shuffle_read_bytes=2 * 1024**2, disk_bytes_spilled=1024**2).as_dict()
    assert payload["shuffle_read_mb"] == 2.0
    assert payload["disk_spilled_mb"] == 1.0
    assert payload["shuffle_read_bytes"] == 2 * 1024**2


# --------------------------------------------------------------------------- #
# 输入列举与输出收养
# --------------------------------------------------------------------------- #
def _write_part(directory: Path, name: str, rows: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    table = pa.table({"doc_id": [f"d{index}" for index in range(rows)]})
    path = directory / name
    pq.write_table(table, path)
    return path


def test_list_input_parquet_ignores_done_and_manifest(tmp_path: Path) -> None:
    _write_part(tmp_path, "shard_00000.parquet", 2)
    (tmp_path / "shard_00000.done").write_text("{}", encoding="utf-8")
    (tmp_path / "stage_manifest.json").write_text("{}", encoding="utf-8")
    files = list_input_parquet(tmp_path)
    assert len(files) == 1
    assert files[0].endswith("shard_00000.parquet")


def test_list_input_parquet_on_empty_dir(tmp_path: Path) -> None:
    assert list_input_parquet(tmp_path) == []


def test_adopt_spark_output_builds_shards_and_done(tmp_path: Path) -> None:
    spark_out = tmp_path / "spark"
    _write_part(spark_out, "part-00000-abc.parquet", 3)
    _write_part(spark_out, "part-00001-def.parquet", 5)
    # Spark 还会留这些，必须忽略
    (spark_out / "_SUCCESS").write_text("", encoding="utf-8")
    (spark_out / "_temporary").mkdir()

    out = tmp_path / "out"
    records = adopt_spark_output(spark_out, out)

    assert [record.index for record in records] == [0, 1]
    assert [record.rows for record in records] == [3, 5]
    assert [record.sha256 for record in records] == [
        records[0].sha256,
        records[1].sha256,
    ]
    assert sorted(load_done_records(out)) == [0, 1]
    for index in (0, 1):
        parquet_path, tmp_path_, done_path = shard_paths(out, index)
        assert parquet_path.is_file()
        assert done_path.is_file()
        assert not tmp_path_.exists()
    assert not any(spark_out.glob("part-*.parquet"))


def test_adopt_spark_output_is_idempotent_in_layout(tmp_path: Path) -> None:
    spark_out = tmp_path / "spark"
    _write_part(spark_out, "part-00000.parquet", 1)
    out = tmp_path / "out"
    adopt_spark_output(spark_out, out)
    # 再收养一次（第二份数据）会覆盖同名分片而非追加
    _write_part(spark_out, "part-00000.parquet", 4)
    records = adopt_spark_output(spark_out, out)
    assert records[0].rows == 4
    assert load_done_records(out)[0].rows == 4


def test_spark_config_serialises() -> None:
    payload = SparkDedupConfig(repo_max_files=100).as_dict()
    assert payload["repo_max_files"] == 100
    assert payload["shuffle_partitions"] == 200
    assert payload["driver_memory"] == "6g"


def test_dedup_result_summary_arithmetic() -> None:
    result = DedupResult(
        rows_in=1000,
        rows_after_dedup=900,
        rows_after_truncation=800,
        rows_out=800,
        elapsed_sec=2.0,
    )
    summary = result.summary()
    assert summary["duplicates_removed"] == 100
    assert summary["truncated_by_repo_cap"] == 100
    assert summary["dedup_removal_rate"] == 0.1
    assert summary["documents_per_sec"] == 400.0


def test_dedup_shards_requires_input(tmp_path: Path) -> None:
    from src.scale.spark_dedup import dedup_shards

    with pytest.raises(ValueError):
        dedup_shards(tmp_path / "empty", tmp_path / "out")


# --------------------------------------------------------------------------- #
# Spark 端到端（缺 pyspark 时跳过）
# --------------------------------------------------------------------------- #
def test_dedup_shards_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("pyspark")
    from src.scale.schemas import hash_content
    from src.scale.sharded_io import commit_shard
    from src.scale.spark_dedup import dedup_shards

    def row(index: int, *, content: str, repo: str = "acme/r") -> dict:
        return {
            "doc_id": f"python_00000_{index:06d}",
            "lang": "python",
            "content": content,
            "repo_name": repo,
            "repo_path": f"src/m{index}.py",
            "license": "mit",
            "size_bytes": len(content.encode()),
            "content_sha256": hash_content(content),
            "ast_metrics_json": "{}",
            "quality_score": float("nan"),
            "cluster_id": None,
        }

    body = "def f():\n    return 1\n"
    rows = [
        row(0, content=body),
        row(1, content=body),  # 精确重复
        row(2, content="def g():\n    return 2\n", repo="acme/huge"),
        row(3, content="def h():\n    return 3\n", repo="acme/huge"),
    ]
    commit_shard(tmp_path / "in", 0, rows)

    config = SparkDedupConfig(
        repo_max_files=1, shuffle_partitions=2, output_partitions=1
    )
    result = dedup_shards(tmp_path / "in", tmp_path / "out", config=config)

    assert result.rows_in == 4
    assert result.duplicates_removed == 1, "精确重复必须去掉"
    assert result.rows_after_truncation == 2, "每个仓库只留 1 个文件"
    assert result.rows_out == 2
    assert len(load_done_records(tmp_path / "out")) >= 1


# --------------------------------------------------------------------------- #
# 压测工具
# --------------------------------------------------------------------------- #
def test_run_timed_captures_result_and_error() -> None:
    ok = run_timed("ok", lambda: 42)
    assert ok["result"] == 42
    assert "error" not in ok

    def boom() -> None:
        raise ValueError("nope")

    bad = run_timed("bad", boom)
    assert "ValueError" in bad["error"]
    assert "result" not in bad


def test_run_timed_captures_memory_error() -> None:
    def explode() -> None:
        raise MemoryError

    payload = run_timed("oom", explode)
    assert payload["error"] == "MemoryError"


def test_synthetic_docs_are_deterministic_and_duplicate_rich() -> None:
    first = _synthetic_code_docs(50, seed=7)
    second = _synthetic_code_docs(50, seed=7)
    assert first == second
    assert len(set(first)) < len(first), "模板池小，应当有大量近似重复"


def test_make_clustered_vectors_shape_and_norm() -> None:
    vectors = make_clustered_vectors(200, dim=16, clusters=4)
    assert vectors.shape == (200, 16)
    norms = (vectors**2).sum(axis=1)
    assert (norms > 0).all()


def test_compare_kept_reports_overlap() -> None:
    payload = compare_kept(["a", "b", "c"], ["b", "c", "d"])
    assert payload["v1_kept"] == 3
    assert payload["v2_kept"] == 3
    assert payload["intersection"] == 2
    assert payload["only_v1"] == 1
    assert payload["only_v2"] == 1
    assert payload["jaccard"] == pytest.approx(2 / 4)


def test_compare_kept_handles_empty() -> None:
    payload = compare_kept([], [])
    assert payload["jaccard"] == 1.0


def test_list_input_parquet_finds_part_dir_shards(tmp_path: Path) -> None:
    """Stage 1 的产出是 part-*/shard_*.parquet，只扫顶层会报"没有 parquet 分片"。"""
    from src.scale.spark_dedup import list_input_parquet

    _write_part(tmp_path / "part-00000", "shard_00000.parquet", 2)
    (tmp_path / "part-00000" / "shard_00000.done").write_text("{}", encoding="utf-8")
    _write_part(tmp_path / "part-00001", "shard_00000.parquet", 3)
    _write_part(tmp_path, "shard_00009.parquet", 1)          # 顶层也要支持
    (tmp_path / "stage_manifest.json").write_text("{}", encoding="utf-8")

    files = list_input_parquet(tmp_path)
    assert len(files) == 3, f"应找到 2 个 part 分片 + 1 个顶层分片，实际 {files}"
    assert all(name.endswith(".parquet") for name in files)


def test_build_encoder_hash_is_deterministic() -> None:
    from src.scale.benchmark_v1_vs_v2 import build_encoder

    first = build_encoder("hash").encode(["abc"])[0]
    second = build_encoder("hash").encode(["abc"])[0]
    assert (first == second).all()
    assert first.shape == (384,)


def test_build_encoder_rejects_unknown_kind() -> None:
    import pytest as _pytest

    from src.scale.benchmark_v1_vs_v2 import build_encoder

    with _pytest.raises(ValueError):
        build_encoder("nope")


def test_resolve_threshold_aligns_with_v1_for_regression() -> None:
    """同源回归必须用 V1 的 0.90；纯算法对比用 V2 的 0.92。"""
    from src.scale.benchmark_v1_vs_v2 import (
        V1_SEMANTIC_THRESHOLD,
        V2_SEMANTIC_THRESHOLD,
        resolve_threshold,
    )

    assert V1_SEMANTIC_THRESHOLD == 0.90
    assert V2_SEMANTIC_THRESHOLD == 0.92
    assert resolve_threshold("v1v2", None) == (0.90, "v1-aligned")
    assert resolve_threshold("faiss", None) == (0.92, "v2-default")
    assert resolve_threshold("v1v2", 0.95) == (0.95, "cli")


def test_v1v2_scope_is_recorded_to_prevent_mixed_tables() -> None:
    """V1 是 L1+L2+L3 串联、V2 只有 L3，报告必须能看出范围不同。"""
    from src.scale.benchmark_v1_vs_v2 import benchmark_v1_vs_v2

    samples = []
    from src.common.schemas import CodeSample

    # 造 6 条极小的 V1 CodeSample，跑一半流程验证 scope 字段存在
    for index in range(6):
        samples.append(
            CodeSample(
                id=f"s{index}",
                source="test",
                instruction="write a sum function",
                response="def f(x):\n    return sum(x)\n",
                extracted_code="def f(x):\n    return sum(x)\n",
            )
        )
    try:
        result = benchmark_v1_vs_v2(samples, clusters=4)
    except (RuntimeError, ImportError, ValueError) as exc:  # V1 依赖缺失时跳过而不是判失败
        import pytest as _pytest

        _pytest.skip(f"V1 pipeline unavailable: {type(exc).__name__}: {exc}")
    assert "scope" in result
    assert "L3 only" in result["scope"]["v2_pipeline"]
    assert "L2" in result["scope"]["v1_pipeline"]


def test_parse_eventlog_reads_zstd_compressed_logs(tmp_path: Path) -> None:
    """Spark 4.x 把事件日志写成 zstd 二进制流，按文本读会一条 TaskEnd 都拿不到。"""
    zstd = pytest.importorskip("zstandard")
    lines = [
        _task_end(remote=100, local=50, written=200, mem_spill=10, disk_spill=20),
        json.dumps({"Event": "SparkListenerJobStart"}),
    ]
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    target = tmp_path / "events_1_test.zstd"
    target.write_bytes(zstd.ZstdCompressor().compress(payload))

    metrics = parse_eventlog(tmp_path)
    assert metrics.task_count == 1
    assert metrics.shuffle_read_bytes == 150
    assert metrics.shuffle_write_bytes == 200
    assert metrics.memory_bytes_spilled == 10
    assert metrics.disk_bytes_spilled == 20


def test_parse_eventlog_ignores_non_log_files(tmp_path: Path) -> None:
    (tmp_path / ".appstatus_x.crc").write_bytes(b"\x00" * 8)
    (tmp_path / "appstatus_x").write_text("", encoding="utf-8")
    assert parse_eventlog(tmp_path).task_count == 0
