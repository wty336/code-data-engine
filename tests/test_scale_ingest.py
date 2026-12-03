"""Stage 0 摄入的单测（M1）：字段映射、脏数据计数、分片级隔离与续跑。

全部离线：用 ``pyarrow`` 合成与 ``bigcode/starcoderdata`` 同布局的本地分片，
不联网、不装 ``huggingface_hub``。线上源 :class:`HuggingFaceParquetSource` 与本地源
共享同一段转换逻辑，因此这里测过的映射行为就是线上会跑的行为。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.scale.ingest import (
    DEFAULT_LANG_SOURCES,
    FieldMapping,
    HuggingFaceParquetSource,
    IngestStats,
    LangSource,
    LocalParquetSource,
    build_ingest_manifest,
    convert_row,
    disk_free_gb,
    has_blocking_issue,
    ingest_shards,
    preflight_ingest,
    write_ingest_manifest,
)
from src.scale.schemas import hash_content
from src.scale.sharded_io import (
    STAGE_MANIFEST_NAME,
    load_done_records,
    read_shard_rows,
    read_stage_manifest,
    shard_paths,
)

# --------------------------------------------------------------------------- #
# 合成原始分片（与 starcoderdata 同列名）
# --------------------------------------------------------------------------- #
RAW_SCHEMA = pa.schema(
    [
        pa.field("content", pa.string(), nullable=False),
        pa.field("max_stars_repo_name", pa.string(), nullable=True),
        pa.field("max_stars_repo_path", pa.string(), nullable=True),
        pa.field("max_stars_repo_licenses", pa.list_(pa.string()), nullable=True),
    ]
)


def _raw_row(index: int) -> dict[str, Any]:
    return {
        "content": f"def f{index}():\n    return {index}\n",
        "max_stars_repo_name": f"acme/repo{index % 3}",
        "max_stars_repo_path": f"src/mod_{index}.py",
        "max_stars_repo_licenses": ["MIT"],
    }


def _write_raw(path: Path, count: int, *, start: int = 0) -> Path:
    rows = [_raw_row(start + index) for index in range(count)]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=RAW_SCHEMA), path)
    return path


def _sources(**counts: int) -> tuple[LangSource, ...]:
    return tuple(
        LangSource(
            lang=lang,
            data_dir=lang,
            num_shards=count,
            available_shards=max(count, 10),
        )
        for lang, count in counts.items()
    )


def _dataset(root: Path, layout: dict[str, int]) -> Path:
    """Create ``root/<lang>/<n>.parquet`` shards with 2 rows each."""
    for lang, shard_count in layout.items():
        for index in range(shard_count):
            _write_raw(root / lang / f"data-{index:05d}.parquet", 2, start=index * 2)
    return root


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    return _dataset(
        tmp_path / "raw",
        {"python": 2, "javascript": 1, "cpp": 1},
    )


# --------------------------------------------------------------------------- #
# 1. 数据源
# --------------------------------------------------------------------------- #
def test_local_source_lists_shards_in_language_order(raw_root: Path) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    shards = source.list_shards()
    assert [(shard.lang, shard.index) for shard in shards] == [
        ("python", 0),
        ("python", 1),
        ("javascript", 0),
        ("cpp", 0),
    ]
    assert shards[0].name == "data-00000.parquet"


def test_local_source_honours_num_shards(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", {"python": 3})
    source = LocalParquetSource(root, lang_sources=_sources(python=2))
    assert [shard.index for shard in source.list_shards()] == [0, 1]


def test_lang_source_rejects_impossible_shard_count() -> None:
    with pytest.raises(ValueError):
        LangSource("python", "python", num_shards=60, available_shards=59)
    with pytest.raises(ValueError):
        LangSource("rust", "rust", num_shards=1, available_shards=1)


def test_default_sources_match_the_measured_subset() -> None:
    """规范 §0.1：Py 24/59 + JS 20/65 + C++ 16/48。"""
    assert [(s.lang, s.num_shards, s.available_shards) for s in DEFAULT_LANG_SOURCES] == [
        ("python", 24, 59),
        ("javascript", 20, 65),
        ("cpp", 16, 48),
    ]


# --------------------------------------------------------------------------- #
# 2. 行转换
# --------------------------------------------------------------------------- #
def test_convert_row_builds_a_valid_record() -> None:
    stats = IngestStats()
    row = convert_row(
        _raw_row(7), lang="python", shard_index=3, row_index=42, stats=stats
    )
    assert row is not None
    assert row["doc_id"] == "python_00003_000042"
    assert row["lang"] == "python"
    assert row["content"] == _raw_row(7)["content"]
    assert row["size_bytes"] == len(row["content"].encode("utf-8"))
    assert row["content_sha256"] == hash_content(row["content"])
    assert row["repo_name"] == "acme/repo1"
    assert row["repo_path"] == "src/mod_7.py"
    assert row["license"] == "mit", "协议统一小写，便于 R1 白名单比对"
    assert row["ast_metrics_json"] == "{}"
    assert stats.rows_read == 1 and stats.rows_written == 1


def test_convert_row_decodes_bytes_payload() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": b"x = 1\n"}, lang="python", shard_index=0, row_index=0, stats=stats
    )
    assert row is not None
    assert row["content"] == "x = 1\n"
    assert stats.decoded_bytes == 1


def test_convert_row_coerces_non_text_content() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": 12345}, lang="python", shard_index=0, row_index=0, stats=stats
    )
    assert row is not None
    assert row["content"] == "12345"
    assert stats.coerced_type == 1


def test_convert_row_drops_empty_and_missing_content() -> None:
    stats = IngestStats()
    assert convert_row({}, lang="python", shard_index=0, row_index=0, stats=stats) is None
    assert (
        convert_row(
            {"content": "   \n\t\n"},
            lang="python",
            shard_index=0,
            row_index=0,
            stats=stats,
        )
        is None
    )
    assert stats.dropped_empty == 2
    assert stats.missing_fields["content"] == 1


def test_convert_row_drops_oversized_content() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": "x" * 50},
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
        max_content_bytes=10,
    )
    assert row is None
    assert stats.dropped_oversized == 1


def test_convert_row_falls_back_to_alternate_column_names() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": "x = 1\n", "repo_name": "alt/repo", "path": "alt/a.py", "license": "MIT"},
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert row is not None
    assert row["repo_name"] == "alt/repo"
    assert row["repo_path"] == "alt/a.py"
    assert stats.missing_fields == {}


def test_convert_row_takes_the_first_licence_from_a_list() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": "x = 1\n", "max_stars_repo_licenses": ["", "Apache-2.0", "MIT"]},
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert row is not None
    assert row["license"] == "apache-2.0"


def test_convert_row_records_missing_provenance_fields() -> None:
    stats = IngestStats()
    row = convert_row(
        {"content": "x = 1\n"}, lang="python", shard_index=0, row_index=0, stats=stats
    )
    assert row is not None
    assert row["repo_name"] == "" and row["repo_path"] == "" and row["license"] == ""
    assert stats.missing_fields["max_stars_repo_name"] == 1
    assert stats.missing_fields["max_stars_repo_path"] == 1
    assert stats.missing_fields["max_stars_repo_licenses"] == 1


def test_convert_row_isolates_a_hostile_value() -> None:
    """单个字段炸掉只能损失这一行，不能中断整片（规范 §6.2 第 3 条）。"""

    class Exploding:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    stats = IngestStats()
    row = convert_row(
        {"content": Exploding()},
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert row is None
    assert stats.dropped_error == 1
    assert stats.rows_written == 0


def test_custom_field_mapping_is_respected() -> None:
    stats = IngestStats()
    mapping = FieldMapping(content="text", repo_name=("repository",))
    row = convert_row(
        {"text": "y = 2\n", "repository": "custom/repo"},
        lang="cpp",
        shard_index=0,
        row_index=0,
        mapping=mapping,
        stats=stats,
    )
    assert row is not None
    assert row["content"] == "y = 2\n"
    assert row["repo_name"] == "custom/repo"


# --------------------------------------------------------------------------- #
# 3. 端到端摄入
# --------------------------------------------------------------------------- #
def test_ingest_writes_one_shard_per_input_shard(
    raw_root: Path, tmp_path: Path
) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    output = tmp_path / "out"
    result = ingest_shards(source, output, batch_size=1)

    assert len(result.committed) == 4
    assert result.failed == []
    assert result.rows_written == 8
    # 每片 2 行：python 2 片 = 4，javascript 1 片 = 2，cpp 1 片 = 2
    assert result.stats.per_lang == {"python": 4, "javascript": 2, "cpp": 2}
    assert sorted(load_done_records(output)) == [0, 1, 2, 3]

    # 全局索引避开跨语言重名：python 0/1 → 0/1，javascript 0 → 2，cpp 0 → 3
    assert [record.rows for record in result.records()] == [2, 2, 2, 2]


def test_ingest_assigns_language_scoped_doc_ids(raw_root: Path, tmp_path: Path) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    output = tmp_path / "out"
    ingest_shards(source, output)

    docs = [
        row["doc_id"]
        for index in sorted(load_done_records(output))
        for row in read_shard_rows(shard_paths(output, index)[0])
    ]
    assert len(docs) == len(set(docs)), "doc_id 必须全局唯一"
    assert docs[0].startswith("python_00000_")
    assert any(doc.startswith("python_00001_") for doc in docs)
    assert any(doc.startswith("javascript_00000_") for doc in docs)
    assert any(doc.startswith("cpp_00000_") for doc in docs)


def test_ingest_output_conforms_to_the_record_schema(
    raw_root: Path, tmp_path: Path
) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=1))
    output = tmp_path / "out"
    ingest_shards(source, output)
    rows = read_shard_rows(shard_paths(output, 0)[0])
    assert all(
        set(row) == {
            "doc_id",
            "lang",
            "content",
            "repo_name",
            "repo_path",
            "license",
            "size_bytes",
            "content_sha256",
            "ast_metrics_json",
            "quality_score",
            "cluster_id",
        }
        for row in rows
    )


def test_ingest_is_resumable_and_byte_identical(raw_root: Path, tmp_path: Path) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    output = tmp_path / "out"
    first = ingest_shards(source, output)
    baseline = {
        index: shard_paths(output, index)[0].read_bytes()
        for index in range(4)
    }

    second = ingest_shards(source, output, resume=True)
    assert len(second.committed) == 0
    assert len(second.skipped) == 4
    assert second.rows_written == 0
    assert {index: shard_paths(output, index)[0].read_bytes() for index in range(4)} == baseline

    fresh = ingest_shards(source, output, resume=False)
    assert len(fresh.committed) == 4
    assert {index: shard_paths(output, index)[0].read_bytes() for index in range(4)} == baseline
    assert len(first.committed) == 4


# --------------------------------------------------------------------------- #
# 4. 失败隔离与重试
# --------------------------------------------------------------------------- #
def test_ingest_isolates_a_corrupt_shard(raw_root: Path, tmp_path: Path) -> None:
    (raw_root / "python" / "data-00001.parquet").write_text("not a parquet file")
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    output = tmp_path / "out"
    result = ingest_shards(source, output, max_attempts=1, sleep=lambda _: None)

    assert len(result.failed) == 1
    assert result.failed[0].shard.lang == "python"
    assert result.failed[0].shard.index == 1
    assert result.failed[0].error is not None
    assert len(result.committed) == 3, "坏片不影响其它片"
    assert sorted(load_done_records(output)) == [0, 2, 3]


def test_ingest_retries_a_transient_failure(raw_root: Path, tmp_path: Path) -> None:
    class FlakySource:
        def __init__(self, inner: LocalParquetSource, target: tuple[str, int]) -> None:
            self.inner = inner
            self.target = target
            self.calls: dict[tuple[str, int], int] = {}

        def list_shards(self):
            return self.inner.list_shards()

        def open_batches(
            self, shard, *, batch_size: int
        ) -> Iterator[list[dict[str, Any]]]:
            key = (shard.lang, shard.index)
            if key == self.target and self.calls.get(key, 0) < 1:
                self.calls[key] = self.calls.get(key, 0) + 1
                raise RuntimeError("transient network error")
            yield from self.inner.open_batches(shard, batch_size=batch_size)

    source = FlakySource(
        LocalParquetSource(raw_root, lang_sources=_sources(python=2)), ("python", 0)
    )
    output = tmp_path / "out"
    result = ingest_shards(
        source, output, max_attempts=3, backoff_base=0.0, sleep=lambda _: None
    )

    assert result.failed == []
    assert len(result.committed) == 2
    retried = [item for item in result.committed if item.attempts == 2]
    assert len(retried) == 1 and retried[0].shard.index == 0
    assert result.stats.attempt_failures == 1


def test_ingest_reports_failure_after_exhausting_attempts(
    raw_root: Path, tmp_path: Path
) -> None:
    class AlwaysBroken:
        def list_shards(self):
            return [s for s in LocalParquetSource(raw_root, lang_sources=_sources(python=1)).list_shards()]

        def open_batches(self, shard, *, batch_size: int):
            raise RuntimeError("permanent failure")
            yield  # pragma: no cover - 让函数成为生成器

    output = tmp_path / "out"
    result = ingest_shards(
        AlwaysBroken(), output, max_attempts=2, backoff_base=0.0, sleep=lambda _: None
    )
    assert len(result.failed) == 1
    assert result.failed[0].attempts == 2
    assert result.stats.attempt_failures == 2
    assert load_done_records(output) == {}


# --------------------------------------------------------------------------- #
# 5. 冒烟截断
# --------------------------------------------------------------------------- #
def test_ingest_truncates_at_max_rows_per_shard(tmp_path: Path) -> None:
    root = _dataset(tmp_path / "raw", {"python": 2})  # 每片 2 行
    source = LocalParquetSource(root, lang_sources=_sources(python=2))
    result = ingest_shards(source, tmp_path / "out", max_rows_per_shard=1)
    assert [record.rows for record in result.records()] == [1, 1]
    assert result.rows_written == 2


# --------------------------------------------------------------------------- #
# 6. 预检与阶段清单
# --------------------------------------------------------------------------- #
def test_preflight_passes_on_a_roomy_tmp_dir(tmp_path: Path) -> None:
    issues = preflight_ingest(tmp_path, min_free_gb=0.001, require_hf_token=False)
    assert issues == []
    assert not has_blocking_issue(issues)


def test_preflight_flags_low_disk(tmp_path: Path) -> None:
    issues = preflight_ingest(tmp_path, min_free_gb=10**6)
    assert [issue.code for issue in issues] == ["disk_low"]
    assert has_blocking_issue(issues)


def test_preflight_flags_missing_hf_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    issues = preflight_ingest(tmp_path, min_free_gb=0.001, require_hf_token=True)
    codes = {issue.code for issue in issues}
    assert codes == {"hf_token_missing", "hf_endpoint_unset"}
    assert has_blocking_issue(issues)

    monkeypatch.setenv("HF_TOKEN", "hf_dummy")
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com")
    assert preflight_ingest(tmp_path, min_free_gb=0.001, require_hf_token=True) == []


def test_disk_free_gb_reports_a_positive_number(tmp_path: Path) -> None:
    assert disk_free_gb(tmp_path) > 0.0
    assert disk_free_gb(tmp_path / "not" / "yet" / "created") > 0.0


def test_stage_manifest_captures_ingest_funnel(
    raw_root: Path, tmp_path: Path
) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=2, javascript=1, cpp=1))
    output = tmp_path / "out"
    result = ingest_shards(source, output)
    path = write_ingest_manifest(
        result,
        output,
        source_description={"hf_path": "bigcode/starcoderdata"},
        elapsed_sec=2.0,
    )
    assert path.name == STAGE_MANIFEST_NAME

    manifest = read_stage_manifest(path)
    assert manifest.stage == "stage0_ingest"
    assert manifest.metrics.rows_out == 8
    assert manifest.metrics.docs_per_sec == 4.0
    assert len(manifest.outputs) == 4
    assert manifest.metrics.extra["per_lang"] == {
        "python": 4,
        "javascript": 2,
        "cpp": 2,
    }
    assert manifest.metrics.extra["shards_committed"] == 4
    assert manifest.content_address()


def test_ingest_manifest_is_stable_across_identical_runs(
    raw_root: Path, tmp_path: Path
) -> None:
    """同样的输入与配置，两次独立运行的内容地址必须相同。"""
    sources = _sources(python=2, javascript=1, cpp=1)
    first_output = tmp_path / "a"
    second_output = tmp_path / "b"
    first = ingest_shards(LocalParquetSource(raw_root, lang_sources=sources), first_output)
    second = ingest_shards(LocalParquetSource(raw_root, lang_sources=sources), second_output)

    first_manifest = build_ingest_manifest(
        first, first_output, source_description={"hf_path": "x"}, elapsed_sec=1.0
    )
    second_manifest = build_ingest_manifest(
        second, second_output, source_description={"hf_path": "x"}, elapsed_sec=99.0
    )
    assert first_manifest.content_address() == second_manifest.content_address()


# --------------------------------------------------------------------------- #
# 7. 线上源：不联网也要能实例化与报错
# --------------------------------------------------------------------------- #
def test_hf_source_defaults_to_the_mirror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    source = HuggingFaceParquetSource()
    assert source.hf_path == "bigcode/starcoderdata"
    assert source.endpoint == "https://hf-mirror.com"


def test_hf_source_surfaces_a_clear_error_without_the_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CI 不装 huggingface_hub；报错必须指向安装方式，而不是抛原始 ImportError。"""
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub":
            raise ImportError("No module named 'huggingface_hub'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="huggingface_hub"):
        HuggingFaceParquetSource().list_shards()


def test_ingest_result_summary_is_json_safe(raw_root: Path, tmp_path: Path) -> None:
    source = LocalParquetSource(raw_root, lang_sources=_sources(python=1))
    result = ingest_shards(source, tmp_path / "out")
    payload = json.dumps(result.summary())
    assert json.loads(payload)["shards_committed"] == 1
