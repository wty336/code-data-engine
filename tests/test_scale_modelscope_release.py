"""M5 单测：L3+3D 纯净 Parquet 导出与 ModelScope 发布元数据闭环（无网/无 modelscope 依赖）。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.scale.final_corpus import build_final_manifest
from src.scale.modelscope_release import (
    ExportConfig,
    export_release_dataset,
    publish_modelscope_dataset,
)
from src.scale.modelscope_release import main as release_main
from src.scale.report_writer import write_reports
from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA, hash_content


def _build_fake_pipeline_dir(root: Path) -> tuple[Path, Path]:
    """构造含被 L3 与 3D 淘汰行、且 scored cluster_id=None 的最小多语言目录。"""
    scored_root = root / "scored"
    l3_root = root / "l3"
    decontam_root = root / "decontam"
    final_root = root / "final"

    py_rows = [
        ("py_keep_0", "def add(a, b):\n    return a + b\n", 3.5),
        ("py_l3_drop", "def dead():\n    return 0\n", 3.9),
        ("py_decontam_drop", "def leaked():\n    return 42\n", 4.1),
        ("py_keep_1", "def mul(a, b):\n    return a * b\n", 3.2),
    ]
    js_rows = [
        ("js_keep_0", "export const id = (x) => x;\n", 2.9),
        ("js_l3_drop", "export const dup = (x) => x;\n", 2.8),
    ]

    for lang, rows in (("python", py_rows), ("javascript", js_rows)):
        lang_dir = scored_root / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        records = [
            {
                "doc_id": doc_id,
                "lang": lang,
                "content": code,
                "repo_name": "org/repo",
                "repo_path": f"src/{doc_id}",
                "license": "mit",
                "size_bytes": len(code.encode("utf-8")),
                "content_sha256": hash_content(code),
                "ast_metrics_json": "{}",
                "quality_score": float(score),
                "cluster_id": None,
            }
            for doc_id, code, score in rows
        ]
        table = pa.Table.from_pylist(records, schema=CODE_FILE_RECORD_ARROW_SCHEMA)
        pq.write_table(table, lang_dir / "shard_00000.parquet")

    # L3 保留集（不含 *_l3_drop），并携带真实 cluster_id
    (l3_root / "python").mkdir(parents=True, exist_ok=True)
    (l3_root / "python" / "kept_ids.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"doc_id": "py_keep_0", "lang": "python", "cluster_id": 10}),
                json.dumps({"doc_id": "py_decontam_drop", "lang": "python", "cluster_id": 11}),
                json.dumps({"doc_id": "py_keep_1", "lang": "python", "cluster_id": 12}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (l3_root / "javascript").mkdir(parents=True, exist_ok=True)
    (l3_root / "javascript" / "kept_ids.jsonl").write_text(
        json.dumps({"doc_id": "js_keep_0", "lang": "javascript", "cluster_id": 20})
        + "\n",
        encoding="utf-8",
    )

    # 3D 去污命中（剔除 py_decontam_drop）
    (decontam_root / "python").mkdir(parents=True, exist_ok=True)
    (decontam_root / "python" / "removed.jsonl").write_text(
        json.dumps({"doc_id": "py_decontam_drop", "reason": "exact_match"}) + "\n",
        encoding="utf-8",
    )
    (decontam_root / "javascript").mkdir(parents=True, exist_ok=True)
    (decontam_root / "javascript" / "removed.jsonl").write_text("", encoding="utf-8")

    build_final_manifest(l3_root, decontam_root, final_root, ["python", "javascript"])
    return final_root, scored_root


def test_export_release_filters_l3_and_backfills_cluster(tmp_path: Path) -> None:
    """导出集只含 L3+3D 交集文档，严格剔除死文档并回填 cluster_id。"""
    final_root, scored_root = _build_fake_pipeline_dir(tmp_path)
    out_dir = tmp_path / "release_pkg"
    card = tmp_path / "05_card.md"
    card.write_text(
        "---\nlicense: apache-2.0\n---\n\n# 自定义卡片\n\n正文内容。\n",
        encoding="utf-8",
    )

    res = export_release_dataset(
        final_root=final_root,
        scored_root=scored_root,
        out_dir=out_dir,
        card_path=card,
        config=ExportConfig(shard_rows=1, langs=("python", "javascript", "cpp")),
    )

    assert res.total_rows == 3
    assert res.rows_by_lang == {"python": 2, "javascript": 1}
    assert res.shards_written == 3

    py_tables = [pq.read_table(out_dir / rel) for rel in res.shards_by_lang["python"]]
    py_concat = pa.concat_tables(py_tables)
    assert py_concat.schema.equals(CODE_FILE_RECORD_ARROW_SCHEMA)
    assert py_concat["doc_id"].to_pylist() == ["py_keep_0", "py_keep_1"]
    assert py_concat["cluster_id"].to_pylist() == [10, 12]
    assert [round(v, 2) for v in py_concat["quality_score"].to_pylist()] == [3.5, 3.2]

    js_table = pq.read_table(out_dir / res.shards_by_lang["javascript"][0])
    assert js_table["doc_id"].to_pylist() == ["js_keep_0"]
    assert js_table["cluster_id"].to_pylist() == [20]

    # 校验 export_manifest.json 的 SHA-256 与磁盘一致
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    for rel, expected_sha in manifest["sha256_by_file"].items():
        actual_sha = hashlib.sha256((out_dir / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha

    # README 只有有数据的语言 config，且不重复拼两个 frontmatter
    readme_text = res.readme_path.read_text(encoding="utf-8")
    assert readme_text.count("---\n") == 2
    assert "config_name: python" in readme_text
    assert "config_name: javascript" in readme_text
    assert "config_name: cpp" not in readme_text
    assert "# 自定义卡片" in readme_text


def test_export_raises_on_missing_final(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="doc_ids.jsonl"):
        export_release_dataset(
            final_root=tmp_path / "missing_final",
            scored_root=tmp_path / "missing_scored",
            out_dir=tmp_path / "out",
        )


def test_publish_writes_release_json_and_renders_report_05(tmp_path: Path) -> None:
    """release.json 完整对接报告 05 §5 ModelScope 发布表。"""
    final_root, scored_root = _build_fake_pipeline_dir(tmp_path)
    export_dir = tmp_path / "release_pkg"
    export_release_dataset(final_root, scored_root, export_dir)

    uploaded_calls: list[dict[str, object]] = []
    verified_calls: list[dict[str, object]] = []

    def _fake_uploader(**kwargs: object) -> None:
        uploaded_calls.append(dict(kwargs))

    def _fake_verifier(**kwargs: object) -> bool:
        verified_calls.append(dict(kwargs))
        return True

    release_json = tmp_path / "release.json"
    rel_res = publish_modelscope_dataset(
        export_dir,
        dataset_id="wty336/code-data-engine-v2-3m",
        out_release_json=release_json,
        version="v1.0.0",
        license_name="MIT",
        visibility="public",
        token="ms-secret-token",
        verify_sample=True,
        uploader=_fake_uploader,
        verifier=_fake_verifier,
        now_iso="2026-12-04T14:00:00+00:00",
    )

    assert rel_res.verified is True
    assert len(uploaded_calls) == 1
    assert uploaded_calls[0]["dataset_id"] == "wty336/code-data-engine-v2-3m"
    assert uploaded_calls[0]["token"] == "ms-secret-token"
    assert len(verified_calls) == 1

    saved = json.loads(release_json.read_text(encoding="utf-8"))
    assert saved["dataset_id"] == "wty336/code-data-engine-v2-3m"
    assert saved["url"] == "https://modelscope.cn/datasets/wty336/code-data-engine-v2-3m"
    assert saved["version"] == "v1.0.0"
    assert saved["license"] == "MIT"
    assert "3 rows / " in saved["size"]

    reports_dir = tmp_path / "reports"
    paths = write_reports(
        out_dir=reports_dir,
        final_manifest=final_root / "final_manifest.json",
        release_json=release_json,
    )
    report_05 = paths["05"].read_text(encoding="utf-8")
    assert "wty336/code-data-engine-v2-3m" in report_05
    assert "https://modelscope.cn/datasets/wty336/code-data-engine-v2-3m" in report_05
    assert "待 M5 补齐" not in report_05


def test_publish_without_modelscope_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final_root, scored_root = _build_fake_pipeline_dir(tmp_path)
    export_dir = tmp_path / "release_pkg"
    export_release_dataset(final_root, scored_root, export_dir)

    monkeypatch.setitem(sys.modules, "modelscope", None)
    monkeypatch.setitem(sys.modules, "modelscope.hub", None)
    monkeypatch.setitem(sys.modules, "modelscope.hub.api", None)

    with pytest.raises(RuntimeError, match=r"\.\[scale\]"):
        publish_modelscope_dataset(
            export_dir,
            dataset_id="wty336/code-data-engine-v2-3m",
            out_release_json=tmp_path / "release.json",
        )


def test_modelscope_cli_export_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    final_root, scored_root = _build_fake_pipeline_dir(tmp_path)
    out_dir = tmp_path / "cli_pkg"
    rc = release_main(
        [
            "export",
            "--final-root",
            str(final_root),
            "--scored-root",
            str(scored_root),
            "--out-dir",
            str(out_dir),
            "--langs",
            "python,javascript",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert '"total_rows": 3' in captured.out
    assert (out_dir / "README.md").exists()
    assert (out_dir / "export_manifest.json").exists()
