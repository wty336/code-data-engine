"""最终清洁语料导出与 ModelScope 数据集发布（M5 / 交付项 D6）。

本模块做两件完全解耦的事：

1. :func:`export_release_dataset`：从 Stage 4 ``final_root``（``<lang>/doc_ids.jsonl``）
   与 ``scored_root``（3B 打分后 Parquet）流式联接导出**真正经过 Stage 1–3 全链路过滤与去重**
   的纯净语料分片（``<out_dir>/data/<lang>/part-00000.parquet``）。
   直接传 ``scored/`` 会残留约 12% 被 L3 与 3D 剔除的死文档，因此发布前必须通过
   :func:`src.scale.final_corpus.iter_final_rows` 过滤并回填 ``cluster_id``。
   同时生成带 ModelScope YAML frontmatter 的 ``README.md`` 数据卡片与带 SHA-256 的
   ``export_manifest.json``。
2. :func:`publish_modelscope_dataset`：懒加载 ``modelscope`` SDK，创建或复用远端 dataset
   仓库，上传导出目录并执行抽样回读校验，最后原子写出与
   :func:`src.scale.report_writer.render_report_05` 契约对齐的 ``release.json``。

依赖约束：``modelscope`` 为 ``[scale]`` 可选依赖，只在发布函数内部懒加载；仅做离线导出或
无网单测时不要求安装 ``modelscope``。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from src.scale.final_corpus import FINAL_IDS_NAME, iter_final_rows, read_final_manifest
from src.scale.schemas import (
    ALLOWED_LANGUAGES,
    CODE_FILE_RECORD_ARROW_SCHEMA,
    SCHEMA_VERSION,
)
from src.scale.sharded_io import atomic_write_text

#: 每个导出 Parquet 分片的目标行数（5 万条/片，便于断点传输与远程在线预览）。
DEFAULT_SHARD_ROWS = 50_000
DEFAULT_COMPRESSION = "zstd"
DEFAULT_MODELSCOPE_BASE_URL = "https://modelscope.cn/datasets"


@dataclass(frozen=True)
class ExportConfig:
    """Parquet 导出配置。"""

    shard_rows: int = DEFAULT_SHARD_ROWS
    compression: str = DEFAULT_COMPRESSION
    langs: tuple[str, ...] = ALLOWED_LANGUAGES

    def __post_init__(self) -> None:
        if self.shard_rows <= 0:
            raise ValueError(f"shard_rows 必须大于 0，收到 {self.shard_rows}")


@dataclass(frozen=True)
class ExportResult:
    """纯净数据集导出摘要。"""

    out_dir: Path
    total_rows: int
    total_bytes: int
    shards_written: int
    rows_by_lang: dict[str, int]
    shards_by_lang: dict[str, list[str]]
    manifest_path: Path
    readme_path: Path
    sha256_by_file: dict[str, str]


@dataclass(frozen=True)
class ReleaseResult:
    """ModelScope 发布结果与 `release.json` 元数据。"""

    release_json_path: Path
    payload: dict[str, Any]
    verified: bool


def _human_size(num_bytes: int) -> str:
    """将字节数格式化为易读单位。"""
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    value = float(max(0, num_bytes))
    for unit in units[:-1]:
        if value < 1024.0:
            return f"{int(value)} B" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} {units[-1]}"


def _sha256_file(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _write_parquet_shard(
    rows: list[dict[str, Any]],
    dest_path: Path,
    *,
    compression: str,
) -> int:
    """原子写出单个严格对齐 ``CODE_FILE_RECORD_ARROW_SCHEMA`` 的 Parquet 分片。"""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".parquet.tmp")
    table = pa.Table.from_pylist(rows, schema=CODE_FILE_RECORD_ARROW_SCHEMA)
    try:
        pq.write_table(table, tmp_path, compression=compression)
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return dest_path.stat().st_size


def _build_card_frontmatter(langs: list[str], *, license_slug: str = "mit") -> str:
    """生成 ModelScope / HuggingFace 兼容的 YAML frontmatter。"""
    lines = [
        "---",
        f"license: {license_slug}",
        "language:",
        "- en",
        "task_categories:",
        "- text-generation",
        "pretty_name: Code-Data-Engine V2 Clean Pretraining Corpus",
        "configs:",
    ]
    for lang in langs:
        lines.append(f"- config_name: {lang}")
        lines.append("  data_files:")
        lines.append("  - split: train")
        lines.append(f"    path: data/{lang}/*.parquet")
    lines.append("---")
    return "\n".join(lines)


def _render_dataset_readme(
    *,
    langs: list[str],
    rows_by_lang: dict[str, int],
    total_rows: int,
    total_bytes: int,
    card_path: Path | None,
) -> str:
    """拼装 ModelScope 数据集根目录 ``README.md``。"""
    frontmatter = _build_card_frontmatter(langs)
    if card_path is not None and card_path.exists():
        body = card_path.read_text(encoding="utf-8").lstrip()
        if body.startswith("---\n"):
            end_idx = body.find("\n---\n", 4)
            if end_idx != -1:
                body = body[end_idx + 5 :].lstrip()
    else:
        lang_rows = "\n".join(
            f"| `{lang}` | {rows_by_lang[lang]:,} |" for lang in langs
        )
        body = (
            "# Code-Data-Engine V2 Clean Pretraining Corpus\n\n"
            f"- **总行数**：{total_rows:,}\n"
            f"- **Parquet 体积（zstd）**：{_human_size(total_bytes)}\n\n"
            "| 语言 | 文档数 |\n"
            "| :--- | ---: |\n"
            f"{lang_rows}\n"
        )
    return f"{frontmatter}\n\n{body.rstrip()}\n"


def _export_language_shards(
    *,
    lang: str,
    lang_scored_dir: Path,
    doc_ids_path: Path,
    out_dir: Path,
    cfg: ExportConfig,
    sha256_by_file: dict[str, str],
) -> tuple[int, int, list[str]]:
    """流式导出单个语言的清洁 Parquet 分片。"""
    lang_rows = 0
    total_bytes = 0
    shard_idx = 0
    lang_shards: list[str] = []
    buffer: list[dict[str, Any]] = []

    def _emit(buf: list[dict[str, Any]], idx: int) -> int:
        rel_path = f"data/{lang}/part-{idx:05d}.parquet"
        dest_path = out_dir / rel_path
        nbytes = _write_parquet_shard(buf, dest_path, compression=cfg.compression)
        sha256_by_file[rel_path] = _sha256_file(dest_path)
        lang_shards.append(rel_path)
        return nbytes

    for row in iter_final_rows(
        lang_scored_dir, doc_ids_path, expect_complete=True
    ):
        buffer.append(row)
        lang_rows += 1
        if len(buffer) >= cfg.shard_rows:
            total_bytes += _emit(buffer, shard_idx)
            shard_idx += 1
            buffer = []

    if buffer:
        total_bytes += _emit(buffer, shard_idx)

    return lang_rows, total_bytes, lang_shards


def export_release_dataset(
    final_root: Path,
    scored_root: Path,
    out_dir: Path,
    *,
    card_path: Path | None = None,
    config: ExportConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> ExportResult:
    """流式导出经过 3B+L3+3D 闭环筛选后的纯净 Parquet 分片集。

    Args:
        final_root: Stage 4 ``finalize`` 产出的根目录（含 ``<lang>/doc_ids.jsonl``）。
        scored_root: Stage 3B 写好 ``quality_score`` 的分语言根目录。
        out_dir: 导出目录；将在其下写入 ``data/<lang>/part-XXXXX.parquet``、
            ``README.md`` 与 ``export_manifest.json``。
        card_path: 可选，现有数据集卡片 Markdown（如 ``reports_scale/05_dataset_card_and_release.md``）。
        config: 导出配置；缺省按每片 50,000 行 ``zstd`` 压缩。
        progress: 可选进度输出回调。
    """
    cfg = config or ExportConfig()
    final_manifest_path = final_root / "final_manifest.json"
    final_manifest: dict[str, Any] | None = None
    if final_manifest_path.exists():
        final_manifest = read_final_manifest(final_manifest_path)

    active_langs = [
        lang for lang in cfg.langs if (final_root / lang / FINAL_IDS_NAME).exists()
    ]
    if not active_langs:
        raise FileNotFoundError(
            f"在 {final_root} 下未找到任何语言的 {FINAL_IDS_NAME}，请先运行 --stage 4 --only finalize"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_by_lang: dict[str, int] = {}
    shards_by_lang: dict[str, list[str]] = {}
    sha256_by_file: dict[str, str] = {}
    total_rows = 0
    total_bytes = 0
    shards_written = 0

    for lang in active_langs:
        doc_ids_path = final_root / lang / FINAL_IDS_NAME
        lang_scored_dir = scored_root / lang
        if not lang_scored_dir.exists():
            raise FileNotFoundError(f"缺少 Stage 3B 打分目录: {lang_scored_dir}")

        lang_rows, lang_bytes, lang_shards = _export_language_shards(
            lang=lang,
            lang_scored_dir=lang_scored_dir,
            doc_ids_path=doc_ids_path,
            out_dir=out_dir,
            cfg=cfg,
            sha256_by_file=sha256_by_file,
        )

        if final_manifest is not None:
            expected = int(final_manifest.get("langs", {}).get(lang, {}).get("final", -1))
            if expected >= 0 and lang_rows != expected:
                raise RuntimeError(
                    f"{lang} 导出行数 {lang_rows} 与 final_manifest.json ({expected}) 不一致"
                )

        rows_by_lang[lang] = lang_rows
        shards_by_lang[lang] = lang_shards
        total_rows += lang_rows
        total_bytes += lang_bytes
        shards_written += len(lang_shards)
        if progress is not None:
            progress(
                f"[export] {lang}: {lang_rows:,} rows -> {len(lang_shards)} shards"
            )

    if total_rows == 0:
        raise RuntimeError("最终导出行数为 0，拒绝生成空发布包")

    readme_path = out_dir / "README.md"
    atomic_write_text(
        readme_path,
        _render_dataset_readme(
            langs=active_langs,
            rows_by_lang=rows_by_lang,
            total_rows=total_rows,
            total_bytes=total_bytes,
            card_path=card_path,
        ),
    )

    manifest_path = out_dir / "export_manifest.json"
    manifest_payload = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "compression": cfg.compression,
        "shard_rows": cfg.shard_rows,
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "total_size_human": _human_size(total_bytes),
        "shards_written": shards_written,
        "rows_by_lang": rows_by_lang,
        "shards_by_lang": shards_by_lang,
        "sha256_by_file": sha256_by_file,
    }
    atomic_write_text(
        manifest_path, json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n"
    )
    return ExportResult(
        out_dir=out_dir,
        total_rows=total_rows,
        total_bytes=total_bytes,
        shards_written=shards_written,
        rows_by_lang=rows_by_lang,
        shards_by_lang=shards_by_lang,
        manifest_path=manifest_path,
        readme_path=readme_path,
        sha256_by_file=sha256_by_file,
    )


def _is_repo_exists_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(
        token in text
        for token in ("already exist", "already exists", "409", "10010", "已存在")
    )


def _default_modelscope_upload(
    *,
    export_dir: Path,
    dataset_id: str,
    token: str | None,
    visibility: str,
    commit_message: str,
) -> None:
    """懒加载 ``modelscope.hub.api.HubApi`` 并上传导出目录。"""
    try:
        from modelscope.hub.api import HubApi
    except ImportError as exc:  # pragma: no cover - 仅在缺 [scale] 时触发
        raise RuntimeError(
            "未安装 modelscope，无法发布数据集。请执行 `pip install -e '.[scale]'`。"
        ) from exc

    api = HubApi()
    if token:
        api.login(token)

    repo_exists = False
    if hasattr(api, "repo_exists"):
        repo_exists = bool(api.repo_exists(repo_id=dataset_id, repo_type="dataset"))
    if not repo_exists:
        try:
            api.create_repo(
                repo_id=dataset_id,
                repo_type="dataset",
                visibility=visibility,
            )
        except Exception as exc:
            if not _is_repo_exists_error(exc):
                raise

    api.upload_folder(
        repo_id=dataset_id,
        folder_path=str(export_dir),
        repo_type="dataset",
        commit_message=commit_message,
    )


def _default_modelscope_verify(
    *,
    dataset_id: str,
    langs: list[str],
    version: str,
    sample_file: str | None = None,
    token: str | None = None,
) -> bool:
    """从 ModelScope 远端下载首个 Parquet 分片抽样校验可读性与 Schema。"""
    try:
        from modelscope.hub.api import HubApi
        from modelscope.hub.file_download import dataset_file_download
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "未安装 modelscope，无法校验远端数据集。请执行 `pip install -e '.[scale]'`。"
        ) from exc

    api = HubApi()
    if token:
        api.login(token)

    remote_files = api.get_dataset_files(repo_id=dataset_id, recursive=True)
    remote_paths = [
        item.get("Path") or item.get("path") or ""
        for item in remote_files
        if isinstance(item, dict)
    ]
    target_file = sample_file
    if not target_file:
        parquet_candidates = sorted(p for p in remote_paths if p.endswith(".parquet"))
        target_file = parquet_candidates[0] if parquet_candidates else None
    if not target_file:
        raise RuntimeError(
            f"ModelScope 数据集 {dataset_id} (langs={langs}, version={version}) 远端未发现 Parquet 分片"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        local_path = Path(
            dataset_file_download(
                dataset_id=dataset_id,
                file_path=target_file,
                local_dir=tmpdir,
                token=token,
            )
        )
        table = pq.read_table(local_path, columns=["doc_id", "content"])
        if table.num_rows <= 0:
            raise RuntimeError(
                f"ModelScope 数据集 {dataset_id} 分片 {target_file} 行数为 0"
            )
    return True


def _load_export_summary(export_dir: Path) -> dict[str, Any]:
    """读取导出清单；若无清单则统计目录下 Parquet 体积与语言分布。"""
    manifest_path = export_dir / "export_manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    parquet_files = sorted(export_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(
            f"导出目录 {export_dir} 既无 export_manifest.json 也无 .parquet 分片"
        )
    total_bytes = sum(p.stat().st_size for p in parquet_files)
    total_rows = 0
    rows_by_lang: dict[str, int] = {}
    for p in parquet_files:
        meta = pq.read_metadata(p)
        total_rows += meta.num_rows
        lang = p.parent.name
        rows_by_lang[lang] = rows_by_lang.get(lang, 0) + meta.num_rows
    return {
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "total_size_human": _human_size(total_bytes),
        "shards_written": len(parquet_files),
        "rows_by_lang": rows_by_lang,
    }


def publish_modelscope_dataset(
    export_dir: Path,
    *,
    dataset_id: str,
    out_release_json: Path,
    version: str = "master",
    license_name: str = "MIT",
    visibility: str = "public",
    token: str | None = None,
    commit_message: str | None = None,
    verify_sample: bool = True,
    uploader: Callable[..., Any] | None = None,
    verifier: Callable[..., Any] | None = None,
    now_iso: str | None = None,
) -> ReleaseResult:
    """将纯净导出包上传至 ModelScope，并写出 ``release.json`` 供报告 05 消费。"""
    if "/" not in dataset_id:
        raise ValueError(
            f"dataset_id 须形如 '<namespace>/<dataset_name>'，收到: {dataset_id!r}"
        )
    summary = _load_export_summary(export_dir)
    if int(summary.get("total_rows", 0)) <= 0:
        raise ValueError(f"{export_dir} 总行数为 0，拒绝发布空数据集")

    resolved_token = (
        token
        or os.environ.get("MODELSCOPE_API_TOKEN")
        or os.environ.get("MODELSCOPE_TOKEN")
    )
    msg = commit_message or f"Release cleaned corpus ({version})"

    if uploader is not None:
        uploader(
            export_dir=export_dir,
            dataset_id=dataset_id,
            token=resolved_token,
            visibility=visibility,
            commit_message=msg,
        )
    else:
        _default_modelscope_upload(
            export_dir=export_dir,
            dataset_id=dataset_id,
            token=resolved_token,
            visibility=visibility,
            commit_message=msg,
        )

    rows_by_lang = dict(summary.get("rows_by_lang", {}))
    shards_by_lang = dict(summary.get("shards_by_lang", {}))
    first_shard: str | None = None
    for lang in rows_by_lang:
        lang_shards = shards_by_lang.get(lang) or []
        if lang_shards:
            first_shard = str(lang_shards[0])
            break

    verified = False
    if verify_sample:
        if verifier is not None:
            verified = bool(
                verifier(
                    dataset_id=dataset_id,
                    langs=list(rows_by_lang.keys()),
                    version=version,
                )
            )
        else:
            verified = _default_modelscope_verify(
                dataset_id=dataset_id,
                langs=list(rows_by_lang.keys()),
                version=version,
                sample_file=first_shard,
                token=resolved_token,
            )

    total_rows = int(summary["total_rows"])
    total_bytes = int(summary["total_bytes"])
    size_human = summary.get("total_size_human") or _human_size(total_bytes)
    uploaded_at = now_iso or datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "dataset_id": dataset_id,
        "url": f"{DEFAULT_MODELSCOPE_BASE_URL}/{dataset_id}",
        "version": version,
        "uploaded_at": uploaded_at,
        "license": license_name,
        "size": f"{total_rows:,} rows / {size_human}",
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "shards_written": int(summary.get("shards_written", 0)),
        "rows_by_lang": rows_by_lang,
        "verified": verified,
    }
    atomic_write_text(
        out_release_json, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )
    return ReleaseResult(
        release_json_path=out_release_json,
        payload=payload,
        verified=verified,
    )


def build_parser() -> argparse.ArgumentParser:
    """构建命令行解析器（支持 ``export`` 与 ``publish`` 两个子命令）。"""
    parser = argparse.ArgumentParser(
        description="导出 L3+3D 纯净语料 Parquet 分片并发布至 ModelScope。"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    exp = subparsers.add_parser("export", help="从 final/ + scored/ 导出纯净 Parquet 发布包")
    exp.add_argument("--final-root", type=Path, default=Path("data/scale/dedup/final"))
    exp.add_argument("--scored-root", type=Path, default=Path("data/scale/dedup/scored"))
    exp.add_argument("--out-dir", type=Path, default=Path("data/scale/release_pkg"))
    exp.add_argument(
        "--card-path",
        type=Path,
        default=Path("reports_scale/05_dataset_card_and_release.md"),
    )
    exp.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)
    exp.add_argument("--compression", default=DEFAULT_COMPRESSION)
    exp.add_argument("--langs", default=",".join(ALLOWED_LANGUAGES))

    pub = subparsers.add_parser("publish", help="上传导出包到 ModelScope 并写入 release.json")
    pub.add_argument("--export-dir", type=Path, default=Path("data/scale/release_pkg"))
    pub.add_argument("--dataset-id", required=True, help="<namespace>/<dataset_name>")
    pub.add_argument("--out-release-json", type=Path, default=Path("data/scale/release.json"))
    pub.add_argument("--version", default="master")
    pub.add_argument("--license", default="MIT")
    pub.add_argument("--visibility", choices=("public", "private"), default="public")
    pub.add_argument("--token", default=None, help="也可设置环境变量 MODELSCOPE_API_TOKEN")
    pub.add_argument("--commit-message", default=None)
    pub.add_argument(
        "--no-verify",
        action="store_true",
        help="跳过远端 MsDataset 抽样回读校验（如远端 Parquet 索引尚未就绪）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。"""
    args = build_parser().parse_args(argv)
    if args.command == "export":
        langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())
        card = args.card_path if args.card_path.exists() else None
        result = export_release_dataset(
            final_root=args.final_root,
            scored_root=args.scored_root,
            out_dir=args.out_dir,
            card_path=card,
            config=ExportConfig(
                shard_rows=args.shard_rows,
                compression=args.compression,
                langs=langs,
            ),
            progress=print,
        )
        print(
            json.dumps(
                {
                    "out_dir": str(result.out_dir),
                    "total_rows": result.total_rows,
                    "total_bytes": result.total_bytes,
                    "shards_written": result.shards_written,
                    "manifest": str(result.manifest_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.command == "publish":
        res = publish_modelscope_dataset(
            export_dir=args.export_dir,
            dataset_id=args.dataset_id,
            out_release_json=args.out_release_json,
            version=args.version,
            license_name=args.license,
            visibility=args.visibility,
            token=args.token,
            commit_message=args.commit_message,
            verify_sample=not args.no_verify,
        )
        print(json.dumps(res.payload, ensure_ascii=False, indent=2))
        return 0

    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
