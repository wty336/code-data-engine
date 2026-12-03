"""Stage 0 / Stage 1 驱动：摄入分片 + 流式清洗（V2 大规模引擎 M1）。

这是 M1 的最小可用入口，用于云端验收（5 万条烟雾、`kill -9` 续跑）。完整的
`run_scale_pipeline.py` 属于 M4，本脚本刻意只覆盖 Stage 0/1。

典型用法::

    # 冒烟：每语言 1 片、每片最多 5000 行，2 个 task 并行
    python scripts/run_scale_stage.py --smoke 5000 --tasks 2 --workers 2

    # 云端全量 Stage 0（从 HF 拉 60 片）
    python scripts/run_scale_stage.py --stage 0 --hf --shards-per-lang 24,20,16

    # 云端 Stage 1（16 task / 16 worker）
    python scripts/run_scale_stage.py --stage 1 --tasks 16 --workers 16

    # kill -9 之后续跑（默认就带 --resume）
    python scripts/run_scale_stage.py --stage 1 --tasks 16 --workers 16

退出码：``0`` 成功；``2`` 预检阻断；``3`` 漏斗不守恒或缺少 rank（数据不完整，
绝不允许当作成功往报告里写数字）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# 兼容两种调用方式：`python scripts/run_scale_stage.py`（仓库根不在 sys.path 时）
# 与 `python -m scripts.run_scale_stage`。云端首次开机不容易踩到这个坑。
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - 取决于调用方式
    sys.path.insert(0, str(_REPO_ROOT))

from src.scale.code_cleaner import CleanerConfig
from src.scale.ingest import (
    DEFAULT_LANG_SOURCES,
    HuggingFaceParquetSource,
    LangSource,
    LocalParquetSource,
    has_blocking_issue,
    ingest_shards,
    preflight_ingest,
    write_ingest_manifest,
)
from src.scale.schemas import StageInput
from src.scale.sharded_io import (
    build_stage_manifest,
    count_shard_rows,
    peak_rss_mb,
    write_stage_manifest,
)
from src.scale.steps import (
    DATATROVE_AVAILABLE,
    count_output_rows,
    merge_rank_stats,
    part_dirs,
    stage1_pipeline,
)

DEFAULT_LANGS = ("python", "javascript", "cpp")
SMOKE_ROWS = 5_000


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="run_scale_stage",
        description="V2 大规模数据引擎：Stage 0（摄入）与 Stage 1（清洗）的最小驱动。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=["0", "1", "all"],
        default="all",
        help="执行哪个阶段",
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="本地原始分片根目录（Stage 0 的离线数据源）",
    )
    parser.add_argument(
        "--hf",
        action="store_true",
        help="从 HuggingFace 拉取（需要 HF_TOKEN；bigcode/starcoderdata 为 gated）",
    )
    parser.add_argument("--hf-path", default="bigcode/starcoderdata", help="HF 数据集名")
    parser.add_argument("--stage0-dir", type=Path, default=Path("data/scale/stage0"))
    parser.add_argument("--stage1-dir", type=Path, default=Path("data/scale/stage1"))
    parser.add_argument(
        "--langs",
        default=",".join(DEFAULT_LANGS),
        help="逗号分隔的语言列表",
    )
    parser.add_argument(
        "--shards-per-lang",
        help="逗号分隔的分片数，顺序与 --langs 对应；缺省用规范 §0.1 的 24,20,16",
    )
    parser.add_argument(
        "--limit-rows",
        type=int,
        help="Stage 0：每个输入分片最多摄入多少行（冒烟用）",
    )
    parser.add_argument(
        "--stage1-limit-rows",
        type=int,
        help="Stage 1：每个 rank 最多处理多少文档（冒烟用）",
    )
    parser.add_argument(
        "--smoke",
        nargs="?",
        type=int,
        const=SMOKE_ROWS,
        default=None,
        help=f"一键冒烟：每语言 1 片 + 行数上限（默认 {SMOKE_ROWS}）",
    )
    parser.add_argument("--tasks", type=int, default=1, help="DataTrove task 数")
    parser.add_argument("--workers", type=int, default=1, help="DataTrove 并发进程数")
    parser.add_argument(
        "--start-method",
        choices=["spawn", "forkserver", "fork"],
        help="多进程启动方式；缺省 Windows 用 spawn、Linux 用 forkserver",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="忽略已有 .done，强制重写全部分片（默认续跑）",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="启用进程内精确去重（仅单进程有全局语义，生产请留给 Stage 2）",
    )
    parser.add_argument("--sink-dir", type=Path, help="误杀审计样本输出目录")
    parser.add_argument("--stats-dir", type=Path, help="各 rank 计数输出目录")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        help="stage_manifest.json 输出目录（缺省写到各 stage 目录）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="预检有阻断项时仍然执行（不建议）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    return parser


def _parse_langs(raw: str) -> list[str]:
    langs = [item.strip() for item in raw.split(",") if item.strip()]
    unknown = [lang for lang in langs if lang not in DEFAULT_LANGS]
    if unknown:
        raise SystemExit(f"不支持的语言: {unknown}，可选 {list(DEFAULT_LANGS)}")
    if not langs:
        raise SystemExit("--langs 不能为空")
    return langs


def _parse_shards(raw: str | None, langs: list[str]) -> dict[str, int]:
    """Resolve per-language shard counts, defaulting to the spec's measured subset."""
    if raw is None:
        return {spec.lang: spec.num_shards for spec in DEFAULT_LANG_SOURCES if spec.lang in langs}
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    if len(parts) != len(langs):
        raise SystemExit(
            f"--shards-per-lang 需要 {len(langs)} 个值（对应 {langs}），得到 {len(parts)} 个"
        )
    counts: dict[str, int] = {}
    for lang, value in zip(langs, parts, strict=True):
        try:
            counts[lang] = int(value)
        except ValueError:
            raise SystemExit(f"--shards-per-lang 的值必须是整数: {value!r}") from None
    return counts


def _lang_sources(langs: list[str], counts: dict[str, int]) -> tuple[LangSource, ...]:
    """Build ``LangSource`` specs, clamping availability to the spec's measurement."""
    available = {spec.lang: spec.available_shards for spec in DEFAULT_LANG_SOURCES}
    return tuple(
        LangSource(
            lang=lang,
            data_dir=lang,
            num_shards=counts[lang],
            available_shards=max(counts[lang], available.get(lang, counts[lang])),
        )
        for lang in langs
    )


def _resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    """Apply ``--smoke`` shortcuts and validate combinations."""
    if args.smoke is not None:
        args.langs = ",".join(DEFAULT_LANGS)
        args.shards_per_lang = ",".join("1" for _ in DEFAULT_LANGS)
        if args.limit_rows is None:
            args.limit_rows = args.smoke
        if args.stage1_limit_rows is None:
            args.stage1_limit_rows = args.smoke
    if args.stage in {"0", "all"} and not args.hf and args.raw_root is None:
        raise SystemExit("Stage 0 需要 --raw-root（本地）或 --hf（远程）")
    if args.workers > args.tasks:
        raise SystemExit(f"--workers({args.workers}) 不应大于 --tasks({args.tasks})")
    return args


# --------------------------------------------------------------------------- #
# Stage 0
# --------------------------------------------------------------------------- #
def run_stage0(args: argparse.Namespace, specs: tuple[LangSource, ...]) -> dict[str, Any]:
    """Ingest raw shards into ``--stage0-dir`` and write the stage manifest."""
    issues = preflight_ingest(
        args.stage0_dir,
        require_hf_token=bool(args.hf),
    )
    for issue in issues:
        print(f"[preflight:{issue.level}] {issue.code}: {issue.message}")
    if has_blocking_issue(issues) and not args.force:
        raise SystemExit(2)

    source = (
        HuggingFaceParquetSource(hf_path=args.hf_path, lang_sources=specs)
        if args.hf
        else LocalParquetSource(args.raw_root, lang_sources=specs)
    )

    started = time.perf_counter()
    result = ingest_shards(
        source,
        args.stage0_dir,
        resume=not args.no_resume,
        max_rows_per_shard=args.limit_rows,
    )
    elapsed = time.perf_counter() - started

    manifest_path = write_ingest_manifest(
        result,
        args.stage0_dir,
        source_description={
            "kind": "huggingface" if args.hf else "local",
            "hf_path": args.hf_path if args.hf else None,
            "raw_root": str(args.raw_root) if args.raw_root else None,
            "langs": [spec.lang for spec in specs],
            "shards_per_lang": {spec.lang: spec.num_shards for spec in specs},
            "limit_rows": args.limit_rows,
        },
        elapsed_sec=elapsed,
    )
    if args.manifest_dir:
        args.manifest_dir.mkdir(parents=True, exist_ok=True)
        target = args.manifest_dir / manifest_path.name
        target.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")

    summary = {
        "stage": "stage0_ingest",
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": peak_rss_mb(),
        "shards_total": len(result.outcomes),
        "shards_committed": len(result.committed),
        "shards_skipped": len(result.skipped),
        "shards_failed": len(result.failed),
        "rows_in": result.stats.rows_read,
        "rows_out": result.stats.rows_written,
        "docs_per_sec": round(result.stats.rows_written / elapsed, 1) if elapsed > 0 else None,
        "output_rows": count_shard_rows(args.stage0_dir),
        "manifest": str(manifest_path),
        "funnel": result.summary(),
    }
    print(_format_summary(summary))
    if result.failed:
        print(f"[warn] {len(result.failed)} 个分片失败，详见 manifest 的 extra.failed_shards")
    return summary


# --------------------------------------------------------------------------- #
# Stage 1
# --------------------------------------------------------------------------- #
def _default_start_method(explicit: str | None) -> str:
    if explicit:
        return explicit
    return "spawn" if sys.platform == "win32" else "forkserver"


def run_stage1(args: argparse.Namespace) -> dict[str, Any]:
    """Run the DataTrove cleaning pipeline over ``--stage0-dir``."""
    if not DATATROVE_AVAILABLE:
        raise SystemExit(
            "datatrove 未安装：`pip install -e \".[dev,scale]\"` 后重试（CI 不装该依赖）"
        )
    from datatrove.executor import LocalPipelineExecutor

    stage0_dir = Path(args.stage0_dir)
    if not stage0_dir.is_dir():
        raise SystemExit(f"Stage 0 输出目录不存在: {stage0_dir}")
    output_dir = Path(args.stage1_dir)
    stats_dir = Path(args.stats_dir) if args.stats_dir else output_dir / "_stats"
    sink_dir = Path(args.sink_dir) if args.sink_dir else output_dir / "_audit"
    logging_dir = output_dir / "_logs"

    pipeline = stage1_pipeline(
        stage0_dir,
        output_dir,
        config=CleanerConfig(),
        stats_dir=stats_dir,
        sink_dir=sink_dir,
        enable_exact_dedup=args.dedup,
        resume=not args.no_resume,
    )
    if args.stage1_limit_rows is not None:
        pipeline[0].max_rows = args.stage1_limit_rows

    start_method = _default_start_method(args.start_method)
    executor = LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=args.tasks,
        workers=args.workers,
        # DataTrove 只接受 str / DataFolder，传 Path 会在构造函数里报错
        logging_dir=str(logging_dir),
        skip_completed=not args.no_resume,
        start_method=start_method,
    )

    if args.dry_run:
        print(f"[dry-run] tasks={args.tasks} workers={args.workers} start_method={start_method}")
        print(f"[dry-run] {stage0_dir} -> {output_dir}")
        return {"stage": "stage1_clean", "dry_run": True}

    started = time.perf_counter()
    executor.run()
    elapsed = time.perf_counter() - started

    merged = merge_rank_stats(stats_dir)
    output_rows = count_output_rows(output_dir)
    summary: dict[str, Any] = {
        "stage": "stage1_clean",
        "elapsed_sec": round(elapsed, 3),
        "peak_rss_mb": peak_rss_mb(),
        "tasks": args.tasks,
        "workers": args.workers,
        "start_method": start_method,
        "parts": len(part_dirs(output_dir)),
        "output_rows": output_rows,
        "docs_per_sec": round(output_rows / elapsed, 1) if elapsed > 0 else None,
        **merged,
    }
    print(_format_summary(summary))

    manifest = build_stage_manifest(
        "stage1_clean",
        config={
            "tasks": args.tasks,
            "workers": args.workers,
            "start_method": start_method,
            "resume": not args.no_resume,
            "exact_dedup": args.dedup,
            "stage1_limit_rows": args.stage1_limit_rows,
        },
        elapsed_sec=elapsed,
        inputs=[
            StageInput(
                name="stage0",
                path=str(stage0_dir),
                rows=merged.get("rows_in"),
            )
        ],
        rows_in=merged.get("rows_in"),
        rows_out=output_rows,
        extra={key: value for key, value in merged.items()},
    )
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else output_dir
    manifest_path = write_stage_manifest(manifest_dir, manifest)
    summary["manifest"] = str(manifest_path)
    summary["content_address"] = manifest.content_address()

    if not merged.get("conserved", False):
        print(
            "[error] 漏斗不守恒 / 缺少 rank："
            f"rows_in={merged.get('rows_in')} kept={merged.get('rows_kept')} "
            f"dropped={merged.get('rows_dropped')} ranks={merged.get('ranks_total')}/{args.tasks}",
            file=sys.stderr,
        )
        print(summary_json(summary))
        raise SystemExit(3)
    return summary


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def summary_json(summary: dict[str, Any]) -> str:
    """Serialise a summary dict for machine consumption."""
    return json.dumps(summary, ensure_ascii=False, indent=2, default=str)


def _format_summary(summary: dict[str, Any]) -> str:
    """Render a compact human readable block for the console."""
    lines = [f"== {summary.get('stage')} =="]
    for key in (
        "elapsed_sec",
        "peak_rss_mb",
        "docs_per_sec",
        "rows_in",
        "rows_out",
        "rows_kept",
        "rows_dropped",
        "retention",
        "shards_committed",
        "shards_skipped",
        "shards_failed",
        "parts",
        "output_rows",
        "conserved",
    ):
        if key in summary:
            lines.append(f"  {key:16} = {summary[key]}")
    if summary.get("per_rule"):
        lines.append("  per_rule        = " + json.dumps(summary["per_rule"], ensure_ascii=False))
    if summary.get("per_level"):
        lines.append("  per_level       = " + json.dumps(summary["per_level"], ensure_ascii=False))
    if summary.get("manifest"):
        lines.append(f"  manifest        = {summary['manifest']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    args = build_parser().parse_args(argv)
    args = _resolve_args(args)
    langs = _parse_langs(args.langs)
    counts = _parse_shards(args.shards_per_lang, langs)
    specs = _lang_sources(langs, counts)

    if args.dry_run:
        print(f"[dry-run] langs={langs} shards={counts} limit_rows={args.limit_rows}")
        return 0

    summary: dict[str, Any] = {"langs": langs, "shards_per_lang": counts}
    if args.stage in {"0", "all"}:
        summary["stage0"] = run_stage0(args, specs)
    if args.stage in {"1", "all"}:
        summary["stage1"] = run_stage1(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
