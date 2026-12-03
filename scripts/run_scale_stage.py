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

    # Stage 3A：为 L3 与质量分类器算 embedding（CPU 即可，1:1 对应 Stage 1 分片）
    python scripts/run_scale_stage.py --stage 3 --langs python --embed-device cuda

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

from src.scale.benchmark_v1_vs_v2 import V1_BASELINE_SEC  # noqa: F401  (报告参考值)
from src.scale.code_cleaner import CleanerConfig
from src.scale.datatrove_minhash import (
    DEFAULT_HASHES_PER_BUCKET,
    DEFAULT_NUM_BUCKETS,
    dedup_minhash_datatrove,
)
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
from src.scale.minhash_external import (
    DEFAULT_BANDS,
    DEFAULT_NUM_PERM,
    MinhashConfig,
    dedup_minhash,
)
from src.scale.ray_embed_score import (
    DEFAULT_BATCH_SIZE as DEFAULT_EMBED_BATCH_SIZE,
)
from src.scale.ray_embed_score import (
    DEFAULT_MAX_CHARS as DEFAULT_EMBED_MAX_CHARS,
)
from src.scale.ray_embed_score import (
    DEFAULT_MODEL_NAME as DEFAULT_EMBED_MODEL,
)
from src.scale.ray_embed_score import (
    SentenceTransformerEncoder,
    run_local_embed,
    run_ray_embed,
)
from src.scale.schemas import StageInput
from src.scale.semdedup_faiss import (
    DEFAULT_CLUSTERS,
    DEFAULT_THRESHOLD,
    load_embeddings,
    semdedup,
)
from src.scale.sharded_io import (
    SHARD_TARGET_BYTES,
    SHARD_TARGET_ROWS,
    build_stage_manifest,
    count_shard_rows,
    load_done_records,
    peak_rss_mb,
    shard_set_digest,
    write_stage_manifest,
)
from src.scale.spark_dedup import (
    DEFAULT_DRIVER_MEMORY,
    DEFAULT_REPO_MAX_FILES,
    DEFAULT_SHUFFLE_PARTITIONS,
    SparkDedupConfig,
    dedup_shards,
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
        description=(
            "V2 大规模数据引擎的最小驱动：Stage 0/1（摄入+清洗）、Stage 2（L1/L2/L3 去重）、"
            "Stage 3A（向量抽取）。"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=["0", "1", "2", "3", "all"],
        default="all",
        help="执行哪个阶段（all = 0 + 1，不含 2/3）",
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
    # ---- Stage 2（去重）----
    parser.add_argument(
        "--dedup-dir",
        type=Path,
        default=Path("data/scale/dedup"),
        help="Stage 2 输出根目录（L1/L2/L3 各一个子目录）",
    )
    parser.add_argument(
        "--only",
        default="l1,l2",
        help="Stage 2 只跑这些步骤（逗号分隔：l1,l2,l3）；l3 需要 --l3-emb-dir",
    )
    parser.add_argument(
        "--repo-max-files",
        type=int,
        default=DEFAULT_REPO_MAX_FILES,
        help="L1 单仓库单语言文件数上限（已按实测分布校准）",
    )
    parser.add_argument(
        "--shuffle-partitions",
        type=int,
        default=DEFAULT_SHUFFLE_PARTITIONS,
        help="L1 Spark shuffle 分区数（低内存专项压测口径）",
    )
    parser.add_argument("--driver-memory", default=DEFAULT_DRIVER_MEMORY)
    parser.add_argument(
        "--l1-output-partitions",
        type=int,
        default=64,
        help="L1 输出分区数（越小单分区越大，sortWithinPartitions 越吃内存）",
    )
    parser.add_argument(
        "--l1-parquet-batch-size",
        type=int,
        default=128,
        help="L1 读取 Parquet 的批大小（关闭向量化读取后生效）",
    )
    parser.add_argument(
        "--l1-vectorized-reader",
        action="store_true",
        help="启用 Parquet 向量化读取（默认关闭：4096 行 × 1.7 KB 会在 6 GB 堆内 OOM）",
    )
    parser.add_argument(
        "--minhash-perm", type=int, default=DEFAULT_NUM_PERM, help="L2 签名长度"
    )
    parser.add_argument("--minhash-bands", type=int, default=DEFAULT_BANDS, help="L2 band 数")
    parser.add_argument(
        "--minhash-num-buckets",
        type=int,
        default=DEFAULT_NUM_BUCKETS,
        help="L2（datatrove）桶数；规范里的 b=14 即此值",
    )
    parser.add_argument(
        "--minhash-hashes-per-bucket",
        type=int,
        default=DEFAULT_HASHES_PER_BUCKET,
        help="L2（datatrove）每桶哈希数；总哈希 = buckets × hashes",
    )
    parser.add_argument(
        "--l2-engine",
        choices=["datatrove", "internal"],
        default="datatrove",
        help="L2 引擎：datatrove（外存并查集，生产路径）或 internal（自实现回退）",
    )
    parser.add_argument(
        "--l2-workers",
        type=int,
        default=16,
        help="L2 的并行 worker 数（datatrove executor 按分片分发）",
    )
    parser.add_argument(
        "--l3-emb-dir",
        type=Path,
        help="L3 输入：embedding 分片目录（doc_id/lang/embedding[/quality_score]）",
    )
    parser.add_argument("--semdedup-clusters", type=int, default=DEFAULT_CLUSTERS)
    parser.add_argument("--semdedup-threshold", type=float, default=DEFAULT_THRESHOLD)
    # ---- Stage 3（嵌入，供 L3 与质量分类器使用）----
    parser.add_argument(
        "--emb-dir",
        type=Path,
        help="Stage 3A 输出目录；缺省 <dedup-dir>/emb，1:1 对应 Stage 1 分片索引",
    )
    parser.add_argument(
        "--embed-model", default=DEFAULT_EMBED_MODEL, help="嵌入模型（与 V1 同源才可回归对比）"
    )
    parser.add_argument(
        "--embed-device",
        default=None,
        help="cuda / cpu；缺省交给 sentence-transformers 自行选择",
    )
    parser.add_argument(
        "--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE
    )
    parser.add_argument("--embed-max-chars", type=int, default=DEFAULT_EMBED_MAX_CHARS)
    parser.add_argument(
        "--embed-ray",
        action="store_true",
        help="走 Ray Data GPU 路径（需 ray；不保证与 Stage 1 分片 1:1，质量打分不可直接接）",
    )
    parser.add_argument("--embed-actors", type=int, default=1, help="Ray GPU actor 数")
    parser.add_argument(
        "--embed-limit-rows",
        type=int,
        help="Stage 3 冒烟：只编码前 N 条（自动关闭续跑，避免残缺分片被当成完成）",
    )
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
    parser.add_argument(
        "--shard-rows",
        type=int,
        default=SHARD_TARGET_ROWS,
        help="Stage 1 每个输出分片的最大行数（调小可让分片更早落盘，便于中断测试）",
    )
    parser.add_argument(
        "--shard-bytes",
        type=int,
        default=SHARD_TARGET_BYTES,
        help="Stage 1 每个输出分片的载荷上限（字节）；<=0 表示不按字节切分",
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

    input_fingerprint = shard_set_digest(load_done_records(stage0_dir, verify=False))

    pipeline = stage1_pipeline(
        stage0_dir,
        output_dir,
        input_fingerprint=input_fingerprint,
        config=CleanerConfig(),
        stats_dir=stats_dir,
        sink_dir=sink_dir,
        enable_exact_dedup=args.dedup,
        target_rows=args.shard_rows,
        target_bytes=(args.shard_bytes or None),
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
            "shard_rows": args.shard_rows,
            "shard_bytes": args.shard_bytes,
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

    problems: list[str] = []
    if not merged.get("conserved", False):
        problems.append(
            "漏斗不守恒："
            f"rows_in={merged.get('rows_in')} kept={merged.get('rows_kept')} "
            f"dropped={merged.get('rows_dropped')} ranks={merged.get('ranks_total')}/{args.tasks}"
        )
    if output_rows != merged.get("rows_kept"):
        # 统计说保留了 N 条，但落盘只有 M 条 —— 说明有文档被静默丢弃
        # （典型原因：续跑到一个输入已变更的 part 目录）。
        problems.append(
            f"输出行数({output_rows}) != 保留行数({merged.get('rows_kept')})，存在静默丢失"
        )
    if problems:
        for problem in problems:
            print(f"[error] {problem}", file=sys.stderr)
        print(summary_json(summary))
        raise SystemExit(3)
    return summary


# --------------------------------------------------------------------------- #
# 输出
# --------------------------------------------------------------------------- #
def _parse_only(raw: str) -> list[str]:
    """Parse ``--only`` into an ordered, validated step list."""
    allowed = ("l1", "l2", "l3")
    steps = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [step for step in steps if step not in allowed]
    if unknown:
        raise SystemExit(f"--only 里有未知步骤 {unknown}，可选 {list(allowed)}")
    return steps


def run_stage2(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """Run the L1 → L2 (+L3) dedup chain and return a summary.

    L1 是全局精确去重 + 仓库级截断（Spark）；L2 是**分语言**的外存 MinHash 四阶段，
    因此按语言分别跑；L3 需要预先算好的 embedding，缺目录时明确报错而不是静默跳过。
    """
    steps = _parse_only(args.only)
    dedup_dir = args.dedup_dir
    l1_dir = dedup_dir / "l1"
    l2_dir = dedup_dir / "l2"
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "stage": "stage2_dedup",
        "steps": steps,
        "config": {
            "repo_max_files": args.repo_max_files,
            "shuffle_partitions": args.shuffle_partitions,
            "driver_memory": args.driver_memory,
            "l2_engine": args.l2_engine,
            "l2_workers": args.l2_workers,
            "minhash_perm": args.minhash_perm,
            "minhash_bands": args.minhash_bands,
            "minhash_num_buckets": args.minhash_num_buckets,
            "minhash_hashes_per_bucket": args.minhash_hashes_per_bucket,
            "semdedup_clusters": args.semdedup_clusters,
            "semdedup_threshold": args.semdedup_threshold,
        },
    }

    if "l1" in steps:
        print(f"[stage2] L1 精确去重 + 仓库截断 → {l1_dir}")
        l1 = dedup_shards(
            args.stage1_dir,
            l1_dir,
            config=SparkDedupConfig(
                repo_max_files=args.repo_max_files,
                shuffle_partitions=args.shuffle_partitions,
                driver_memory=args.driver_memory,
                output_partitions=args.l1_output_partitions,
                parquet_vectorized_reader=args.l1_vectorized_reader,
                parquet_batch_size=args.l1_parquet_batch_size,
            ),
        )
        summary["l1"] = l1.summary()
        print(_format_summary({"stage": "stage2_l1", **l1.summary()}))

    l2_input = l1_dir if l1_dir.exists() else args.stage1_dir

    if "l2" in steps:
        summary["l2"] = {}
        minhash_config = MinhashConfig(num_perm=args.minhash_perm, bands=args.minhash_bands)
        for lang in langs:
            out = l2_dir / lang
            if args.l2_engine == "datatrove":
                print(
                    f"[stage2] L2 datatrove 四阶段 [{lang}] "
                    f"buckets={args.minhash_num_buckets} "
                    f"hashes/bucket={args.minhash_hashes_per_bucket} "
                    f"workers={args.l2_workers} → {out}"
                )
                l2 = dedup_minhash_datatrove(
                    l2_input,
                    out,
                    code_lang=lang,
                    workers=args.l2_workers,
                    num_buckets=args.minhash_num_buckets,
                    hashes_per_bucket=args.minhash_hashes_per_bucket,
                    target_rows=args.shard_rows,
                    progress=lambda message: print(message, flush=True),
                )
            else:
                print(
                    f"[stage2] L2 自实现四阶段 [{lang}] "
                    f"perm={minhash_config.num_perm} bands={minhash_config.bands} "
                    f"(阈值≈{minhash_config.approximate_threshold:.2f}) → {out}"
                )
                l2 = dedup_minhash(
                    l2_input,
                    out,
                    config=minhash_config,
                    target_rows=args.shard_rows,
                    lang=lang,
                    progress=lambda message: print(message, flush=True),
                )
            summary["l2"][lang] = l2.summary()
            print(_format_summary({"stage": f"stage2_l2_{lang}", **l2.summary()}))

    if "l3" in steps:
        if args.l3_emb_dir is None:
            raise SystemExit("--only 含 l3 时必须提供 --l3-emb-dir")
        print(f"[stage2] L3 SemDeDup ← {args.l3_emb_dir}")
        doc_ids, vectors, quality = load_embeddings(args.l3_emb_dir)
        if vectors.shape[0] == 0:
            raise SystemExit(f"{args.l3_emb_dir} 下没有可用 embedding")
        l3 = semdedup(
            vectors,
            doc_ids,
            clusters=args.semdedup_clusters,
            threshold=args.semdedup_threshold,
            quality=quality or None,
        )
        summary["l3"] = l3.summary()
        print(_format_summary({"stage": "stage2_l3", **l3.summary()}))

    summary["elapsed_sec"] = round(time.perf_counter() - started, 3)
    manifest = build_stage_manifest(
        "stage2_dedup",
        config=summary["config"],
        elapsed_sec=summary["elapsed_sec"],
        inputs=[
            StageInput(
                name="stage1",
                path=str(args.stage1_dir),
                rows=summary.get("l1", {}).get("rows_in"),
            )
        ],
        rows_in=summary.get("l1", {}).get("rows_in"),
        rows_out=summary.get("l1", {}).get("rows_out"),
        extra={key: value for key, value in summary.items() if key.startswith("l")},
    )
    # 签名是 (stage_dir, manifest)：目录 + 清单对象，函数内部拼 stage_manifest.json。
    manifest_path = write_stage_manifest(dedup_dir, manifest)
    summary["manifest"] = str(manifest_path)
    print(f"[stage2] manifest = {manifest_path}")
    return summary


def run_stage3(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """Stage 3A：把 Stage 1 分片编码成 embedding 分片（供 L3 与 3B 打分）。

    为什么它排在 M2 之前也不返工：L3 的输入就是这份向量，``semdedup_faiss`` 早就按
    ``emb 目录 + *.parquet`` 定好了接口，所以 3A 只是把 L3 缺的那一环补上。
    本地路径产出与 Stage 1 **同索引**的分片，断点续跑只看 ``.done``；Ray 路径会重分区，
    不能直接接 3B 的逐分片 join（``score_shards`` 会明确报错）。
    """
    stage1_dir = Path(args.stage1_dir)
    emb_dir = Path(args.emb_dir) if args.emb_dir is not None else Path(args.dedup_dir) / "emb"
    limit_rows = args.embed_limit_rows
    resume = not args.no_resume
    if limit_rows is not None and resume:
        # 冒烟用的行数上限会把「只编码了前 N 条」的分片写成已完成；显式关掉续跑。
        print("[stage3] --embed-limit-rows 已给出，自动关闭续跑（冒烟语义）")
        resume = False
    # 先确认输入存在再加载模型：sentence-transformers 首次会下 ~130 MB 权重，
    # 为一条「目录是空的」错误付这个代价毫无必要。
    if not load_done_records(stage1_dir, verify=False):
        raise SystemExit(f"{stage1_dir} 下没有已提交分片；先跑 --stage 1 产出 Stage 1")

    if args.embed_ray:
        summary = run_ray_embed(
            stage1_dir,
            emb_dir,
            model_name=args.embed_model,
            batch_size=args.embed_batch_size,
            max_chars=args.embed_max_chars,
            actors=args.embed_actors,
            resume=resume,
            limit_rows=limit_rows,
        )
    else:
        encoder = SentenceTransformerEncoder(
            args.embed_model,
            device=args.embed_device,
            batch_size=args.embed_batch_size,
        )
        summary = run_local_embed(
            stage1_dir,
            emb_dir,
            encoder=encoder,
            batch_size=args.embed_batch_size,
            max_chars=args.embed_max_chars,
            languages=langs,
            resume=resume,
            limit_rows=limit_rows,
        )
    print(_format_summary(summary))
    print(f"[stage3] 下一步：--stage 2 --only l3 --l3-emb-dir {emb_dir}")
    return summary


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
    if args.stage == "2":
        summary["stage2"] = run_stage2(args, langs)
    if args.stage == "3":
        summary["stage3"] = run_stage3(args, langs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
