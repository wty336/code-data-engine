"""V2 大规模数据引擎的分阶段驱动：Stage 0/1 摄入与清洗、Stage 2 去重、Stage 3 向量与质量。

这是云端验收用的最小可用入口（烟雾、`kill -9` 续跑）。完整的
`run_scale_pipeline.py` 属于 M4；本脚本刻意只覆盖到 Stage 3 为止。

典型用法::

    # 冒烟：每语言 1 片、每片最多 5000 行，2 个 task 并行
    python scripts/run_scale_stage.py --smoke 5000 --tasks 2 --workers 2

    # 云端全量 Stage 0（从 HF 拉 60 片）
    python scripts/run_scale_stage.py --stage 0 --hf --shards-per-lang 24,20,16

    # 云端 Stage 1（16 task / 16 worker）
    python scripts/run_scale_stage.py --stage 1 --tasks 16 --workers 16

    # kill -9 之后续跑（默认就带 --resume）
    python scripts/run_scale_stage.py --stage 1 --tasks 16 --workers 16

    # Stage 3A：为 L3 与质量分类器算 embedding（输入是 M2 的 L2 幸存池，按语言建目录）
    python scripts/run_scale_stage.py --stage 3 --langs python \
      --stage1-dir data/scale/dedup/l2/python --emb-dir data/scale/dedup/emb/python \
      --embed-device cuda

    # Stage 3B：教师抽样打分 → OOF 蒸馏与全量打分 → 阈值回写（按依赖顺序执行）
    python scripts/run_scale_stage.py --stage 3 --only teacher --teacher-budget 25
    python scripts/run_scale_stage.py --stage 3 --only score
    python scripts/run_scale_stage.py --stage 3 --only apply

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
from src.scale.ray_embed_score import DEFAULT_BATCH_SIZE as DEFAULT_EMBED_BATCH_SIZE
from src.scale.ray_embed_score import DEFAULT_MAX_CHARS as DEFAULT_EMBED_MAX_CHARS
from src.scale.ray_embed_score import DEFAULT_MODEL_NAME as DEFAULT_EMBED_MODEL
from src.scale.ray_embed_score import (
    SentenceTransformerEncoder,
    apply_quality_scores,
    calibrate_language_thresholds,
    double_score_agreement,
    load_quality_scores,
    load_scored_quality,
    load_teacher_scores,
    plan_shard_units,
    run_local_embed,
    run_ray_embed,
    save_quality_scores,
    score_pool,
    score_teacher_pool,
    stream_teacher_sample,
    summarise_scores,
    train_quality_model_from_pool,
)
from src.scale.schemas import StageInput
from src.scale.semdedup_faiss import (
    DEFAULT_CLUSTERS,
    DEFAULT_THRESHOLD,
    load_embedding_langs,
    load_embeddings,
    restrict_to_kept,
    semdedup,
    write_kept_documents,
)
from src.scale.sharded_io import (
    SHARD_TARGET_BYTES,
    SHARD_TARGET_ROWS,
    atomic_write_text,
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
DEFAULT_STAGE1_DIR = Path("data/scale/stage1")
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
        choices=["0", "1", "2", "3", "4", "all"],
        default="all",
        help="执行哪个阶段（all = 0 + 1，不含 2/3/4）",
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
        default=None,
        help=(
            "只跑这些步骤。Stage 2：l1,l2,l3（l3 需 --l3-emb-dir）；"
            "Stage 3：embed,teacher,score,apply；"
            "Stage 4：finalize,pack,bench,seeds,report。"
            "缺省 Stage2=l1,l2、Stage3=embed、Stage4=finalize,pack"
        ),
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
    parser.add_argument(
        "--l3-quality-dir",
        type=Path,
        help=(
            "3B 的 scored/ 目录：L3 只在该目录保留的 doc_id 上聚类，并把 quality_score "
            "注入去重（优先保留高分文档）。不传则沿用 embedding 里的 NaN 质量分"
        ),
    )
    parser.add_argument(
        "--l3-kept-out",
        type=Path,
        help=(
            "L3 保留集出口：写 kept_ids.jsonl（doc_id/lang/cluster_id）与 summary sidecar。"
            "给目录或无后缀路径则自动拼 kept_ids.jsonl；不给该参数则只出计数"
        ),
    )
    parser.add_argument("--semdedup-clusters", type=int, default=DEFAULT_CLUSTERS)
    parser.add_argument("--semdedup-threshold", type=float, default=DEFAULT_THRESHOLD)
    # ---- Stage 3（嵌入，供 L3 与质量分类器使用）----
    parser.add_argument(
        "--emb-dir",
        type=Path,
        help=(
            "Stage 3A 输出目录；缺省 <dedup-dir>/emb。输入可以是扁平目录、"
            "datatrove part 目录或语言目录，输出一律扁平 + 全局连续索引"
        ),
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
    # ---- Stage 3B（教师打分 / OOF 蒸馏 / 质量回写）----
    parser.add_argument(
        "--l2-dir",
        type=Path,
        help="3B 的语料根目录；缺省 <dedup-dir>/l2（其下按语言分子目录）",
    )
    parser.add_argument(
        "--scored-dir",
        type=Path,
        help="3B apply 的输出根目录；缺省 <dedup-dir>/scored（其下按语言分子目录）",
    )
    parser.add_argument(
        "--teacher-scores",
        type=Path,
        help="教师打分 JSONL；缺省 <dedup-dir>/teacher/scores.jsonl（teacher 写、score 读）",
    )
    parser.add_argument(
        "--teacher-model",
        default=None,
        help="教师模型；缺省取 LLM_API_MODEL 或 deepseek-chat",
    )
    parser.add_argument(
        "--teacher-double-model",
        default=None,
        help=(
            "D5 双打分的第二个模型（建议换家族）；给了才会做 100 条 κ 抽检。"
            "跨厂商时配 --teacher-double-base-url 与 DOUBLE_LLM_API_KEY"
        ),
    )
    parser.add_argument(
        "--teacher-double-base-url",
        default=None,
        help="双打分第二模型的 API base URL；缺省读 DOUBLE_LLM_API_BASE_URL，再退回主模型地址",
    )
    parser.add_argument(
        "--teacher-sample",
        default=None,
        help="每语言抽样数，逗号分隔、与 --langs 对齐（缺省 1200,600,600）",
    )
    parser.add_argument(
        "--teacher-budget", type=float, default=25.0, help="教师打分预算上限（RMB，熔断）"
    )
    parser.add_argument("--teacher-concurrency", type=int, default=8)
    parser.add_argument(
        "--teacher-double", type=int, default=100, help="双打分抽检条数（D5）"
    )
    parser.add_argument(
        "--quality-scores-out",
        type=Path,
        help="3B score 的分数文件；缺省 <dedup-dir>/quality_scores.json",
    )
    parser.add_argument(
        "--quality-oof-out",
        type=Path,
        help="3B OOF 报告；缺省 <dedup-dir>/quality_oof.json",
    )
    parser.add_argument("--quality-folds", type=int, default=5)
    parser.add_argument(
        "--quality-bottom-quantile",
        type=float,
        default=0.25,
        help="按语言淘汰底部该分位（apply 时生效）",
    )
    parser.add_argument(
        "--quality-floor",
        type=float,
        default=2.2,
        help="分语言阈值的硬底线（注意：它会**抬高**门槛，分数整体偏低的语言可能被清空）",
    )
    parser.add_argument(
        "--quality-min-retention",
        type=float,
        default=0.5,
        help="某语言留存率低于该值时告警（0.5 = 50%%）；仅告警不改变行为",
    )
    parser.add_argument(
        "--quality-high-score",
        type=float,
        default=4.0,
        help="F1 的「高质」正类阈值（固定值，保证分语言可比）",
    )
    parser.add_argument("--stage1-dir", type=Path, default=DEFAULT_STAGE1_DIR)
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
    # ---- Stage 4（打包 + 种子 + 报告）----
    parser.add_argument(
        "--final-root",
        type=Path,
        help="Stage 4 的最终清单输出根目录（缺省 <dedup-dir>/final）",
    )
    parser.add_argument(
        "--packed-dir",
        type=Path,
        default=Path("data/scale/packed"),
        help="Stage 4A 的 mmap 分片输出目录",
    )
    parser.add_argument(
        "--pack-tokenizer",
        default="Qwen/Qwen3-4B-Base",
        help="4A 的 tokenizer（必须与最终被训练的基座一致，见约束 C5）",
    )
    parser.add_argument("--pack-seq-len", type=int, default=4096)
    parser.add_argument("--pack-fim-rate", type=float, default=0.5)
    parser.add_argument(
        "--pack-language-mix",
        default="python=0.6,javascript=0.2,cpp=0.2",
        help="4A 语言配比，形如 python=0.6,javascript=0.2,cpp=0.2",
    )
    parser.add_argument("--pack-buckets", type=int, default=64)
    parser.add_argument("--pack-shard-tokens", type=int, default=20_000_000)
    parser.add_argument(
        "--pack-workers",
        type=int,
        default=1,
        help="4A tokenize 进程数（>1 时用 spawn，tokenizer 由子进程自行构建）",
    )
    parser.add_argument(
        "--pack-resume",
        action="store_true",
        help=(
            "4A 续跑：复用已有 pack_manifest.json。会先比对配置与 final/ 输入指纹，"
            "不一致直接报错（缺省 = 重新打包，与 sharded IO 的 --no-resume 无关）"
        ),
    )
    parser.add_argument(
        "--keep-work",
        action="store_true",
        help="保留 4A 的两级外存桶（默认成功后删除，云端全量约 20~30 GB）",
    )
    parser.add_argument(
        "--seed-quantile",
        type=float,
        default=0.8,
        help="4B 高分池分位点（禁止用绝对分 4.0，见约束 C4）",
    )
    parser.add_argument("--seed-target", type=int, default=20_000)
    parser.add_argument(
        "--seed-workers",
        type=int,
        default=1,
        help="4B 种子抽取 AST 解析并发进程数（M5 全量建议 12–16）",
    )
    parser.add_argument(
        "--seed-out",
        type=Path,
        default=Path("data/scale/exports/python_oss_seeds.parquet"),
    )
    parser.add_argument(
        "--ingest-manifest",
        type=Path,
        default=None,
        help="Stage 0 的 stage_manifest.json；给了它，报告 05 才会写真实输入规模",
    )
    parser.add_argument(
        "--release-json",
        type=Path,
        help="D6 ModelScope 发布元数据（填进报告 05；可不传）",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports_scale"),
        help="Stage 4 报告输出目录",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        help="stage_manifest.json 输出目录（缺省写到各 stage 目录）",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="预检有阻断项时仍然执行（不建议）；Stage 3 --only score 时强制重算分数",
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
def _parse_only(raw: str | None) -> list[str]:
    """Parse Stage 2's ``--only`` into an ordered, validated step list."""
    allowed = ("l1", "l2", "l3")
    if raw is None:
        return ["l1", "l2"]
    steps = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [step for step in steps if step not in allowed]
    if unknown:
        raise SystemExit(f"--only 里有未知步骤 {unknown}，可选 {list(allowed)}")
    return steps


#: Stage 3 允许的子步骤（按依赖顺序排列）。
STAGE3_STEPS = ("embed", "teacher", "score", "apply")


def _parse_stage3_only(raw: str | None) -> list[str]:
    """Parse Stage 3's ``--only``; default is embedding only (backwards compatible)."""
    if raw is None:
        return ["embed"]
    allowed = set(STAGE3_STEPS)
    steps = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [step for step in steps if step not in allowed]
    if unknown:
        raise SystemExit(f"--only 里有未知的 Stage 3 步骤 {unknown}，可选 {list(STAGE3_STEPS)}")
    if not steps:
        raise SystemExit("--only 不能为空")
    return steps


#: Stage 4 允许的子步骤（按依赖顺序排列）。
STAGE4_STEPS = ("finalize", "pack", "bench", "seeds", "report")


def _parse_stage4_only(raw: str | None) -> list[str]:
    """Parse Stage 4's ``--only``; default = finalize + pack (the two that produce data)."""
    if raw is None:
        return ["finalize", "pack"]
    allowed = set(STAGE4_STEPS)
    steps = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [step for step in steps if step not in allowed]
    if unknown:
        raise SystemExit(f"--only 里有未知的 Stage 4 步骤 {unknown}，可选 {list(STAGE4_STEPS)}")
    if not steps:
        raise SystemExit("--only 不能为空")
    return steps


def _parse_teacher_sample(raw: str | None, langs: list[str]) -> dict[str, int]:
    """Resolve ``--teacher-sample`` (e.g. ``1200,600,600``) to a per-language quota."""
    defaults = {"python": 1200, "javascript": 600, "cpp": 600}
    if raw is None:
        return {lang: defaults.get(lang, 600) for lang in langs}
    counts = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if len(counts) != len(langs):
        raise SystemExit(
            f"--teacher-sample 给了 {len(counts)} 个数，但 --langs 有 {len(langs)} 种语言"
        )
    if any(count < 0 for count in counts):
        raise SystemExit("--teacher-sample 不能为负数")
    return dict(zip(langs, counts, strict=True))


def _teacher_scores_path(args: argparse.Namespace) -> Path:
    """Default teacher JSONL: ``<dedup-dir>/teacher/scores.jsonl``."""
    return Path(args.teacher_scores) if args.teacher_scores else Path(args.dedup_dir) / "teacher" / "scores.jsonl"


def _quality_scores_path(args: argparse.Namespace) -> Path:
    return (
        Path(args.quality_scores_out)
        if args.quality_scores_out
        else Path(args.dedup_dir) / "quality_scores.json"
    )


def _quality_oof_path(args: argparse.Namespace) -> Path:
    return (
        Path(args.quality_oof_out)
        if args.quality_oof_out
        else Path(args.dedup_dir) / "quality_oof.json"
    )


def _l2_root(args: argparse.Namespace) -> Path:
    return Path(args.l2_dir) if args.l2_dir else Path(args.dedup_dir) / "l2"


def _emb_root(args: argparse.Namespace) -> Path:
    return Path(args.emb_dir) if args.emb_dir else Path(args.dedup_dir) / "emb"


def _scored_root(args: argparse.Namespace) -> Path:
    return Path(args.scored_dir) if args.scored_dir else Path(args.dedup_dir) / "scored"


def _final_root(args: argparse.Namespace) -> Path:
    return Path(args.final_root) if args.final_root else Path(args.dedup_dir) / "final"


def _resolve_l3_kept_path(path: Path | None) -> Path:
    """Resolve ``--l3-kept-out``: a directory (or suffix-less path) gets ``kept_ids.jsonl``.

    这样调用方既可以写 ``--l3-kept-out data/scale/dedup/l3/python``（按语言分目录，推荐），
    也可以精确指定 ``.../kept_ids.jsonl``。后缀是唯一的判据：目录路径不带扩展名，
    而 ``.jsonl`` 一眼就能看出是文件，不需要额外开关。
    """
    if path is None:  # pragma: no cover - 调用方已保证非空
        raise ValueError("l3_kept_out 不能为空")
    path = Path(path)
    if path.is_dir() or path.suffix == "":
        return path / "kept_ids.jsonl"
    return path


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
        if args.l3_quality_dir is not None:
            # 3A 写的向量质量分是 NaN、且包含 3B 已淘汰的文档。不接这一步，L3 会在
            # 未裁剪的池子上聚类，并按原始行序而不是质量分选择簇内代表样本。
            scored = load_scored_quality(args.l3_quality_dir)
            before = len(doc_ids)
            doc_ids, vectors, quality = restrict_to_kept(doc_ids, vectors, scored)
            print(
                f"[stage2] L3 按 3B 质量分过滤 ← {args.l3_quality_dir}："
                f"{before} → {len(doc_ids)}（淘汰 {before - len(doc_ids)}，"
                f"其中 {len(quality)} 条带质量分）"
            )
        if vectors.shape[0] == 0:
            raise SystemExit(
                f"{args.l3_emb_dir} 下没有可用 embedding"
                + (
                    "（或与 --l3-quality-dir 的保留集没有交集：检查是否跑了同一语言）"
                    if args.l3_quality_dir is not None
                    else ""
                )
            )
        # 只有要写保留集时才收集 doc_id / 簇号：2.24 M 条的字符串列表 + dict 约 200 MB，
        # 不写出口时没有理由付这份内存。
        collect_ids = args.l3_kept_out is not None
        l3 = semdedup(
            vectors,
            doc_ids,
            clusters=args.semdedup_clusters,
            threshold=args.semdedup_threshold,
            quality=quality or None,
            collect_ids=collect_ids,
        )
        summary["l3"] = l3.summary()
        if collect_ids:
            target = _resolve_l3_kept_path(args.l3_kept_out)
            lang_of = load_embedding_langs(Path(args.l3_emb_dir))
            write_kept_documents(
                target,
                kept_ids=l3.kept_ids,
                cluster_of=l3.cluster_of,
                lang_of=lang_of,
                summary=l3.summary(),
            )
            summary["l3"]["kept_out"] = str(target)
            print(f"[stage2] L3 kept → {target}（{len(l3.kept_ids)} 条）")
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


def _build_embedder(args: argparse.Namespace) -> SentenceTransformerEncoder | None:
    """Create the local encoder once when needed (Ray builds actors on workers)."""
    if args.embed_ray:
        return None
    return SentenceTransformerEncoder(
        args.embed_model,
        device=args.embed_device,
        batch_size=args.embed_batch_size,
    )


def _embed_directory(
    args: argparse.Namespace,
    *,
    stage1_dir: Path,
    emb_dir: Path,
    langs: list[str],
    resume: bool,
    encoder: SentenceTransformerEncoder | None,
) -> dict[str, Any]:
    """Run Stage 3A for one ``(input_dir, output_dir)`` pair."""
    if args.embed_ray:
        return run_ray_embed(
            stage1_dir,
            emb_dir,
            model_name=args.embed_model,
            batch_size=args.embed_batch_size,
            max_chars=args.embed_max_chars,
            actors=args.embed_actors,
            languages=langs,
            resume=resume,
            limit_rows=args.embed_limit_rows,
        )
    assert encoder is not None
    return run_local_embed(
        stage1_dir,
        emb_dir,
        encoder=encoder,
        batch_size=args.embed_batch_size,
        max_chars=args.embed_max_chars,
        languages=langs,
        resume=resume,
        limit_rows=args.embed_limit_rows,
    )


def _run_stage3_embed(
    args: argparse.Namespace,
    langs: list[str],
    *,
    per_language: bool = False,
) -> dict[str, Any]:
    """Stage 3A：把 L2 幸存分片编码成 embedding 分片（供 L3 与 3B 打分）。

    单独跑 ``--only embed`` 时按 ``--stage1-dir → --emb-dir`` 单目录处理（与 M3 执行计划
    步骤 1 的逐语言循环一致）；与 ``teacher/score/apply`` 同命令联跑（``per_language=True``）
    时则按 ``_l2_root/<lang> → _emb_root/<lang>`` 分别写入，保证下游 ``score`` 直接能接上。
    """
    limit_rows = args.embed_limit_rows
    resume = not args.no_resume
    if limit_rows is not None and resume:
        # 冒烟用的行数上限会把「只编码了前 N 条」的分片写成已完成；显式关掉续跑。
        print("[stage3] --embed-limit-rows 已给出，自动关闭续跑（冒烟语义）")
        resume = False

    if not per_language:
        stage1_dir = Path(args.stage1_dir)
        emb_dir = Path(args.emb_dir) if args.emb_dir is not None else Path(args.dedup_dir) / "emb"
        # 先确认输入存在再加载模型：sentence-transformers 首次会下 ~130 MB 权重，
        # 为一条「目录是空的」错误付这个代价毫无必要。注意 L2 的产物是
        # l2/<lang>/part-XXXXX/ 嵌套结构，不能用顶层 .done 判断。
        if not plan_shard_units(stage1_dir):
            raise SystemExit(
                f"{stage1_dir} 下没有已提交分片；Stage 3A 的输入是 M2 的 L2 幸存池，"
                "例如 --stage1-dir data/scale/dedup/l2/python（或其上层 l2/）"
            )
        encoder = _build_embedder(args)
        summary = _embed_directory(
            args,
            stage1_dir=stage1_dir,
            emb_dir=emb_dir,
            langs=langs,
            resume=resume,
            encoder=encoder,
        )
        print(_format_summary(summary))
        print("[stage3:embed] 下一步：--stage 3 --only score")
        return summary

    if Path(args.stage1_dir) != DEFAULT_STAGE1_DIR:
        raise SystemExit(
            "Stage 3 多步联跑（--only 含 embed 且含 teacher/score/apply）按语言根目录 "
            "--l2-dir/<lang> → --emb-dir/<lang> 组织，不能同时用单目录的 --stage1-dir；"
            "请改传 --l2-dir（或拆成单步 --only embed）"
        )
    l2_root = _l2_root(args)
    emb_root = _emb_root(args)
    lang_inputs = [
        (lang, l2_root / lang, emb_root / lang)
        for lang in langs
        if plan_shard_units(l2_root / lang)
    ]
    if not lang_inputs:
        raise SystemExit(
            f"{l2_root} 下没有按语言的已提交分片（例如 {l2_root}/{langs[0]}）"
        )
    encoder = _build_embedder(args)
    by_lang: dict[str, Any] = {}
    for lang, corpus_dir, out_dir in lang_inputs:
        summary = _embed_directory(
            args,
            stage1_dir=corpus_dir,
            emb_dir=out_dir,
            langs=[lang],
            resume=resume,
            encoder=encoder,
        )
        by_lang[lang] = summary
        print(_format_summary({**summary, "stage": f"stage3a_embed_{lang}"}))
    return {"stage": "stage3a_embed", "emb_root": str(emb_root), "by_lang": by_lang}


def _teacher_backend(
    model: str,
    *,
    double: bool = False,
    base_url_override: str | None = None,
) -> Any:
    """Build an OpenAI-compatible backend from env (``double=True`` allows a second provider)."""
    import os

    from src.common.async_llm import OpenAICompatibleBackend

    primary_key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("OPENAI_API_KEY", "")
    )
    api_key = (os.getenv("DOUBLE_LLM_API_KEY") or primary_key) if double else primary_key
    if not api_key:
        hint = "DOUBLE_LLM_API_KEY / " if double else ""
        raise SystemExit(
            f"teacher 需要 API key：设置 {hint}LLM_API_KEY / DEEPSEEK_API_KEY / OPENAI_API_KEY"
        )
    primary_url = (
        os.getenv("LLM_API_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://api.deepseek.com"
    )
    base_url = (
        (base_url_override or os.getenv("DOUBLE_LLM_API_BASE_URL") or primary_url)
        if double
        else (base_url_override or primary_url)
    )
    return OpenAICompatibleBackend(api_key=api_key, base_url=base_url, model=model)


def _run_teacher_scoring(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """3B 抽样 + 教师打分（按 doc_id 断点续跑）+ 可选 D5 双打分。

    抽样走 `stream_teacher_sample`（两遍流式）：M2 的 `l2/<lang>/part-XXXXX` 嵌套布局
    下 `iter_shard_rows` 会返回空，而一次读 224 万条正文再抽 2,400 条会白吃 3.8 GB。
    """
    import os

    sample = _parse_teacher_sample(args.teacher_sample, langs)
    l2_root = _l2_root(args)
    rows = stream_teacher_sample(l2_root, per_lang=sample)
    if not rows:
        raise SystemExit(f"{l2_root} 下没有可抽样的分片（先跑 --stage 2 --only l2）")
    path = _teacher_scores_path(args)
    model = args.teacher_model or os.getenv("LLM_API_MODEL") or "deepseek-chat"
    print(f"[stage3:teacher] 抽样 {len(rows)} 条 {sample} ← {l2_root}（模型 {model}）")
    stats = score_teacher_pool(
        rows,
        backend=_teacher_backend(model),
        output_path=path,
        concurrency=args.teacher_concurrency,
        max_budget_rmb=args.teacher_budget,
        show_progress=True,
    )
    stats.update({"model": model, "scores_path": str(path)})

    if args.teacher_double_model and args.teacher_double > 0:
        double_path = path.with_name(path.stem + "_double.jsonl")
        subset = rows[: args.teacher_double]
        primary_spent = float(stats.get("estimated_rmb") or 0.0)
        remaining_budget = max(0.0, args.teacher_budget - primary_spent)
        print(
            f"[stage3:teacher] D5 双打分 {len(subset)} 条（{args.teacher_double_model}，"
            f"剩余预算 ¥{remaining_budget:.2f}）"
        )
        score_teacher_pool(
            subset,
            backend=_teacher_backend(
                args.teacher_double_model,
                double=True,
                base_url_override=args.teacher_double_base_url,
            ),
            output_path=double_path,
            concurrency=args.teacher_concurrency,
            max_budget_rmb=remaining_budget,
            show_progress=True,
        )
        stats["double_model"] = args.teacher_double_model
        stats["double_score"] = double_score_agreement(
            load_teacher_scores(path), load_teacher_scores(double_path)
        )
    print(_format_summary({"stage": "stage3_teacher", **stats}))
    if stats.get("double_score"):
        print(f"  double_score   = {json.dumps(stats['double_score'], ensure_ascii=False)}")
    return stats


def _run_quality_score(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """3B OOF 蒸馏 + 全量打分 → ``quality_scores.json`` + ``quality_oof.json``。"""
    labels = load_teacher_scores(_teacher_scores_path(args))
    if not labels:
        raise SystemExit(
            f"{_teacher_scores_path(args)} 里没有可解析的分数；先跑 --only teacher"
        )
    scores_path = _quality_scores_path(args)
    if scores_path.is_file() and not args.force:
        print(f"[stage3:score] {scores_path} 已存在（--force 可重算），跳过打分")
        return {"skipped": True, "scores_path": str(scores_path)}

    corpus_root = _l2_root(args)
    emb_root = _emb_root(args)
    result = train_quality_model_from_pool(
        corpus_root,
        emb_root,
        labels,
        langs=langs,
        folds=args.quality_folds,
        high_score=args.quality_high_score,
    )
    oof_path = _quality_oof_path(args)
    atomic_write_text(
        oof_path,
        json.dumps(result.summary(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    print(f"[stage3:score] OOF → {oof_path}（{result.summary()['n_labelled']} 条标签）")

    scores = score_pool(corpus_root, emb_root, result.model, langs=langs)
    if not scores.scores:
        raise SystemExit(
            f"没有可打分的文档：检查 {emb_root}/<lang>/ 与 {corpus_root}/<lang>/ 是否存在"
        )
    save_quality_scores(scores_path, scores)
    summary = {
        "stage": "stage3b_score",
        "scores_path": str(scores_path),
        "oof_path": str(oof_path),
        "n_scored": len(scores.scores),
        "n_labelled": sum(result.labelled_by_lang.values()),
        "labelled_by_lang": result.labelled_by_lang,
        "per_lang_oof": result.oof.per_lang,
        "score_quantiles": summarise_scores(scores.by_lang),
    }
    print(_format_summary(summary))
    return summary


def _run_quality_apply(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """3B 阈值校准 + 逐语言回写 ``scored/<lang>/``（供 L3 的 --l3-quality-dir 消费）。"""
    scores = load_quality_scores(_quality_scores_path(args))
    thresholds = calibrate_language_thresholds(
        scores.by_lang,
        bottom_quantile=args.quality_bottom_quantile,
        floor=args.quality_floor,
    )
    out_root = _scored_root(args)
    summary: dict[str, Any] = {
        "stage": "stage3b_apply",
        "thresholds": thresholds,
        "scored_root": str(out_root),
        "by_lang": {},
    }
    for lang in langs:
        corpus = _l2_root(args) / lang
        if not corpus.is_dir():
            print(f"[stage3:apply] 跳过 {lang}：{corpus} 不存在")
            continue
        summary["by_lang"][lang] = apply_quality_scores(
            corpus,
            out_root / lang,
            scores=scores.scores,
            thresholds=thresholds,
            show_progress=True,
            min_retention=args.quality_min_retention,
        )
    print(_format_summary(summary))
    print(f"  thresholds      = {json.dumps(thresholds, ensure_ascii=False)}")
    for lang, block in summary["by_lang"].items():
        if block.get("retention_by_lang"):
            print(
                f"  retention[{lang}] = "
                + json.dumps(block["retention_by_lang"], ensure_ascii=False)
            )
        for warning in block.get("warnings", []):
            print(f"  WARNING: {warning}")
    print(f"[stage3:apply] 下一步：--stage 2 --only l3 --l3-quality-dir {out_root}/<lang>")
    return summary


def run_stage3(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """Stage 3 编排：embed → teacher → score → apply（按 ``--only`` 选步）。

    顺序由依赖决定，不按 ``--only`` 的书写顺序：没有向量就不能打分，没有标签就不能蒸馏，
    没有分数就不能回写。
    """
    steps = _parse_stage3_only(args.only)
    summary: dict[str, Any] = {"steps": steps, "langs": langs}
    if "embed" in steps:
        per_language = any(step in steps for step in ("teacher", "score", "apply"))
        summary["embed"] = _run_stage3_embed(args, langs, per_language=per_language)
    if "teacher" in steps:
        summary["teacher"] = _run_teacher_scoring(args, langs)
    if "score" in steps:
        summary["score"] = _run_quality_score(args, langs)
    if "apply" in steps:
        summary["apply"] = _run_quality_apply(args, langs)
    return summary


# --------------------------------------------------------------------------- #
# Stage 4：打包 + 吞吐 + 种子 + 报告（M4）
# --------------------------------------------------------------------------- #
def run_stage4(args: argparse.Namespace, langs: list[str]) -> dict[str, Any]:
    """Stage 4 编排：finalize → pack → bench → seeds → report。

    每一步都消费上一步的**落盘产物**而不是内存对象 —— 这样任何一步重跑都不必重算前序，
    也让"续跑"与"分机器执行"（CPU 打包、GPU 训练机压测）成为可能。
    """
    steps = _parse_stage4_only(args.only)
    final_root = _final_root(args)
    summary: dict[str, Any] = {
        "stage": "stage4",
        "steps": steps,
        "final_root": str(final_root),
        "packed_dir": str(args.packed_dir),
    }

    if "finalize" in steps:
        from src.scale.final_corpus import build_final_manifest

        # 从 --dedup-dir 推导 l3/decontam，而不是从 final_root 的父目录猜：用户可以把
        # --final-root 指到别处（例如数据集发布目录），那时父目录里并没有 l3/。
        dedup_dir = Path(args.dedup_dir)
        result = build_final_manifest(
            dedup_dir / "l3", dedup_dir / "decontam", final_root, langs
        )
        payload = result.as_dict()
        summary["finalize"] = {
            "final": result.total,
            "by_lang": {lang: stats.final for lang, stats in result.langs.items()},
            "manifest": str(result.manifest_path),
            "totals": payload["totals"],
        }
        print(_format_summary({"stage": "stage4:finalize", **summary["finalize"]}))

    if "pack" in steps:
        from src.scale.mmap_packer import PackerConfig, parse_language_mix, run_pack

        config = PackerConfig(
            seq_len=args.pack_seq_len,
            fim_rate=args.pack_fim_rate,
            language_mix=parse_language_mix(args.pack_language_mix),
            buckets=args.pack_buckets,
            shard_tokens=args.pack_shard_tokens,
            workers=args.pack_workers,
        )
        result = run_pack(
            final_root=final_root,
            scored_root=_scored_root(args),
            out_dir=args.packed_dir,
            langs=langs,
            config=config,
            tokenizer_name=args.pack_tokenizer,
            resume=args.pack_resume,
            keep_work=args.keep_work,
            progress=print,
        )
        summary["pack"] = {
            "seqs": result.stats.seqs,
            "tokens": result.stats.tokens,
            "shards": len(result.shards),
            "manifest": str(result.manifest_path),
            "tokens_by_lang": result.stats.tokens_by_lang,
            "elapsed_sec": round(result.elapsed_sec, 3),
        }
        print(_format_summary({"stage": "stage4:pack", **summary["pack"]}))

    if "bench" in steps:
        import subprocess
        import sys

        out = Path(args.reports_dir) / "04_mmap_loader.json"
        # 用子进程而不是 import：`scripts/` 不是包，且压测需要在**独立进程**里起
        # DataLoader（同一进程里先跑过打包会让 RSS 高水位污染读数）。
        completed = subprocess.run(
            [
                sys.executable,
                str(_REPO_ROOT / "scripts" / "bench_mmap_loader.py"),
                "--packed-dir", str(args.packed_dir),
                "--out", str(out),
            ],
            cwd=str(_REPO_ROOT),
            check=False,
        )
        if completed.returncode != 0:
            raise SystemExit(f"bench_mmap_loader 退出码 {completed.returncode}")
        summary["bench"] = {"out": str(out)}

    if "seeds" in steps:
        if "python" not in langs:
            # D4 规定只有 Python 做 AST 出口；缺 Python 时跳过而不是报错，方便端到端冒烟。
            print("[stage4:seeds] --langs 不含 python，跳过种子导出（Stage 4B 只导 Python）")
            summary["seeds"] = {"skipped": True, "reason": "no_python_in_langs"}
        else:
            from src.scale.seed_exporter import SeedConfig, export_seeds

            config = SeedConfig(
                quantile=args.seed_quantile,
                target=args.seed_target,
                workers=args.seed_workers,
            )
            result = export_seeds(
                final_root=final_root,
                scored_root=_scored_root(args),
                out_path=args.seed_out,
                lang="python",
                config=config,
                progress=print,
            )
            summary["seeds"] = {
                "rows": result.rows,
                "threshold": result.threshold,
                "clusters_covered": result.clusters_covered,
                "clusters": result.clusters,
                "out": str(result.out_path),
                "manifest": str(result.manifest_path),
            }
        print(_format_summary({"stage": "stage4:seeds", **summary["seeds"]}))

    if "report" in steps:
        from src.scale.report_writer import write_reports

        paths = write_reports(
            out_dir=Path(args.reports_dir),
            pack_manifest=Path(args.packed_dir) / "pack_manifest.json",
            bench_json=Path(args.reports_dir) / "04_mmap_loader.json",
            seed_manifest=args.seed_out.with_name("seed_manifest.json"),
            final_manifest=final_root / "final_manifest.json",
            release_json=args.release_json,
            ingest_manifest=args.ingest_manifest,
        )
        summary["report"] = {key: str(value) for key, value in paths.items()}
        print(_format_summary({"stage": "stage4:report", **summary["report"]}))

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
        "rows_encoded",
        "rows_kept",
        "rows_dropped",
        "retention",
        "shards_written",
        "shards_committed",
        "shards_skipped",
        "shards_failed",
        "parts",
        "rows_on_disk",
        "output_rows",
        "scored",
        "processed",
        "skipped",
        "failed",
        "estimated_rmb",
        "n_scored",
        "n_labelled",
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
    if args.stage == "4":
        summary["stage4"] = run_stage4(args, langs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
