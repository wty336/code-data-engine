from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import yaml

from src.common.async_llm import AsyncBatchLLMRunner, OpenAICompatibleBackend
from src.common.io import read_jsonl, save_parquet, write_jsonl
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, run_cleaning_funnel
from src.curation.decontamination import (
    DecontamConfig,
    load_evalplus_benchmarks,
    run_dual_decontamination,
)
from src.curation.dedup import (
    DedupConfig,
    SentenceTransformerEncoder,
    run_three_stage_dedup,
)
from src.curation.loader import load_or_cache_raw_samples, sample_dirty_baseline
from src.curation.quality_classifier import (
    TEACHER_SYSTEM_PROMPT,
    ClassifierConfig,
    parse_teacher_score,
    stratified_sample_by_source,
    train_and_filter_quality,
)
from src.curation.report_writer import write_all_stage1_reports


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Run Stage 1 Code Corpus Curation Pipeline")
    parser.add_argument("--config", type=Path, default=Path("configs/curation.yaml"))
    parser.add_argument("--work-dir", type=Path, default=None, help="Override work_dir from config (useful for smoke runs)")
    parser.add_argument("--report-dir", type=Path, default=None, help="Override report_dir from config (useful for smoke runs)")
    parser.add_argument("--limit-per-source", type=int, default=None)
    parser.add_argument("--force-reload", action="store_true")
    parser.add_argument("--offline-fixture", type=Path, default=None)
    parser.add_argument("--min-kept", type=int, default=None, help="Override hard minimum output assertion")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    work_dir = args.work_dir if args.work_dir is not None else Path(cfg["work_dir"])
    report_dir = args.report_dir if args.report_dir is not None else Path(cfg["report_dir"])
    timer = StageTimer()

    sources = cfg["sources"]
    if args.limit_per_source is not None:
        sources = [{**s, "sample_size": min(int(s["sample_size"]), args.limit_per_source)} for s in sources]

    raw_path = work_dir / "raw_dirty_pool.parquet"
    print(f"[Stage 1/5] Loading sources into {raw_path} ...", flush=True)
    with timer.track("1_load_sources"):
        raw_samples = load_or_cache_raw_samples(
            sources,
            raw_path,
            seed=seed,
            force_reload=args.force_reload,
            offline_fixture=args.offline_fixture,
        )
    print(f"[Stage 1/5] Loaded {len(raw_samples)} raw samples ({timer.records['1_load_sources']['elapsed_sec']}s)", flush=True)

    raw_python_path = work_dir / "raw_python_dirty_pool.parquet"
    print("[Stage 2/5] Running code-specific AST cleaning funnel ...", flush=True)
    with timer.track("2_cleaning_funnel"):
        token_counter = TokenCounter(None if args.offline_fixture else cfg["tokenizer_name"])
        clean_res = run_cleaning_funnel(raw_samples, CleaningConfig(**cfg["cleaning"]), token_counter, seed=seed)
        python_dirty_dicts = [s.model_dump() for s in clean_res.python_dirty_pool]
        save_parquet(raw_python_path, python_dirty_dicts)
        # Sample Exp 1 / Exp 1' strictly from pure-Python dirty pool to isolate quality curation from language filtering
        write_jsonl(work_dir / "exp1_raw_dirty_8k.jsonl", sample_dirty_baseline(python_dirty_dicts, int(cfg["exp1_raw_baseline_size"]), seed=seed))
        write_jsonl(
            work_dir / "exp1_prime_raw_dirty_2k.jsonl",
            sample_dirty_baseline(python_dirty_dicts, int(cfg["exp1_prime_raw_baseline_size"]), seed=seed),
        )
        write_jsonl(work_dir / "dropped_audit_samples.jsonl", clean_res.dropped_audit)
    print(
        f"[Stage 2/5] Python dirty pool: {len(clean_res.python_dirty_pool)}, cleaned kept: {len(clean_res.kept)} "
        f"({timer.records['2_cleaning_funnel']['elapsed_sec']}s)",
        flush=True,
    )

    print("[Stage 3/5] Running 3-stage dedup (L1 exact / L2 structural MinHash / L3 semantic) ...", flush=True)
    with timer.track("3_three_stage_dedup"):
        encoder = SentenceTransformerEncoder(cfg["embedding_model"])
        dedup_res = run_three_stage_dedup(
            clean_res.kept,
            DedupConfig(**cfg["dedup"]),
            encoder=encoder,
            embedding_cache_path=work_dir / "embeddings.npz",
        )
    print(
        f"[Stage 3/5] Dedup kept: {len(dedup_res.kept)} (L1:-{dedup_res.stats.get('l1_exact_dropped', 0)}, "
        f"L2:-{dedup_res.stats.get('l2_minhash_dropped', 0)}, L3:-{dedup_res.stats.get('l3_semantic_dropped', 0)}) "
        f"({timer.records['3_three_stage_dedup']['elapsed_sec']}s)",
        flush=True,
    )

    print("[Stage 4/5] Running teacher quality scoring and leak-free OOF classifier ...", flush=True)
    with timer.track("4_distill_classifier"):
        clf_cfg = cfg["classifier"]
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Please set LLM_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY for teacher quality labeling.")
        api_base_url = os.getenv("LLM_API_BASE_URL") or os.getenv("OPENAI_BASE_URL") or clf_cfg["api_base_url"]
        api_model = os.getenv("LLM_API_MODEL") or clf_cfg["api_model"]
        teacher_pool = stratified_sample_by_source(dedup_res.kept, int(clf_cfg["teacher_sample_size"]), seed=seed)
        teacher_items = [{"id": s.id, "user_prompt": f"Instruction:\n{s.instruction[:1200]}\n\nCode:\n{s.extracted_code[:1800]}"} for s in teacher_pool]
        teacher_out = work_dir / "teacher_quality_labels.jsonl"
        backend = OpenAICompatibleBackend(api_key=api_key, base_url=api_base_url, model=api_model)
        runner = AsyncBatchLLMRunner(
            backend=backend,
            concurrency=int(clf_cfg["concurrency"]),
            max_budget_rmb=float(clf_cfg["max_budget_rmb"]),
        )
        llm_stats = asyncio.run(
            runner.run_batch(teacher_items, output_path=teacher_out, system_prompt=TEACHER_SYSTEM_PROMPT, id_key="id", show_progress=True)
        )
        print(f"[Stage 4/5] Teacher LLM stats: {llm_stats}", flush=True)

        teacher_scores = {str(r["id"]): sc for r in read_jsonl(teacher_out) if (sc := parse_teacher_score(r.get("raw_output"))) is not None}
        clf_res = train_and_filter_quality(
            dedup_res.kept,
            dedup_res.embeddings,
            teacher_scores,
            ClassifierConfig(float(clf_cfg["min_predicted_score"]), float(clf_cfg["drop_bottom_quantile"]), int(clf_cfg["cv_folds"])),
        )
    print(
        f"[Stage 4/5] Classifier kept: {len(clf_res.kept)}, CV Spearman={clf_res.cv_metrics['spearman']}, "
        f"MAE={clf_res.cv_metrics['mae']}, F1={clf_res.cv_metrics['binary_f1']} "
        f"({timer.records['4_distill_classifier']['elapsed_sec']}s)",
        flush=True,
    )

    print("[Stage 5/5] Running dual-mode EvalPlus (HumanEval+ / MBPP+) decontamination ...", flush=True)
    with timer.track("5_evalplus_decontam"):
        benchmarks = load_evalplus_benchmarks()
        decontam_res = run_dual_decontamination(
            clf_res.kept,
            benchmarks,
            DecontamConfig(**cfg["decontamination"]),
            encoder=encoder,
            sample_embeddings=dedup_res.embeddings,
        )
    print(
        f"[Stage 5/5] Decontam kept: {len(decontam_res.kept)}, contaminated: {decontam_res.stats['total_contaminated']} "
        f"({timer.records['5_evalplus_decontam']['elapsed_sec']}s)",
        flush=True,
    )

    min_kept = args.min_kept if args.min_kept is not None else int(cfg.get("min_kept_after_curation", 0))
    if args.limit_per_source is None and args.offline_fixture is None and len(decontam_res.kept) < min_kept:
        raise RuntimeError(f"Output volume assertion failed: kept {len(decontam_res.kept)} < min_kept {min_kept}")

    clean_path = work_dir / "real_clean_pool.parquet"
    save_parquet(clean_path, [s.model_dump() for s in decontam_res.kept])
    report_paths = write_all_stage1_reports(report_dir, clean_res, dedup_res, clf_res, decontam_res, runtime_records=timer.records)
    write_manifest(
        work_dir / "stage1_manifest.json",
        stage="stage1_curation",
        config=cfg,
        outputs={"raw_dirty_pool": raw_path, "raw_python_dirty_pool": raw_python_path, "real_clean_pool": clean_path, **report_paths},
        metrics={"dedup": dedup_res.stats, "classifier": clf_res.cv_metrics, "decontam": decontam_res.stats, "runtime": timer.records},
    )
    print(f"Done! Kept {len(decontam_res.kept)} clean & decontaminated samples -> {clean_path}")


if __name__ == "__main__":
    main()
