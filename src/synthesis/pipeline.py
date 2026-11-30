from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.common.async_llm import (
    AsyncBatchLLMRunner,
    LLMBackend,
    OpenAICompatibleBackend,
)
from src.common.io import (
    load_completed_ids,
    load_embeddings_npz,
    read_jsonl,
    write_jsonl,
)
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.schemas import SynthesisRecord
from src.curation.decontamination import BenchmarkProblem, load_evalplus_benchmarks
from src.curation.dedup import (
    SentenceTransformerEncoder,
    TextEncoder,
)
from src.synthesis.ast_auditor import audit_synthesis_code
from src.synthesis.generator import (
    BLIND_SOLUTION_SYSTEM_PROMPT,
    PROBLEM_TEST_SYSTEM_PROMPT,
    build_blind_solution_prompt,
    build_problem_test_prompt,
    parse_blind_solution_response,
    parse_problem_and_tests,
)
from src.synthesis.postprocess import (
    PostprocessConfig,
    compute_matched_pre_dedup_diversity,
    encode_synthesis_records_with_cache,
    load_stage1_clean_embeddings,
    run_synthesis_postprocess,
)
from src.synthesis.quality_gate import (
    QUALITY_GATE_SYSTEM_PROMPT,
    GateConfig,
    build_quality_gate_prompt,
    evaluate_quality_gate_output,
)
from src.synthesis.report_writer import write_synthesis_ablation_report
from src.synthesis.self_corrector import (
    REPAIR_SYSTEM_PROMPT,
    apply_locked_test_repair,
    build_repair_prompt,
    run_round0_sandbox,
)
from src.synthesis.taxonomy_planner import (
    SynthesisSlot,
    plan_naive_slots,
    plan_simula_slots,
)


@dataclass
class SynthesisPipelineDeps:
    backend: LLMBackend
    encoder: TextEncoder
    benchmarks: list[BenchmarkProblem]
    stage1_embeddings: dict[str, np.ndarray]


async def _run_slot_group(
    slots: list[SynthesisSlot],
    group_name: str,
    work_dir: Path,
    cfg: dict[str, Any],
    runner: AsyncBatchLLMRunner,
    stage_backends: dict[str, LLMBackend] | None = None,
    show_progress: bool = True,
    skip_call1_errors: bool = False,
) -> tuple[list[SynthesisRecord], dict[str, Any]]:
    llm_cfg = cfg["llm"]
    sb_cfg = cfg["sandbox"]
    min_asserts = int(cfg["ast_audit"]["min_assert_count"])
    gate_cfg = GateConfig(**cfg["quality_gate"])
    usage: dict[str, Any] = {}
    backends = stage_backends or {}

    # Call 1: Problem statement + unit tests
    c1_out = work_dir / f"{group_name}_call1_problem_tests.jsonl"
    c1_items = [{"slot_id": s.slot_id, "user_prompt": build_problem_test_prompt(s)} for s in slots]
    if skip_call1_errors and c1_out.exists():
        c1_ok_ids = load_completed_ids(c1_out, key="slot_id")
        c1_items = [it for it in c1_items if str(it["slot_id"]) in c1_ok_ids]
    usage[f"{group_name}_call1"] = await runner.run_batch(
        c1_items,
        output_path=c1_out,
        system_prompt=PROBLEM_TEST_SYSTEM_PROMPT,
        id_key="slot_id",
        temperature=float(llm_cfg["generation_temperature"]),
        show_progress=show_progress,
        backend=backends.get("call1"),
    )
    c1_map = {str(r["slot_id"]): parse_problem_and_tests(r.get("raw_output")) for r in read_jsonl(c1_out) if r.get("error") is None}

    records: list[SynthesisRecord] = []
    c2_items: list[dict[str, str]] = []
    for s in slots:
        rec = SynthesisRecord(
            slot_id=s.slot_id,
            mode=s.mode,
            taxonomy_path=s.taxonomy_path,
            mix_tag=s.mix_tag,
            difficulty=s.difficulty,
            tests_locked=True,
        )
        parsed = c1_map.get(s.slot_id)
        if parsed:
            rec.problem_statement = parsed["problem_statement"]
            rec.entry_point = parsed["entry_point"]
            rec.unit_tests = parsed["unit_tests"]
            c2_items.append({"slot_id": s.slot_id, "user_prompt": build_blind_solution_prompt(rec.problem_statement, rec.entry_point)})
        records.append(rec)

    # Call 2: Blind reference solution (strictly without unit_tests)
    c2_out = work_dir / f"{group_name}_call2_blind_solutions.jsonl"
    usage[f"{group_name}_call2"] = await runner.run_batch(
        c2_items,
        output_path=c2_out,
        system_prompt=BLIND_SOLUTION_SYSTEM_PROMPT,
        id_key="slot_id",
        temperature=float(llm_cfg["generation_temperature"]),
        show_progress=show_progress,
        backend=backends.get("call2"),
    )
    c2_map = {str(r["slot_id"]): parse_blind_solution_response(r.get("raw_output")) for r in read_jsonl(c2_out) if r.get("error") is None}

    ast_passed: list[SynthesisRecord] = []
    for rec in records:
        sol_parsed = c2_map.get(rec.slot_id)
        if not (rec.problem_statement and sol_parsed):
            rec.ast_audit = {"passed": False, "assert_count": 0, "reasons": ["parse_failed"]}
            continue
        rec.reference_response = sol_parsed["reference_response"]
        rec.reference_solution = sol_parsed["reference_solution"]
        rec.ast_audit = audit_synthesis_code(rec.reference_solution, rec.unit_tests, rec.entry_point, min_asserts=min_asserts)
        if rec.ast_audit["passed"]:
            ast_passed.append(rec)

    # Round 0 sandbox execution
    run_round0_sandbox(
        ast_passed,
        timeout_sec=float(sb_cfg["timeout_sec"]),
        max_output_bytes=int(sb_cfg["max_output_bytes"]),
        max_workers=int(sb_cfg["max_workers"]),
    )

    # Round 1 locked-test self-correction for Round 0 failures
    failed_r0 = [r for r in ast_passed if not r.sandbox_round0.get("passed")]
    if failed_r0:
        rep_out = work_dir / f"{group_name}_round1_repairs.jsonl"
        rep_items = [{"slot_id": r.slot_id, "user_prompt": build_repair_prompt(r)} for r in failed_r0]
        usage[f"{group_name}_repair"] = await runner.run_batch(
            rep_items,
            output_path=rep_out,
            system_prompt=REPAIR_SYSTEM_PROMPT,
            id_key="slot_id",
            temperature=float(llm_cfg["repair_temperature"]),
            show_progress=show_progress,
            backend=backends.get("repair"),
        )
        rep_map = {str(r["slot_id"]): r.get("raw_output") for r in read_jsonl(rep_out) if r.get("error") is None}
        for rec in failed_r0:
            apply_locked_test_repair(
                rec,
                rep_map.get(rec.slot_id),
                timeout_sec=float(sb_cfg["timeout_sec"]),
                max_output_bytes=int(sb_cfg["max_output_bytes"]),
                min_asserts=min_asserts,
            )

    # CuratorKIT temperature=0.0 Fail-Closed quality gate for execution-verified records
    exec_passed = [r for r in ast_passed if r.sandbox_round0.get("passed") or r.sandbox_round1.get("passed")]
    if exec_passed:
        gate_out = work_dir / f"{group_name}_quality_gate.jsonl"
        gate_items = [{"slot_id": r.slot_id, "user_prompt": build_quality_gate_prompt(r)} for r in exec_passed]
        usage[f"{group_name}_gate"] = await runner.run_batch(
            gate_items,
            output_path=gate_out,
            system_prompt=QUALITY_GATE_SYSTEM_PROMPT,
            id_key="slot_id",
            temperature=float(llm_cfg["gate_temperature"]),
            show_progress=show_progress,
            backend=backends.get("gate"),
        )
        gate_map = {str(r["slot_id"]): r.get("raw_output") for r in read_jsonl(gate_out) if r.get("error") is None}
        for rec in exec_passed:
            rec.quality_gate = evaluate_quality_gate_output(gate_map.get(rec.slot_id), gate_cfg)

    return records, usage


async def run_synthesis_pipeline(
    cfg: dict[str, Any],
    pilot_slots: int | None,
    num_slots_override: int | None,
    naive_slots_override: int | None,
    min_kept_override: int | None,
    deps: SynthesisPipelineDeps | None = None,
    taxonomy_version: str = "v1",
    id_prefix: str = "synth",
    extra_dedup_embeddings_paths: list[Path] | None = None,
    skip_call1_errors: bool = False,
) -> dict[str, Any]:
    seed = int(cfg["seed"])
    set_seed(seed)
    work_dir = Path(cfg["work_dir"])
    report_dir = Path(cfg["report_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    timer = StageTimer()

    plan_cfg = cfg["planning"]
    pilot_mode = pilot_slots is not None
    n_simula = int(pilot_slots) if pilot_mode else int(num_slots_override or plan_cfg.get("full_slots", plan_cfg["pilot_slots"]))
    n_naive = (
        int(naive_slots_override)
        if naive_slots_override is not None
        else (min(20, n_simula) if pilot_mode else int(plan_cfg["naive_baseline_slots"]))
    )

    llm_cfg = cfg["llm"]
    stage_backends: dict[str, LLMBackend] = {}
    if deps is None:
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Please set LLM_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY.")
        api_base_url = os.getenv("LLM_API_BASE_URL") or os.getenv("OPENAI_BASE_URL") or llm_cfg["api_base_url"]
        api_model = os.getenv("LLM_API_MODEL") or llm_cfg["api_model"]
        req_timeout = float(llm_cfg.get("request_timeout_sec", 120.0))
        backend: LLMBackend = OpenAICompatibleBackend(
            api_key=api_key,
            base_url=api_base_url,
            model=api_model,
            timeout=req_timeout,
        )
        for st in ("call1", "call2", "repair", "gate"):
            effort = llm_cfg.get(f"{st}_reasoning_effort")
            stage_backends[st] = OpenAICompatibleBackend(
                api_key=api_key,
                base_url=api_base_url,
                model=api_model,
                timeout=req_timeout,
                reasoning_effort=str(effort) if effort else None,
            )
        encoder: TextEncoder = SentenceTransformerEncoder(cfg["embedding_model"])
        benchmarks = load_evalplus_benchmarks()
        stage1_embeddings = load_stage1_clean_embeddings(
            clean_pool_path=Path(cfg["stage1_clean_pool"]),
            emb_cache_path=Path(cfg["stage1_embeddings_cache"]),
        )
        for extra_path in extra_dedup_embeddings_paths or []:
            if extra_path.exists():
                for sid, vec in load_embeddings_npz(extra_path).items():
                    stage1_embeddings[f"extra::{sid}"] = vec
        show_progress = True
    else:
        backend = deps.backend
        encoder = deps.encoder
        benchmarks = deps.benchmarks
        stage1_embeddings = deps.stage1_embeddings
        show_progress = False

    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=int(llm_cfg["concurrency"]),
        max_budget_rmb=float(llm_cfg["max_budget_rmb"]),
        max_retries=int(llm_cfg.get("max_retries", 2)),
    )

    simula_slots = plan_simula_slots(
        num_slots=n_simula,
        mix_ratio=float(plan_cfg["cross_branch_mix_ratio"]),
        difficulty_weights=plan_cfg["difficulty_weights"],
        seed=seed,
        id_prefix=id_prefix,
        taxonomy_version=taxonomy_version,
    )
    naive_slots = plan_naive_slots(num_slots=n_naive, difficulty_weights=plan_cfg["difficulty_weights"], seed=seed)

    print(f"[Stage 2 - 1/3] Running Simula blind-decoupled synthesis ({n_simula} slots, pilot={pilot_mode}) ...", flush=True)
    with timer.track("1_simula_synthesis"):
        simula_all, simula_usage = await _run_slot_group(
            simula_slots,
            "simula",
            work_dir,
            cfg,
            runner,
            stage_backends=stage_backends,
            show_progress=show_progress,
            skip_call1_errors=skip_call1_errors,
        )

    print(f"[Stage 2 - 2/3] Running Naive Prompt baseline ({n_naive} slots) ...", flush=True)
    with timer.track("2_naive_baseline"):
        naive_all, naive_usage = await _run_slot_group(
            naive_slots,
            "naive",
            work_dir,
            cfg,
            runner,
            stage_backends=stage_backends,
            show_progress=show_progress,
        )

    simula_gated = [r for r in simula_all if r.quality_gate.get("passed")]
    naive_gated = [r for r in naive_all if r.quality_gate.get("passed")]

    print(f"[Stage 2 - 3/3] Postprocessing ({len(simula_gated)} gated -> dedup, cross-pool, EvalPlus decontam, SFT/RL split) ...", flush=True)
    with timer.track("3_postprocess_and_split"):
        pp_cfg = PostprocessConfig(
            internal_semantic_threshold=float(cfg["postprocess"]["internal_semantic_threshold"]),
            cross_pool_semantic_threshold=float(cfg["postprocess"]["cross_pool_semantic_threshold"]),
            decontam_ngram_n=int(cfg["postprocess"]["decontam_ngram_n"]),
            decontam_semantic_threshold=float(cfg["postprocess"]["decontam_semantic_threshold"]),
            sft_split_size=min(int(plan_cfg["sft_split_size"]), max(1, len(simula_gated) // 2))
            if pilot_mode
            else int(plan_cfg["sft_split_size"]),
            seed=seed,
        )
        simula_emb_cache = work_dir / "synthesis_embeddings.npz"
        naive_emb_cache = work_dir / "naive_embeddings.npz"
        simula_pre_embs = encode_synthesis_records_with_cache(simula_gated, encoder=encoder, cache_path=simula_emb_cache) if simula_gated else {}
        naive_pre_embs = encode_synthesis_records_with_cache(naive_gated, encoder=encoder, cache_path=naive_emb_cache) if naive_gated else {}
        matched_n, simula_matched_pre_div, naive_matched_pre_div = compute_matched_pre_dedup_diversity(
            np.vstack([simula_pre_embs[r.slot_id] for r in simula_gated]) if simula_gated else np.zeros((0, 0), dtype=np.float32),
            np.vstack([naive_pre_embs[r.slot_id] for r in naive_gated]) if naive_gated else np.zeros((0, 0), dtype=np.float32),
            seed=seed,
        )

        post_res = run_synthesis_postprocess(
            records=simula_gated,
            stage1_embeddings=stage1_embeddings,
            benchmarks=benchmarks,
            encoder=encoder,
            config=pp_cfg,
            embedding_cache_path=simula_emb_cache,
        )
        naive_pp_cfg = PostprocessConfig(
            internal_semantic_threshold=pp_cfg.internal_semantic_threshold,
            cross_pool_semantic_threshold=pp_cfg.cross_pool_semantic_threshold,
            decontam_ngram_n=pp_cfg.decontam_ngram_n,
            decontam_semantic_threshold=pp_cfg.decontam_semantic_threshold,
            sft_split_size=0,
            seed=seed,
        )
        naive_post = run_synthesis_postprocess(
            records=naive_gated,
            stage1_embeddings=stage1_embeddings,
            benchmarks=benchmarks,
            encoder=encoder,
            config=naive_pp_cfg,
            embedding_cache_path=naive_emb_cache,
        )

    min_kept = min_kept_override if min_kept_override is not None else int(plan_cfg["min_kept_after_synthesis"])
    if (not pilot_mode) and len(post_res.kept) < min_kept:
        raise RuntimeError(f"Synthesis output volume assertion failed: kept {len(post_res.kept)} < min_kept {min_kept}")

    sft_path = work_dir / "verifiable_sft.jsonl"
    rl_path = work_dir / "verifiable_rl_pool.jsonl"
    kept_path = work_dir / "simula_kept_pool.jsonl"
    naive_path = work_dir / "naive_baseline.jsonl"
    all_path = work_dir / "simula_all_records.jsonl"
    write_jsonl(sft_path, [r.model_dump() for r in post_res.sft_records])
    write_jsonl(rl_path, [r.model_dump() for r in post_res.rl_records])
    write_jsonl(kept_path, [r.model_dump() for r in post_res.kept])
    write_jsonl(naive_path, [r.model_dump() for r in naive_post.kept])
    write_jsonl(all_path, [r.model_dump() for r in simula_all])

    all_usage = {**simula_usage, **naive_usage}
    reasoning_profile = {st: str(llm_cfg.get(f"{st}_reasoning_effort") or "default") for st in ("call1", "call2", "repair", "gate")}
    report_path = write_synthesis_ablation_report(
        report_path=report_dir / "synthesis_ablation.md",
        simula_all=simula_all,
        simula_post=post_res,
        naive_all=naive_all,
        naive_post=naive_post,
        matched_n=matched_n,
        simula_matched_pre_div=simula_matched_pre_div,
        naive_matched_pre_div=naive_matched_pre_div,
        pilot_mode=pilot_mode,
        target_final_samples=int(plan_cfg["target_final_samples"]),
        reasoning_profile=reasoning_profile,
        llm_usage=all_usage,
        runtime_records=timer.records,
    )
    write_manifest(
        work_dir / "stage2_manifest.json",
        stage="stage2_synthesis_pilot" if pilot_mode else "stage2_synthesis_full",
        config=cfg,
        outputs={
            "verifiable_sft": sft_path,
            "verifiable_rl_pool": rl_path,
            "naive_baseline": naive_path,
            "synthesis_ablation": report_path,
        },
        metrics={
            "postprocess": post_res.stats,
            "naive_postprocess": naive_post.stats,
            "matched_diversity": {"n": matched_n, "simula_pre_dedup": simula_matched_pre_div, "naive_pre_dedup": naive_matched_pre_div},
            "llm_usage": all_usage,
            "runtime": timer.records,
        },
    )
    summary = {
        "pilot_mode": pilot_mode,
        "simula_slots": len(simula_all),
        "simula_round0_passed": sum(1 for r in simula_all if r.sandbox_round0.get("passed")),
        "simula_round1_healed": sum(1 for r in simula_all if (not r.sandbox_round0.get("passed")) and r.sandbox_round1.get("passed")),
        "simula_gated": len(simula_gated),
        "final_kept": len(post_res.kept),
        "sft_count": len(post_res.sft_records),
        "rl_count": len(post_res.rl_records),
        "matched_diversity_n": matched_n,
        "report_path": str(report_path),
    }
    print(f"Done! Stage 2 summary: {summary}", flush=True)
    return summary
