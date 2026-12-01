from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.token_utils import TokenCounter
from src.formatting.dataset_builder import ArmBuildConfig, build_all_sft_arms
from src.formatting.general_mix import GeneralSample, load_or_build_general_mix
from src.formatting.sanity_check import (
    SanityCheckConfig,
    run_blocking_sanity_check,
    write_sanity_check_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3a: Build general anti-forgetting mix, 4 SFT arms, and run blocking Qwen3-4B-Base sanity check"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--offline-general-fixture", type=Path, default=None, help="Optional offline JSONL candidates for general_mix")
    parser.add_argument("--force-rebuild-general", action="store_true")
    parser.add_argument("--local-files-only", action="store_true", help="Load Qwen/Qwen3-4B-Base tokenizer strictly from local HF cache")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    timer = StageTimer()

    formatted_dir = Path(cfg["outputs"]["formatted_dir"])
    report_dir = Path(cfg["outputs"]["report_dir"])
    gen_cfg = cfg["general_mix"]
    general_cache = formatted_dir / "general_350_clean.jsonl"

    offline_cands = None
    eval_refs = None
    if args.offline_general_fixture is not None:
        offline_cands = [GeneralSample(**r) for r in read_jsonl(args.offline_general_fixture)]
        eval_refs = []

    print("[Stage 3a - 1/3] Building 350-sample decontaminated general anti-forgetting mix ...", flush=True)
    with timer.track("1_general_mix"):
        gen_res = load_or_build_general_mix(
            cache_path=general_cache,
            target_count=int(gen_cfg["target_count"]),
            ngram_n=int(gen_cfg["decontam_ngram_n"]),
            seed=seed,
            offline_candidates=offline_cands,
            eval_reference_texts=eval_refs,
            primary_dataset=str(gen_cfg["primary_dataset"]),
            fallback_dataset=str(gen_cfg["fallback_dataset"]),
            max_scan_rows=int(gen_cfg["max_scan_rows"]),
            min_instruction_chars=int(gen_cfg.get("min_instruction_chars", 15)),
            min_response_chars=int(gen_cfg.get("min_response_chars", 30)),
            max_total_chars=int(gen_cfg.get("max_total_chars", 6000)),
            force_rebuild=args.force_rebuild_general,
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["base_model"],
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    tok_counter = TokenCounter(tokenizer_name=None)
    tok_counter._tokenizer = tokenizer

    print("[Stage 3a - 2/3] Building Exp 1 / Exp 1' / Exp 2a / Exp 2b ShareGPT datasets & dataset_info.json ...", flush=True)
    sft_cfg = cfg["sft_arms"]
    with timer.track("2_build_sft_arms"):
        arm_cfg = ArmBuildConfig(
            exp1_dirty_8k_path=Path(cfg["inputs"]["exp1_dirty_8k"]),
            exp1_prime_dirty_2k_path=Path(cfg["inputs"]["exp1_prime_dirty_2k"]),
            real_clean_pool_path=Path(cfg["inputs"]["real_clean_pool"]),
            verifiable_sft_path=Path(cfg["inputs"]["verifiable_sft"]),
            output_dir=formatted_dir,
            system_prompt=str(cfg["system_prompt"]),
            exp1_code_size=int(sft_cfg["exp1_dirty_8k_code_size"]),
            exp1_prime_code_size=int(sft_cfg["exp1_prime_code_size"]),
            exp2a_clean_code_size=int(sft_cfg["exp2a_clean_code_size"]),
            exp2b_real_code_size=int(sft_cfg["exp2b_real_code_size"]),
            exp2b_synth_code_size=int(sft_cfg["exp2b_synth_code_size"]),
            cutoff_len=int(sft_cfg["cutoff_len"]),
            effective_batch_size=int(sft_cfg["effective_batch_size"]),
            target_epochs_for_budget=float(sft_cfg["target_epochs_for_budget"]),
            seed=seed,
        )
        build_summary = build_all_sft_arms(cfg=arm_cfg, general_samples=gen_res.kept, token_counter=tok_counter)

    print("[Stage 3a - 3/3] Running blocking token-level sanity check across all 4 SFT arms ...", flush=True)
    sc_cfg = SanityCheckConfig(**cfg["sanity_check"])
    sanity_results: list[dict] = []
    with timer.track("3_sanity_check"):
        for arm_name, meta in build_summary["arms"].items():
            rows = read_jsonl(Path(meta["path"]))
            # Raw dirty arms (Exp 1 / Exp 1') intentionally skip Stage 1 length filtering; enforce length gate strictly on cleaned arms
            arm_sc_cfg = SanityCheckConfig(
                max_seq_len=sc_cfg.max_seq_len,
                max_truncation_rate=sc_cfg.max_truncation_rate,
                im_start_token=sc_cfg.im_start_token,
                im_end_token=sc_cfg.im_end_token,
                enforce_length_gate=("dirty" not in arm_name),
            )
            res = run_blocking_sanity_check(arm_name=arm_name, rows=rows, tokenizer=tokenizer, config=arm_sc_cfg)
            sanity_results.append(res)
        report_path = write_sanity_check_report(
            report_dir / "stage3_sanity_check.md",
            results=sanity_results,
            recommended_max_steps=int(build_summary["recommended_unified_max_steps"]),
            max_seq_len=sc_cfg.max_seq_len,
            max_truncation_rate=sc_cfg.max_truncation_rate,
            cutoff_len=int(cfg["formatting"]["cutoff_len"]),
            effective_batch_size=int(cfg["formatting"]["effective_batch_size"]),
            target_epochs=float(cfg["formatting"]["target_epochs_for_budget"]),
            configured_max_steps=int(cfg["formatting"]["unified_max_steps"]),
        )

    write_manifest(
        formatted_dir / "stage3_format_manifest.json",
        stage="stage3_format_and_sanity_check",
        config=cfg,
        outputs={
            "general_350_clean": general_cache,
            "dataset_info": Path(build_summary["dataset_info"]),
            "sanity_report": report_path,
        },
        metrics={
            "general_mix": gen_res.stats,
            "arms": build_summary["arms"],
            "recommended_unified_max_steps": build_summary["recommended_unified_max_steps"],
            "sanity_check": sanity_results,
            "runtime": timer.records,
        },
    )
    print(
        f"Stage 3a complete! Recommended unified max_steps={build_summary['recommended_unified_max_steps']}, "
        f"report={report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
