from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.evaluation.contamination_audit import (
    audit_arm_10gram_contamination,
    load_evalplus_full_benchmarks,
    write_contamination_audit_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read-only n-gram overlap audit across all Stage 3 training datasets and pools"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--ngram-n", type=int, default=10)
    parser.add_argument("--max-examples", type=int, default=10)
    parser.add_argument("--report-path", type=Path, default=Path("reports/stage3_contamination_audit.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    fmt_dir = Path(cfg["outputs"]["formatted_dir"])
    benchmarks = load_evalplus_full_benchmarks(local_only=args.local_files_only)

    targets: list[tuple[str, Path]] = [
        ("exp1_dirty_8k", fmt_dir / "exp1_dirty_8k.jsonl"),
        ("exp1_prime_dirty_2k", fmt_dir / "exp1_prime_dirty_2k.jsonl"),
        ("exp2a_clean_2k", fmt_dir / "exp2a_clean_2k.jsonl"),
        ("exp2b_mix_2k", fmt_dir / "exp2b_mix_2k.jsonl"),
        ("general_350_clean", fmt_dir / "general_350_clean.jsonl"),
        ("verifiable_sft", Path(cfg["inputs"]["verifiable_sft"])),
        ("verifiable_rl_pool", Path(cfg["inputs"]["verifiable_rl_pool"])),
    ]
    results = []
    for name, path in targets:
        if not path.exists():
            print(f"[Skip] {name}: missing {path}", flush=True)
            continue
        res = audit_arm_10gram_contamination(
            name,
            read_jsonl(path),
            benchmarks,
            ngram_n=args.ngram_n,
            max_examples=args.max_examples,
        )
        results.append(res)
        print(
            f"[Audit] {name}: total={res['total_rows']} prompt={res['prompt_10gram_hits']} "
            f"sol={res['solution_10gram_hits']} any={res['any_10gram_hits']} ({res['any_hit_rate']:.2%}) "
            f"[10-14:{res['bucket_10_14']} 15-24:{res['bucket_15_24']} >=25:{res['bucket_ge_25']} max:{res['max_shared_run']}]",
            flush=True,
        )

    out = write_contamination_audit_report(
        args.report_path,
        results,
        benchmarks=benchmarks,
        ngram_n=args.ngram_n,
        max_examples=args.max_examples,
    )
    json_out = fmt_dir / "stage3_contamination_audit.json"
    json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Contamination audit written to {out} and {json_out}", flush=True)


if __name__ == "__main__":
    main()
