from __future__ import annotations

import argparse
from pathlib import Path

from src.synthesis.wave_merger import merge_waves_and_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Stage 2 Wave 1 and Wave 2 clean pools with global dedup and disjoint SFT/RL split")
    parser.add_argument("--wave1-dir", type=Path, default=Path("data/synthesized"))
    parser.add_argument("--wave2-dir", type=Path, default=Path("data/synthesized_wave2"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthesized"))
    parser.add_argument("--report-path", type=Path, default=Path("reports/synthesis_ablation.md"))
    parser.add_argument("--sft-size", type=int, default=1000)
    parser.add_argument("--min-kept", type=int, default=2000)
    parser.add_argument("--semantic-threshold", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = merge_waves_and_export(
        wave1_dir=args.wave1_dir,
        wave2_dir=args.wave2_dir,
        out_dir=args.out_dir,
        report_path=args.report_path,
        sft_size=args.sft_size,
        min_kept=args.min_kept,
        semantic_threshold=args.semantic_threshold,
        seed=args.seed,
    )
    print(f"Merged Stage 2 waves successfully: {summary}")


if __name__ == "__main__":
    main()
