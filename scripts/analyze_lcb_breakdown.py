"""Break down LiveCodeBench holdout outcomes per arm so a code-style shift is not read as capability loss.

A dirty-data SFT arm learns to emit stdin/file-IO style scripts, which the judging sandbox refuses to
execute (`DangerousCodeError`). Counting those as wrong answers conflates "wrote code we refuse to run"
with "wrote code that fails the provided tests". This script prints and writes both views.

Usage: python scripts/analyze_lcb_breakdown.py [--eval-dir outputs/eval] [--out reports/stage3_lcb_breakdown.md]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from src.common.io import read_jsonl
from src.evaluation.stats import wilson_ci

# Keep in step with scripts/run_report.py ARM_REGISTRY order.
ARMS: list[tuple[str, str]] = [
    ("exp0_base", "Exp 0 (Base Anchor)"),
    ("exp1_dirty_8k_s42", "Exp 1 (8K Dirty, s42)"),
    ("exp1_prime_dirty_2k_s42", "Exp 1' (2K Dirty, s42)"),
    ("exp1_prime_dirty_2k_s123", "Exp 1' (2K Dirty, s123)"),
    ("exp2a_clean_2k_s42", "Exp 2a (2K Clean, s42)"),
    ("exp2a_clean_2k_s123", "Exp 2a (2K Clean, s123)"),
    ("exp2b_mix_2k_s123", "Exp 2b (Mix, s123)"),
    ("exp2b_mix_2k_s42", "Exp 2b (Mix, s42)"),
    ("exp3a_onpolicy_dpo_s42", "Exp 3a (On-policy DPO)"),
    ("exp3b_grpo_filtered_s42", "Exp 3b-filtered (GRPO)"),
    ("exp3b_grpo_random_s42", "Exp 3b-random (GRPO)"),
]

# Errors that mean "we refused to execute this", not "the tests rejected it".
EXECUTION_REFUSED = {"DangerousCodeError", "TimeoutError"}


def summarize(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    rows = read_jsonl(path)
    if not rows:
        return None
    counts = collections.Counter(str(r.get("error_type") or "passed") for r in rows)
    total = len(rows)
    passed = sum(1 for r in rows if r.get("passed"))
    refused = sum(n for k, n in counts.items() if k in EXECUTION_REFUSED)
    executable = total - refused
    return {
        "total": total,
        "passed": passed,
        "refused": refused,
        "executable": executable,
        "counts": dict(counts.most_common()),
        "median_chars": sorted(len(r.get("response") or "") for r in rows)[total // 2],
    }


def fmt(frac: float, n: int) -> str:
    if n <= 0:
        return "n/a"
    lo, hi = wilson_ci(frac, n)
    return f"{frac:.2%} [{lo:.2%}, {hi:.2%}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/eval"))
    ap.add_argument("--out", type=Path, default=Path("reports/stage3_lcb_breakdown.md"))
    args = ap.parse_args()

    lines = [
        "# LiveCodeBench Holdout 逐臂拒判分解\n",
        (
            "> 目的：脏数据微调会把代码风格推向 stdin/文件 IO 脚本，判题沙箱会以 `DangerousCodeError` 拒判。"
            "把拒判计入答错，会把「我们拒绝执行」误读成「能力下降」。下表同时给出两种口径。\n"
        ),
        "| 实验臂 | 题数 | 通过 | 含拒判 pass@1 | 拒判数 | 仅可执行 pass@1 | 响应长度中位数 |",
        "| :--- | ---: | ---: | :--- | ---: | :--- | ---: |",
    ]
    detail: list[str] = []
    for tag, name in ARMS:
        s = summarize(args.eval_dir / tag / "lcb_holdout.jsonl")
        if s is None:
            continue
        total = int(s["total"])
        passed = int(s["passed"])
        refused = int(s["refused"])
        executable = int(s["executable"])
        all_rate = passed / total
        exec_rate = passed / executable if executable else 0.0
        lines.append(
            f"| {name} | {total} | {passed} | {fmt(all_rate, total)} | {refused} | "
            f"{fmt(exec_rate, executable)} | {s['median_chars']} |"
        )
        breakdown = ", ".join(f"{k}={v}" for k, v in s["counts"].items())
        detail.append(f"- `{tag}`: {breakdown}")

    if len(lines) == 4:
        lines.append("| （无数据） | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "## 各臂错误类型明细",
            "",
            *(detail or ["- （暂无）"]),
            "",
            (
                "> 口径说明：**含拒判** 把 `DangerousCodeError` / `TimeoutError` 计为答错（保守，"
                "与 `run_report.py` 的主表一致）；**仅可执行** 把这两类从分母剔除（用于判断代码风格漂移"
                "是否主导了差异）。两者并列而不是互相替代。"
            ),
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
