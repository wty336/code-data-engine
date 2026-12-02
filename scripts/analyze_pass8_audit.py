"""Summarise the on-policy K-sample audit into a difficulty-calibration report.

The audit records how many of the K samples per synthetic problem actually pass the locked tests.
That distribution is the evidence for whether the synthesised problems are learnable at all: 0/K
problems give no gradient (too hard), K/K problems give none either (trivial). Only the middle band
can drive DPO pairs or GRPO advantage.

Usage: python scripts/analyze_pass8_audit.py [--audit data/formatted/onpolicy_pass8_audit.jsonl]
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

from src.common.io import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", type=Path, default=Path("data/formatted/onpolicy_pass8_audit.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("reports/stage3_pass8_audit.md"))
    args = ap.parse_args()

    rows = read_jsonl(args.audit)
    if not rows:
        raise SystemExit(f"no rows in {args.audit}")

    counts = collections.Counter(int(r["pass_count"]) for r in rows)
    total = len(rows)
    k = int(rows[0].get("num_samples") or max(counts))
    too_hard = counts.get(0, 0)
    too_easy = counts.get(k, 0)
    learnable = total - too_hard - too_easy
    in_dpo = sum(1 for r in rows if r.get("in_dpo"))
    in_grpo = sum(1 for r in rows if r.get("in_grpo_filtered"))
    difficulty = collections.Counter(str(r.get("difficulty")) for r in rows)

    lines = [
        "# On-policy K-sample 难度校准审计\n",
        (
            f"> 对象：`{args.audit}`，共 **{total}** 个合成题，每题采样 **K={k}**。"
            "通过数由锁定测试的沙箱判题给出（与 `onpolicy_builder` 生成 DPO/GRPO 池的口径一致）。\n"
        ),
        "| 通过数 | 题数 | 占比 | 含义 |",
        "| ---: | ---: | ---: | :--- |",
    ]
    for n in range(k + 1):
        cnt = counts.get(n, 0)
        if n == 0:
            note = "无梯度（太难）"
        elif n == k:
            note = "无梯度（太简单）"
        else:
            note = "可学习区间"
        lines.append(f"| {n}/{k} | {cnt} | {cnt / total:.1%} | {note} |")

    lines.extend(
        [
            "",
            "## 汇总",
            "",
            f"- **0/{k}（太难）**：{too_hard} ({too_hard / total:.1%})",
            f"- **1–{k - 1}/{k}（可学习）**：{learnable} ({learnable / total:.1%})",
            f"- **{k}/{k}（太简单）**：{too_easy} ({too_easy / total:.1%})",
            f"- 进入 DPO 池：{in_dpo}；进入 GRPO filtered 池：{in_grpo}",
            f"- 难度标签分布：{dict(difficulty)}",
            "",
            (
                "> 解读：`0/K` 与 `K/K` 两端都不提供学习信号——前者没有正样本，后者没有反差。"
                "两端占比高说明合成题的难度校准偏离模型能力区间；中间带占比才是可用于 RL 的有效样本率。"
                "标签分布与实际可解率的对比可以说明标签本身是否可信。"
            ),
        ]
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
