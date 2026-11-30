from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.stats import bootstrap_pass_at_1_ci, paired_mcnemar_test


@dataclass
class ArmEvalBundle:
    arm_name: str
    role: str
    humaneval_plus: dict[str, bool] = field(default_factory=dict)
    mbpp_plus: dict[str, bool] = field(default_factory=dict)
    lcb_holdout: dict[str, bool] = field(default_factory=dict)
    gsm8k_acc: float | None = None
    mmlu_acc: float | None = None

    def merged_evalplus(self) -> dict[str, bool]:
        merged = {f"HE::{k}": v for k, v in self.humaneval_plus.items()}
        merged.update({f"MBPP::{k}": v for k, v in self.mbpp_plus.items()})
        return merged


def _fmt_pct_ci(outcomes: dict[str, bool], n_resamples: int = 1000, seed: int = 42) -> str:
    if not outcomes:
        return "—"
    m, lo, hi = bootstrap_pass_at_1_ci(list(outcomes.values()), n_resamples=n_resamples, seed=seed)
    return f"{m:.2%} [{lo:.2%}, {hi:.2%}]"


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val:.2%}" if val is not None else "—"


def write_stage3_eval_report(
    report_path: Path,
    bundles: list[ArmEvalBundle],
    comparisons: list[tuple[str, str]],
    badcase_summary: dict[str, Any] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Path:
    by_name = {b.arm_name: b for b in bundles}
    lines = [
        "# Stage 3 严格因果后训练消融与统计显著性评测报告\n",
        (
            "> 基座：`Qwen/Qwen3-4B-Base`（单卡 A800 80GB 全程 bf16 LoRA，非思考 ChatML `template: qwen`）；"
            "`Exp 0` 仅作基座锚点，所有数据工程因果增益 Δ 从同协议纯 Python SFT 对照臂 `Exp 1'` 起算。\n"
        ),
        "## 1. 全矩阵评测总表（EvalPlus 合并 542 题 Micro Pass@1 + LiveCodeBench Holdout + 通用防遗忘）\n",
        "| 实验臂 | 角色 | 合并 542 题 Micro Pass@1 (95% CI) | MBPP+ (378) | HumanEval+ (164) | LiveCodeBench Holdout (95% CI) | GSM8K (200) | MMLU (400) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for b in bundles:
        merged = b.merged_evalplus()
        lines.append(
            f"| {b.arm_name} | {b.role} | {_fmt_pct_ci(merged, n_resamples, seed)} | "
            f"{_fmt_pct_ci(b.mbpp_plus, n_resamples, seed)} | {_fmt_pct_ci(b.humaneval_plus, n_resamples, seed)} | "
            f"{_fmt_pct_ci(b.lcb_holdout, n_resamples, seed)} | {_fmt_opt_pct(b.gsm8k_acc)} | {_fmt_opt_pct(b.mmlu_acc)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 关键相邻对照配对 McNemar 检验（EvalPlus 合并 542 题）\n",
            "| 对照组（Target vs Baseline） | 样本数 | Δ Pass@1 | 净修复 (`b`: 0→1) | 回退 (`c`: 1→0) | McNemar p-value | 显著性结论 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for base_name, targ_name in comparisons:
        if base_name not in by_name or targ_name not in by_name:
            continue
        b_out = by_name[base_name].merged_evalplus()
        t_out = by_name[targ_name].merged_evalplus()
        if not (set(b_out) & set(t_out)):
            continue
        res = paired_mcnemar_test(b_out, t_out, alpha=alpha)
        verdict = "处于统计噪声带 (p > 0.05)" if res.in_noise_band else f"统计显著 (p <= {alpha}, {res.method})"
        lines.append(
            f"| `{targ_name}` vs `{base_name}` | {res.n_paired} | {res.delta:+.2%} | "
            f"+{res.b_only_target_pass} | -{res.c_only_baseline_pass} | `{res.p_value:.4f}` | {verdict} |"
        )

    if badcase_summary:
        lines.extend(
            [
                "",
                "## 3. Badcase 根因归因与前后代码修复样例\n",
                f"- **修复题数（Baseline 错 → Target 对）**：`{badcase_summary.get('fixed_count', 0)}`",
                f"- **回退题数（Baseline 对 → Target 错）**：`{badcase_summary.get('regressed_count', 0)}`",
                f"- **错误根因分类分布**：`{badcase_summary.get('category_counts', {})}`",
            ]
        )
        for idx, ex in enumerate(badcase_summary.get("examples", []), start=1):
            lines.extend(
                [
                    "",
                    f"### 样例 {idx}: `{ex['task_id']}` — `{ex['category']}`（基线报错：`{ex['baseline_error']}`）",
                    "**基线输出（失败）**：",
                    "```python",
                    ex["baseline_code"],
                    "```",
                    "**目标臂输出（通过）**：",
                    "```python",
                    ex["target_code"],
                    "```",
                ]
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
