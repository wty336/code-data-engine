from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.stats import (
    bootstrap_pass_at_1_ci,
    holm_bonferroni,
    paired_mcnemar_test,
    wilson_ci,
)


@dataclass
class ArmEvalBundle:
    arm_name: str
    role: str
    humaneval_plus: dict[str, bool] = field(default_factory=dict)
    mbpp_plus: dict[str, bool] = field(default_factory=dict)
    lcb_holdout: dict[str, bool] = field(default_factory=dict)
    gsm8k_acc: float | None = None
    mmlu_acc: float | None = None
    lcb_excluded: int = 0  # held-out problems the judge could not adjudicate (not model failures)

    def merged_evalplus(self) -> dict[str, bool]:
        merged = {f"HE::{k}": v for k, v in self.humaneval_plus.items()}
        merged.update({f"MBPP::{k}": v for k, v in self.mbpp_plus.items()})
        return merged


def _fmt_pct_ci(
    outcomes: dict[str, bool],
    n_resamples: int = 1000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> str:
    if not outcomes:
        return "—"
    m, lo, hi = bootstrap_pass_at_1_ci(
        list(outcomes.values()), n_resamples=n_resamples, seed=seed, confidence_level=confidence_level
    )
    return f"{m:.2%} [{lo:.2%}, {hi:.2%}]"


def _fmt_opt_pct(val: float | None, n: int | None = None, confidence_level: float = 0.95) -> str:
    if val is None:
        return "—"
    if n is not None and n > 0:
        lo, hi = wilson_ci(val, n=n, confidence_level=confidence_level)
        return f"{val:.2%} [{lo:.2%}, {hi:.2%}]"
    return f"{val:.2%}"


def write_stage3_eval_report(
    report_path: Path,
    bundles: list[ArmEvalBundle],
    comparisons: list[tuple[str, str]],
    badcase_summary: dict[str, Any] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    training_budget: dict[str, Any] | None = None,
    confidence_level: float = 0.95,
    lcb_excluded: dict[str, int] | None = None,
    gsm8k_n: int = 200,
    mmlu_n: int = 400,
    methodology_notes: list[str] | None = None,
) -> Path:
    by_name = {b.arm_name: b for b in bundles}
    lines = [
        "# Stage 3 严格因果后训练消融与统计显著性评测报告\n",
        (
            "> 基座：`Qwen/Qwen3-4B-Base`（单卡 A800 80GB 全程 bf16 LoRA）；"
            "所有实验臂（含 `Exp 0` 锚点）使用同一份非思考 ChatML tokenizer 与同一套评测命令。\n"
        ),
        "## 1. 全矩阵评测总表（EvalPlus 合并 542 题 Micro Pass@1 + LiveCodeBench Holdout + 通用防遗忘）\n",
        f"| 实验臂 | 角色 | 合并 542 题 Micro Pass@1 ({confidence_level:.0%} CI) | MBPP+ (378) | HumanEval+ (164) | LiveCodeBench Holdout (95% CI) | GSM8K (n={gsm8k_n}, {confidence_level:.0%} Wilson CI) | MMLU (n={mmlu_n}, {confidence_level:.0%} Wilson CI) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    excl_by_arm = lcb_excluded or {}
    for b in bundles:
        merged = b.merged_evalplus()
        excluded = int(excl_by_arm.get(b.arm_name, b.lcb_excluded))
        lcb_cell = _fmt_pct_ci(b.lcb_holdout, n_resamples, seed, confidence_level)
        lines.append(
            f"| {b.arm_name} | {b.role} | {_fmt_pct_ci(merged, n_resamples, seed, confidence_level)} | "
            f"{_fmt_pct_ci(b.mbpp_plus, n_resamples, seed, confidence_level)} | "
            f"{_fmt_pct_ci(b.humaneval_plus, n_resamples, seed, confidence_level)} | "
            f"{lcb_cell} | {_fmt_opt_pct(b.gsm8k_acc, n=gsm8k_n, confidence_level=confidence_level)} | "
            f"{_fmt_opt_pct(b.mmlu_acc, n=mmlu_n, confidence_level=confidence_level)} |"
        )
        if excluded:
            lines.append(
                f"| ↳ `{b.arm_name}` LCB 判题说明 |  |  |  |  | "
                f"判题器不支持 {excluded} 题，已从分母剔除（非模型失败） |  |  |"
            )

    header_start = len(lines)
    lines.extend(
        [
            "",
            "## 2. 关键相邻对照配对 McNemar 检验（EvalPlus 合并 542 题）\n",
            "",  # note placeholder, filled once the comparison family size is known
            "| 对照组（Target vs Baseline） | 样本数 | Δ Pass@1 | 净修复 (`b`: 0→1) | 回退 (`c`: 1→0) | 未校正 p | Holm 校正 p | 显著性结论 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    computed: list[tuple[str, str, Any]] = []
    uncomparable: list[tuple[str, str, str]] = []
    for base_name, targ_name in comparisons:
        if base_name not in by_name or targ_name not in by_name:
            uncomparable.append((targ_name, base_name, "该实验臂缺少评测结果"))
            continue
        b_out = by_name[base_name].merged_evalplus()
        t_out = by_name[targ_name].merged_evalplus()
        if not (set(b_out) & set(t_out)):
            uncomparable.append((targ_name, base_name, "两臂没有共同的题目 ID"))
            continue
        expected = sorted(set(b_out) | set(t_out))
        try:
            res = paired_mcnemar_test(b_out, t_out, alpha=alpha, expected_ids=expected)
        except ValueError as exc:
            uncomparable.append((targ_name, base_name, str(exc)))
            continue
        computed.append((base_name, targ_name, res))

    lines[header_start + 2] = (
        # The family size is the number of tests that actually produced a p-value, not the number of
        # comparisons the pipeline configured: a configured pair with no data is not a test.
        f"> 配置 {len(comparisons)} 组相邻对照，实际可计算 {len(computed)} 组；"
        f"按 Holm–Bonferroni 对这 {len(computed)} 组做族错误率校正（`alpha = {alpha}`）。"
        "结论列以**校正后** p 值为准，未校正 p 值仅作参考。\n"
    )
    adjusted = holm_bonferroni([res.p_value for _, _, res in computed])
    for (base_name, targ_name, res), p_adj in zip(computed, adjusted, strict=True):
        verdict = (
            f"统计显著 (Holm p={p_adj:.4f} <= {alpha}, {res.method})"
            if p_adj <= alpha
            else f"统计噪声带 (Holm p={p_adj:.4f} > {alpha})"
        )
        lines.append(
            f"| `{targ_name}` vs `{base_name}` | {res.n_paired} | {res.delta:+.2%} | "
            f"+{res.b_only_target_pass} | -{res.c_only_baseline_pass} | `{res.p_value:.4f}` | "
            f"`{p_adj:.4f}` | {verdict} |"
        )
    for targ_name, base_name, reason in uncomparable:
        lines.append(f"| `{targ_name}` vs `{base_name}` | — | — | — | — | — | — | 不可比：{reason} |")

    if badcase_summary:
        attribution = badcase_summary.get("attribution")
        lines.extend(
            [
                "",
                "## 3. Badcase 根因归因与前后代码修复样例\n",
                f"- **修复题数（Baseline 错 → Target 对）**：`{badcase_summary.get('fixed_count', 0)}`",
                f"- **回退题数（Baseline 对 → Target 错）**：`{badcase_summary.get('regressed_count', 0)}`",
                f"- **失败分类分布**：`{badcase_summary.get('category_counts', {})}`",
            ]
        )
        if attribution == "status_only":
            lines.append(
                "- **归因口径说明**：EvalPlus 结果文件只记录 `base_status` / `plus_status` 与失败用例名，"
                "不含 traceback，因此分类是按状态划分的区间（`base_fail` / `plus_regression`），"
                "不是对异常类型的推断；需要异常级归因时须在评测时额外捕获 stderr。"
            )
        for idx, ex in enumerate(badcase_summary.get("examples", []), start=1):
            lines.extend(
                [
                    "",
                    f"### 样例 {idx}: `{ex['task_id']}` — `{ex['category']}`（基线状态：`{ex['baseline_error']}`）",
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

    if training_budget:
        rows = training_budget.get("rows") or []
        lines.extend(
            [
                "",
                "## 4. 训练预算与步数口径\n",
                "> 步数由打包后的序列数、全局批大小与 yaml 的调度方式推导，不再使用文档里固定的“3 epoch”说法。\n",
                "| 实验臂 | 打包序列数 | 全局批 | 每 epoch 步数 | 调度 | 实际步数 | 等效 epoch 数 |",
                "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
            ]
        )
        for row in rows:
            lines.append(
                f"| {row['arm']} | {row['packed_sequences']} | {row['global_batch']} | {row['steps_per_epoch']} | "
                f"`{row['schedule']}` | {row['steps']} | {row['epochs']:.2f} |"
            )
        for note in training_budget.get("notes") or []:
            lines.append(f"- {note}")

    if methodology_notes:
        lines.extend(["", "## 评测口径与局限性说明\n"])
        for note in methodology_notes:
            lines.append(f"- {note}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path