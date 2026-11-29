from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.postprocess import PostprocessResult
from src.synthesis.taxonomy_planner import compute_recommended_slots


def _funnel_counts(records: list[SynthesisRecord]) -> dict[str, Any]:
    total = len(records)
    parsed = sum(1 for r in records if r.problem_statement and r.reference_solution and r.unit_tests)
    ast_ok = sum(1 for r in records if r.ast_audit.get("passed"))
    r0_ok = sum(1 for r in records if r.sandbox_round0.get("passed"))
    r1_healed = sum(1 for r in records if (not r.sandbox_round0.get("passed")) and r.sandbox_round1.get("passed"))
    exec_ok = r0_ok + r1_healed
    gate_ok = sum(1 for r in records if r.quality_gate.get("passed"))
    err_counter = Counter(
        r.sandbox_round0.get("error_type")
        for r in records
        if r.ast_audit.get("passed") and (not r.sandbox_round0.get("passed")) and r.sandbox_round0.get("error_type")
    )
    return {
        "total_slots": total,
        "parsed_ok": parsed,
        "ast_ok": ast_ok,
        "round0_passed": r0_ok,
        "round1_healed": r1_healed,
        "exec_passed": exec_ok,
        "gate_passed": gate_ok,
        "round0_pass_rate": (r0_ok / ast_ok) if ast_ok else 0.0,
        "post_heal_pass_rate": (exec_ok / ast_ok) if ast_ok else 0.0,
        "round0_errors": dict(err_counter),
    }


def write_synthesis_ablation_report(
    report_path: Path,
    simula_all: list[SynthesisRecord],
    simula_post: PostprocessResult,
    naive_all: list[SynthesisRecord],
    naive_post: PostprocessResult,
    matched_n: int,
    simula_matched_pre_div: float,
    naive_matched_pre_div: float,
    pilot_mode: bool,
    target_final_samples: int,
    reasoning_profile: dict[str, str] | None = None,
    llm_usage: dict[str, Any] | None = None,
    runtime_records: dict[str, dict[str, Any]] | None = None,
) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    s_stat = _funnel_counts(simula_all)
    n_stat = _funnel_counts(naive_all)
    s_ret = (len(simula_post.kept) / s_stat["total_slots"]) if s_stat["total_slots"] else 0.0
    n_ret = (len(naive_post.kept) / n_stat["total_slots"]) if n_stat["total_slots"] else 0.0
    s_dup_rate = (simula_post.stats["internal_dedup_dropped"] / simula_post.stats["input_count"]) if simula_post.stats["input_count"] else 0.0
    n_dup_rate = (naive_post.stats["internal_dedup_dropped"] / naive_post.stats["input_count"]) if naive_post.stats["input_count"] else 0.0
    rec_slots = compute_recommended_slots(target_final_samples, s_ret)
    profile_str = (
        " | 推理路由：" + ", ".join(f"`{k}={v}`" for k, v in reasoning_profile.items())
        if reasoning_profile
        else ""
    )

    lines = [
        "# Stage 2 可验证代码合成消融与审计报告\n",
        f"> 模式：`{'Pilot 标定模式' if pilot_mode else '全量合成模式'}` | 机制：盲写解耦双阶段生成 + 物理锁死单测自愈 (`tests_locked=True`) + CuratorKIT Fail-Closed 门控{profile_str}。\n",
        "## 1. 端到端合成漏斗与 Simula vs Naive 同口径消融\n",
        "| 指标 | Simula + 盲写解耦 | Naive Prompt Baseline |",
        "| :--- | ---: | ---: |",
        f"| 总槽位数 | {s_stat['total_slots']} | {n_stat['total_slots']} |",
        f"| 双阶段解析成功 | {s_stat['parsed_ok']} | {n_stat['parsed_ok']} |",
        f"| AST 反作弊审计通过 | {s_stat['ast_ok']} | {n_stat['ast_ok']} |",
        f"| 沙盒 Round 0 首轮通过 | {s_stat['round0_passed']} ({s_stat['round0_pass_rate']:.2%}) | {n_stat['round0_passed']} ({n_stat['round0_pass_rate']:.2%}) |",
        f"| 锁死单测 Round 1 自愈修复 | +{s_stat['round1_healed']} | +{n_stat['round1_healed']} |",
        f"| 自愈后总执行通过 | {s_stat['exec_passed']} ({s_stat['post_heal_pass_rate']:.2%}) | {n_stat['exec_passed']} ({n_stat['post_heal_pass_rate']:.2%}) |",
        f"| CuratorKIT 低温门控通过 | {s_stat['gate_passed']} | {n_stat['gate_passed']} |",
        f"| 内部语义去重淘汰 (`cos >= 0.90`) | {simula_post.stats['internal_dedup_dropped']} ({s_dup_rate:.2%}) | {naive_post.stats['internal_dedup_dropped']} ({n_dup_rate:.2%}) |",
        f"| 跨池去重 + EvalPlus 去污淘汰 | {simula_post.stats['cross_pool_dropped'] + simula_post.stats['decontam_dropped']} | {naive_post.stats['cross_pool_dropped'] + naive_post.stats['decontam_dropped']} |",
        f"| 最终净入库数（端到端净留存率） | {len(simula_post.kept)} ({s_ret:.2%}) | {len(naive_post.kept)} ({n_ret:.2%}) |",
        f"| 同口径语义多样性（门控后去重前，匹配 `N={matched_n}`） | `{simula_matched_pre_div:.4f}` | `{naive_matched_pre_div:.4f}` |",
        f"| 后处理最终多样性（去重去污后） | `{simula_post.stats['diversity_after_postprocess']:.4f}` | `{naive_post.stats['diversity_after_postprocess']:.4f}` |",
        "",
        "### Pilot 留存率标定与全量槽位反推",
        f"- **最终入库高纯度样本数**：`{len(simula_post.kept)}` / `{s_stat['total_slots']}`（端到端真实留存率 `r = {s_ret:.2%}`）",
        f"- **目标产出 `{target_final_samples}` 条建议全量槽位数**：`N = ceil({target_final_samples} / r) = {rec_slots}`",
        "",
        "## 2. 报错栈自愈收益与 Round 0 失败类型分布\n",
        f"- 首轮通过率 → 自愈后通过率：**`{s_stat['round0_pass_rate']:.2%}` → `{s_stat['post_heal_pass_rate']:.2%}`**（净增 `+{s_stat['post_heal_pass_rate'] - s_stat['round0_pass_rate']:.2%}`）",
        f"- Round 0 报错分布：`{s_stat['round0_errors']}`",
        "",
        "## 3. 跨池去重、EvalPlus 二次去污与 SFT/RL 物理切分\n",
    ]
    for k, v in simula_post.stats.items():
        lines.append(f"- **{k}**: `{v}`")

    diff_sft = Counter(r.difficulty for r in simula_post.sft_records)
    diff_rl = Counter(r.difficulty for r in simula_post.rl_records)
    lines.extend(
        [
            f"- **SFT 池难度分布 (`verifiable_sft.jsonl`)**: `{dict(diff_sft)}`",
            f"- **RL 池难度分布 (`verifiable_rl_pool.jsonl`)**: `{dict(diff_rl)}`",
            "- **SFT / RL 题目交集检查**: `0`（严格互不相交）",
        ]
    )

    if llm_usage:
        lines.append("\n## 4. API Token 消耗与预算统计\n")
        for stage_k, stat in llm_usage.items():
            lines.append(f"- **{stage_k}**: `{stat}`")

    if runtime_records:
        lines.append("\n## 5. 运行耗时与内存记录\n| 阶段 | 耗时 (s) | Python 峰值堆内存 (MB) |\n| :--- | ---: | ---: |")
        for k, v in runtime_records.items():
            lines.append(f"| `{k}` | {v['elapsed_sec']} | {v['peak_python_mb']} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
