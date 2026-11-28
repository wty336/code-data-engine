from __future__ import annotations

from pathlib import Path
from typing import Any

from src.curation.cleaning_funnel import CleaningResult
from src.curation.decontamination import DecontamResult
from src.curation.dedup import DedupResult
from src.curation.quality_classifier import ClassifierFilterResult


def write_all_stage1_reports(
    report_dir: Path,
    clean_res: CleaningResult,
    dedup_res: DedupResult,
    clf_res: ClassifierFilterResult,
    decontam_res: DecontamResult,
    runtime_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Curation funnel report
    p_funnel = report_dir / "curation_funnel.md"
    lines = [
        "# Stage 1 数据清洗漏斗与误杀审计报告\n",
        f"> 注：Step 1 粗筛后深拷贝快照出 `{len(clean_res.python_dirty_pool)}` 条纯 Python 原始脏池（`raw_python_dirty_pool.parquet`），专供 `Exp 1 / Exp 1'` 无语言混杂抽样。\n",
        "| 阶段算子 | 输入条数 | 保留条数 | 淘汰条数 | 淘汰率 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for st in clean_res.funnel_steps:
        lines.append(f"| `{st.rule_name}` | {st.input_count} | {st.kept_count} | {st.dropped_count} | {st.drop_rate:.2%} |")
    if runtime_records:
        lines.append("\n## 运行耗时与内存记录\n| 阶段 | 耗时 (s) | Python 峰值堆内存 (MB) |\n| :--- | ---: | ---: |")
        for k, v in runtime_records.items():
            lines.append(f"| `{k}` | {v['elapsed_sec']} | {v['peak_python_mb']} |")
    lines.append("\n## 淘汰样本抽样（供人工核验 20 条误杀率）\n")
    for idx, row in enumerate(clean_res.dropped_audit[:20], 1):
        lines.append(f"- **#{idx} [{row['rule_name']}]** `{row['id']}` ({row['source']}): {row['instruction_preview'].replace(chr(10), ' ')}")
    p_funnel.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["curation_funnel"] = p_funnel

    # 2. Dedup report (with threshold sensitivity table)
    p_dedup = report_dir / "dedup_report.md"
    d_lines = ["# Stage 1 三级渐进去重统计报告\n"]
    for k, v in dedup_res.stats.items():
        d_lines.append(f"- **{k}**: `{v}`")
    d_lines.append("\n## L3 语义去重阈值敏感性扫描表\n| 余弦阈值 | 淘汰条数 | 淘汰率 |\n| ---: | ---: | ---: |")
    for r in dedup_res.sensitivity_table:
        d_lines.append(f"| {r['threshold']:.2f} | {r['dropped_count']} | {r['drop_rate']:.2%} |")
    d_lines.append("\n## 去重命中样例\n")
    for ex in dedup_res.duplicate_examples[:15]:
        d_lines.append(f"- `{ex}`")
    p_dedup.write_text("\n".join(d_lines) + "\n", encoding="utf-8")
    paths["dedup_report"] = p_dedup

    # 3. Classifier distill report
    p_clf = report_dir / "classifier_distill.md"
    c_lines = [
        "# Stage 1 无泄漏轻量质量分类器蒸馏报告\n",
        "> 注：2,000 条已标注样本严格使用 5 折 OOF 预测分，仅未标注样本使用全量拟合模型预测分，杜绝 in-sample 泄漏。\n",
    ]
    for k, v in clf_res.cv_metrics.items():
        c_lines.append(f"- **{k}**: `{v}`")
    p_clf.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
    paths["classifier_distill"] = p_clf

    # 4. Decontamination report (with threshold sensitivity table)
    p_dec = report_dir / "decontamination_report.md"
    dec_lines = [
        "# Stage 1 EvalPlus (HumanEval+ / MBPP+) 双模去污报告\n",
        "> 注：本去污管线刻意不触碰独立 Holdout 基准 `LiveCodeBench`，确保下游泛化评测无构造偏差。\n",
    ]
    for k, v in decontam_res.stats.items():
        dec_lines.append(f"- **{k}**: `{v}`")
    dec_lines.append("\n## 语义去污阈值敏感性扫描表\n| 余弦阈值 | 命中条数 | 命中率 |\n| ---: | ---: | ---: |")
    for r in decontam_res.sensitivity_table:
        dec_lines.append(f"| {r['threshold']:.2f} | {r['semantic_hits']} | {r['hit_rate']:.2%} |")
    dec_lines.append("\n## Top 相似度审计表\n| Sample ID | Benchmark Task | N-gram 命中 | Max Cosine | 是否拦截 |")
    dec_lines.append("| :--- | :--- | :---: | ---: | :---: |")
    for r in decontam_res.top_audit_rows:
        dec_lines.append(f"| `{r['sample_id']}` | `{r['matched_task']}` | {r['ngram_hit']} | {r['max_cosine']:.4f} | {r['dropped']} |")
    p_dec.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")
    paths["decontamination_report"] = p_dec

    return paths
