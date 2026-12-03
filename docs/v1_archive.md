# Code-Data-Engine V1 归档清单（Post-Training Ablation Freeze）

> **归档日期**：2026-12-03  
> **Git 冻结锚点**：分支 `archive/v1-posttrain` · 标签 `v1.0-posttrain-ablation`  
> **测试基线**：`conda run -n cde-data pytest -q` → `130 passed, 1 skipped`（`48.19s`）

---

## 1. V1 归档范围与成果快照

V1 完成了从多源 Python 后训练语料清洗、可验证合成到单卡 A800 11 组严格因果消融与统计审计的完整闭环，现正式封板，后续不在 V1 模块上继续调参训练：

* **Stage 1（`src/curation/`）**：60,000 原始样本摄入 → 27,258 纯 Python 脏池 → AST 漏斗清洗（24,497）→ 三级去重（18,957）→ OOF 质量分类器蒸馏（2,000 教师标注）→ EvalPlus 双模去污（11,870 留存）。
* **Stage 2（`src/synthesis/`）**：2-wave Simula 分类树 + 盲写解耦 + 物理锁死单测沙盒自修复 + CuratorKIT 门控，严格互不相交切分为 `verifiable_sft`（1,000）与 `verifiable_rl_pool`（1,070）。
* **Stage 3（`src/formatting/`, `src/training/`, `src/evaluation/`）**：完成 `Qwen/Qwen3-4B-Base` ChatML/EOS 体检与 11 臂 bf16 LoRA 消融；重点产出数据质量归因结论——`Exp 1`（8K 脏数据）触发 47 例 `DangerousCodeError` 风格漂移、`Exp 2b`（1K 清洗+1K 合成+350 通用）取得 EvalPlus 542 题全场最高 `70.11%`、Pass@8 审计揭示 `62.1%`（665/1,070）合成题落入 0/8 无梯度区。

---

## 2. 目录归档与保留位置说明

为了保证在不丢失任何历史结果的前提下干净开展 **V2（`src/scale/` 大规模多语言预训练数据引擎）**，文件按以下规则分类归档：

### A. 保留在原位的 V1 正式核心资产（只读封板，供 V2 回归对照与下游消费）
* **代码与配置**：`src/common/`、`src/curation/`、`src/synthesis/`、`src/formatting/`、`src/training/`、`src/evaluation/`、`configs/curation.yaml`、`configs/synthesis.yaml`、`configs/experiments.yaml`、`train_configs/`、`scripts/`（现有 V1 脚本）。
* **最终量化报告（已纳入 Git）**：`reports/` 目录下全部 10 份正式报告：
  * `curation_funnel.md`、`dedup_report.md`、`classifier_distill.md`、`decontamination_report.md`
  * `synthesis_ablation.md`
  * `stage3_sanity_check.md`、`stage3_contamination_audit.md`、`stage3_pass8_audit.md`、`stage3_lcb_breakdown.md`、`stage3_eval_report.md`
* **最终数据产物（本地保留，供 V2 复用基准）**：
  * `data/curated/`（含 `raw_python_dirty_pool.parquet`、`real_clean_pool.parquet`、`stage1_manifest.json` 等 —— **V2 `benchmark_v1_vs_v2.py` 复用此同源数据集做去重提速回归**）
  * `data/synthesized/`、`data/formatted/`

### B. 收纳至 `archive_v1/` 的过程性 Pilot / Smoke 目录（本地保留、`.gitignore` 忽略）
为保持仓库根目录整洁，以下阶段性试跑/多波次过程目录已统一移入 `archive_v1/`（未删除任何文件）：
* `archive_v1/reports_experiments/` ← 原 `reports_pilot*`、`reports_smoke`、`reports_wave1`、`reports_wave2`
* `archive_v1/data_experiments/` ← 原 `data/curated_smoke`、`data/synth_pilot*`、`data/synthesized_wave2`、`outputs/`

---

## 3. V2 干净边界约定

后续 V2 开发严格遵循以下隔离边界（详见 [2026-12-03-code-data-engine-v2-scale-design.md](superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md)）：
1. **代码隔离**：V2 新增模块全部置于 `src/scale/`，配置置于 `configs/scale_pretrain.yaml`，入口脚本使用 `run_scale_*` / `bench_*` 命名；
2. **依赖隔离**：`PySpark`、`Ray Data`、`DataTrove`、`FAISS`、`Tree-sitter` 仅声明在 `pyproject.toml` 的 `[project.optional-dependencies] scale` 分组中，保持默认 `.[dev]` CI 零负担全绿；
3. **产物隔离**：V2 运行期大文件写入 `data/scale/`（`.gitignore` 忽略），最终压测报告写入 `reports_scale/`，不覆盖 `reports/` 与 `data/curated/`。
