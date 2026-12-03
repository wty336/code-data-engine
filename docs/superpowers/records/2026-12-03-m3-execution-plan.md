# M3 执行计划：向量抽取（3A）与质量分类器蒸馏（3B）

> 状态：**3A/3B 代码与离线单测已完成（60 条），云端未跑真实规模**。本文档回答一个问题：
> **M2 还在服务器上跑，M3 能不能先写？** 答案是能，而且 3A 本来就是 M2 的前置。
> 上游产出见 [M1 完成记录](2026-12-03-m1-completion-record.md)、[M2 完成记录](2026-12-03-m2-completion-record.md)。

## 1. 为什么可以先做：依赖矩阵

M3 的四个子模块对「M2 结果」的依赖程度完全不同。区分标准只有一条：
**代码依赖的是「契约」还是「数据」**。契约（`schemas.py` 的 11 列、`sharded_io` 的
`.done` 语义、`semdedup_faiss.load_embeddings` 的 4 列向量布局）在 M1 就已冻结并有测试，
所以先写代码不会返工；只有**数字**要等数据。

| M3 子模块 | 依赖什么 | 现在能否写代码 | 现在能否出数字 |
| :--- | :--- | :---: | :--- |
| **3A 向量抽取（本地 CPU/GPU）** | Stage 1 分片契约；**M2 的 L3 反而在等它** | ✅ 已完成 | 可用 V1 `24,497` 条或 L2 幸存池先跑 |
| **3A 向量抽取（Ray + GPU）** | 需要 GPU 机空闲、L2 输出路径 | ✅ 已完成 | ❌ 等 M2/L2 跑完 |
| **3B 教师抽样** | 需要 L2/L3 幸存池才能抽 2,400 条 | ✅ 已完成（含分层逻辑） | ❌ 等幸存池 |
| **3B 教师打分** | 需要 API key + ¥25 预算 | ✅ 已完成（断点续传 + 预算熔断） | ❌ 等预算与池子 |
| **3B OOF 蒸馏与指标** | 需要教师标签 | ✅ 已完成（合成标签已验证） | ❌ 等教师标签 |
| **3B 全量打分与回写** | 需要 embedding + `ast_metrics_json` | ✅ 已完成 | ❌ 等前两步 |
| **3C L3 SemDeDup** | = M2 的 `semdedup_faiss.py` | ✅ 已有 | ❌ 等 3A 向量 |
| **3D 流式去污** | 独立于 M2（只需 bench 集） | ❌ 未开始 | ❌ |
| **3E bits-per-byte** | 基座模型待定（D3） | ❌ 未开始 | ❌ |

**关键结论**：`semdedup_faiss` 的输入就是 3A 产出的向量分片。M2 的步骤 4（L3）在服务器上
跑到最后一步时，**必须**先有 embedding —— 所以 3A 不是「并行抢跑」，而是**解 M2 的堵**。
其余 3B 部分则是真正可以离线并行的工作。

## 2. 验收口径（对应 spec §1.2 验收项 4）

| 要求 | 本次如何落地 | 状态 |
| :--- | :--- | :--- |
| Ray Data CPU+GPU 流水线 `docs/s`、GPU 利用率、背压峰值 RSS | `run_ray_embed` 返回 `docs/s`、`peak_rss_mb` 与 Ray 自带 `ds.stats()`；本地路径同口径 | 代码 ✅ / 数字待跑 |
| 3 语言 OOF 分类器分语言 5 折 Spearman/MAE/F1 | `make_oof_predictions` + `evaluate_quality_by_lang` | 代码 ✅ / 数字待跑 |
| 清洗前后质量分分布右移 | `summarise_scores` 给 P10/P25/P50/P75/P90；`apply_quality_scores` 给留存率 | 代码 ✅ / 数字待跑 |
| 教师信度：100 条双打分 Cohen's κ / Spearman（D5） | `double_score_agreement`（κ 用二次加权，0↔1 与 0↔5 不等价） | 代码 ✅ / 数字待跑 |
| EvalPlus + LiveCodeBench + MultiPL-E 流式去污 | 3D，未开始 | ❌ |

## 3. 模块现状

| 模块 | 行数 | 单测 | 说明 |
| :--- | ---: | ---: | :--- |
| `src/scale/ray_embed_score.py` | 1,425 | **60** | 3A 文本准备/编码/分片/本地路径/Ray 路径 + 3B 特征/OOF/教师打分/阈值/回写 |
| `tests/test_scale_embed_score.py` | 710 | — | 假编码器 + 假教师 backend，不下载模型、不连 API |
| 驱动 `--stage 3` | +110 | 1 | `run_local_embed` / `run_ray_embed` 编排，空目录**先报错再加载模型** |

本地验证（Windows，`cde-data` 环境）：

```text
pytest -q                          → 533 passed, 6 skipped
ruff check src/scale scripts tests → All checks passed
```

## 4. 已固化的口径（写进代码，不靠人记）

| # | 口径 | 为什么这样定 |
| :--- | :--- | :--- |
| 1 | 输入文本 = `content` 头部，**不是** V1 的 `instruction` | V2 预训练语料没有 instruction 列；V1 对比在 `benchmark_v1_vs_v2` 里做，不能混表 |
| 2 | 截断按**字符预算 2,048**（≈512 token 上界），传 tokenizer 则按真 token | 273 万条逐条 tokenizer 是额外 CPU 阶段且与 GPU 抢资源；bge 内部还会再截一次 |
| 3 | 向量落 **float16 list**，4 列 `doc_id/lang/embedding/quality_score` | 2.73 M × 384 × 2 B ≈ 2.1 GB；列名是 `load_embeddings` 的隐式契约，已用测试钉死 |
| 4 | 向量必须有限，NaN/维度不符**在写盘前抛异常** | NaN 会让 `cos >= threshold` 恒 False → 去重静默失效且不报错 |
| 5 | 本地路径 **1:1 分片对齐**（输入索引 = 输出索引） | 续跑只看 `.done`；3B 可逐分片 join `ast_metrics_json`，不必建 2.7 M 条索引 |
| 6 | 质量特征从 `ast_metrics_json` **读**，不重解析 tree-sitter | Stage 1 已解析并落盘；重解析等于让 273 万条再付一遍开销 |
| 7 | OOF **按仓库 GroupKFold**，仓库缺失才退化为随机 KFold | 同仓库文件近重复，随机折会让指标虚高（与 V1「无泄漏」承诺等价） |
| 8 | F1 正类固定 `label >= 4`；阈值按语言分位 + `floor=2.2` | 自适应阈值让 F1 好看但不可比；全局阈值会把 C++ 整种语言清空 |
| 9 | `limit_rows` 与 `resume=True` **禁止组合** | 只编码前 N 行却写 `.done`，续跑会把残缺分片当完成，剩余行永久丢失 |
| 10 | Ray 路径不保证 1:1，`score_shards` 会**明确拒绝** | 静默错 join 比报错危险得多 |

## 5. 执行步骤

### 步骤 1：3A 本地向量（给 M2 的 L3 喂数据，CPU 即可）

```bash
# 先在 V1 的 24,497 条或 L2 幸存池上验证通路（几分钟）
python scripts/run_scale_stage.py --stage 3 --langs python \
  --stage1-dir data/scale/dedup/l2 --emb-dir data/scale/dedup/emb

# 再把 L3 接上（M2 步骤 4）
python scripts/run_scale_stage.py --stage 2 --only l3 \
  --stage1-dir data/scale/stage1_3m_v2 --dedup-dir data/scale/dedup \
  --l3-emb-dir data/scale/dedup/emb --semdedup-threshold 0.92
```

预期：bge-small 在 4090 上 **819 docs/s**（M2 记录 §4 实测），273 万条约 56 分钟；
CPU 上会慢一个量级，所以先小池验通路。

### 步骤 2：3A 全量 Ray + GPU（等 GPU 机空闲）

```bash
python scripts/run_scale_stage.py --stage 3 --embed-ray --embed-actors 1 \
  --stage1-dir data/scale/stage1_3m_v2 --emb-dir data/scale/dedup/emb_ray
```

注意：Ray 路径重分区，**不能**直接接 3B 的逐分片打分；要打分就用本地路径重跑，
或先按 `doc_id` 重排（未实现，见风险表）。

### 步骤 3：3B 教师抽样与打分（预算 ¥25）

```python
rows = list(iter_shard_rows(l3_kept_dir))           # 幸存池
sample = stratified_teacher_sample(rows, per_lang={"python": 1200, "javascript": 600, "cpp": 600})
score_teacher_pool(sample, backend=OpenAICompatibleBackend(...),
                   output_path=Path("data/scale/teacher/scores.jsonl"), max_budget_rmb=25.0)
# D5：100 条双打分
double_score_agreement(load_teacher_scores(first), load_teacher_scores(second))
```

### 步骤 4：3B OOF 蒸馏 → 全量打分 → 阈值回写

```python
features = build_feature_matrix(matrix, metrics, langs)
report = make_oof_predictions(features, labels, langs=langs, groups=repos)
model = train_quality_model(features, labels)
scores = score_shards(stage1_dir, emb_dir, model)
thresholds = calibrate_language_thresholds(scores.by_lang, bottom_quantile=0.25)
apply_quality_scores(stage1_dir, cleaned_dir, scores=scores.scores, thresholds=thresholds)
```

### 步骤 5：报告 03

```text
reports_scale/03_embedding_and_quality_classifier.md
  1. 3A 吞吐：docs/s、GPU 利用率、峰值 RSS（Ray stats + 本地对照）
  2. 3B 分语言 OOF：Spearman / MAE / F1，附 5 折方差
  3. 教师信度：100 条双打分 κ（二次加权）/ Spearman / 完全一致率
  4. 清洗前后质量分分布（P10–P90）与分语言留存率
  5. 偏差与限制：模型选择（bge vs jina-code 的 0.29 Jaccard）、阈值敏感性
```

## 6. 风险清单

| 风险 | 概率 | 应对 |
| :--- | :---: | :--- |
| 4090 上 bge 吞吐达不到 819 docs/s（float16 路径/驱动差异） | 中 | 先用 1 万条测 `docs/s` 再报全量；报告只写实测值 |
| Ray `map_batches` 构造函数参数在 ray 版本间漂移 | 中 | `run_ray_embed` 只在云端跑；本地 CI 用 `importorskip` 跳过，失败时先看 `ds.stats()` |
| 教师分与 OOF 预测的分布不匹配（教师偏严） | 中 | 报告同时给 OOF Spearman 与「阈值下留存率」，不把 F1 当唯一结论 |
| 分语言阈值导致某语言被清空 | 中 | `floor=2.2` 兜底；报告列出各语言实际阈值与留存率 |
| Ray 路径与 3B 逐分片 join 不兼容 | 已确认 | `score_shards` 明确报错；要么用本地路径，要么后续加按 doc_id 重排 |

## 7. 待确认

1. **全量 embed 用哪条路径**：本地 1:1（可续跑、可打分、56 分钟）还是 Ray（能吃满 GPU 但
   300 万条要重分区）？建议先本地，Ray 作为「异构流水线」的对照实验再跑一次。
2. **教师打分的后端**：沿用 `DEEPSEEK_API_KEY`（`src/common/async_llm.py` 默认）还是换更便宜的
   模型？预算 ¥25 按 2,400 条 × 1 次 + 100 条 × 1 次估算足够。
3. **3E 的基座模型**：spec 写「模型待定」，需要先定才能算 bits-per-byte。
