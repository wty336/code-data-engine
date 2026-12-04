# 报告 03：向量抽取（3A）、质量分类器蒸馏（3B）、L3 全量、流式去污（3D）与 bits-per-byte（3E）

> 2026-12-04 在 16 vCPU / 96 GB / RTX 4090 上实测。原始 JSON 见
> `reports_scale/03*.json`，上游链路见 [报告 02](02_dedup_scale_and_v1_benchmark.md) 与
> [M3 完成记录](../docs/superpowers/records/2026-12-03-m3-completion-record.md)。

## 1. 留存漏斗

| 阶段 | 文档数 | 相对上一阶段 | 相对 Stage 0 |
| :--- | ---: | ---: | ---: |
| Stage 0 摄入 | 3,000,000 | — | 100% |
| Stage 1 六级清洗 | 2,734,673 | 91.2% | 91.2% |
| L1 精确去重 + 仓库截断 | 2,532,038 | 92.6% | 84.4% |
| L2 外存 MinHash | 2,243,656 | 88.6% | 74.8% |
| **3B 质量过滤（底部 25%）** | **1,682,742** | **75.0%** | 56.1% |
| 3C L3 语义去重 | 1,478,665 | 87.9% | 49.3% |
| **3D 去污（与 L3 交集后）** | **1,473,972** | **99.7%** | **49.1%** |

**最终交付 1,473,972 条**（Python 643,921 / JS 482,934 / C++ 347,117）。

## 2. 3A 向量抽取（`BAAI/bge-small-en-v1.5`，GPU）

| 语言 | 文档数 | docs/s | 耗时 | 向量分片 | 磁盘 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| python | 923,588 | 936.71 | 16.6 min | 64 | 677 MB |
| javascript | 742,939 | 934.65 | 13.4 min | 64 | 545 MB |
| cpp | 577,129 | 910.57 | 12.2 min | 64 | 424 MB |
| **合计** | **2,243,656** | **~918** | **42.2 min** | 192 | **1.7 GB** |

- 向量以 `float16` 存储（384 维），读回后 cast 到 float32 再做点积。
- **1:1 分片映射**：`emb/<lang>/shard_XXXXX.parquet` 与 `l2/<lang>/part-*/shard_*.parquet`
  逐片对应，全局索引连续；续跑按分片粒度（`kill -9` 只损失在飞分片）。
- 冒烟 2,000 条时 743.73 docs/s（截断到 2,048 字符），全量 910–937 docs/s —— 全量更高，
  因为短文件比例更大。
- 耗时口径说明：表中 `docs/s` 取 `run_local_embed` 实测编码吞吐，而 `耗时` 为对应运行的墙钟时间（含模型加载与分片提交；按总墙钟 42.2 min 折算整体端到端约 886 docs/s，纯编码加权约 929 docs/s）。

## 3. 3B 教师蒸馏

### 3.1 教师打分

| 项 | 值 |
| :--- | :--- |
| 主模型 | `dfmodel`（OpenAI 兼容网关 `litellm.infox-med.com`） |
| 抽样 | 7,500 条（python 3,000 / javascript 2,500 / cpp 2,000） |
| 成功 / 跳过 / 失败 | **7,500 / 2,816 / 0**（2,816 为二次续跑命中缓存的跳过数，最终 7,500 条全部齐备） |
| 实际花费 | **¥16.47**（预算上限 ¥45，未熔断） |
| 双打分模型 | `gmodel`（GLM，同 URL 同密钥），150 条 |

**教师信度（150 条双打分）**：Cohen's κ（二次加权）**0.746**、Spearman **0.746**、
完全一致率 **68.7%** —— 属于「强一致」，可用于蒸馏。

### 3.2 OOF 蒸馏（GroupKFold 按 repo 切折，LGBM + Ridge 各半）

| 语言 | n | Spearman | MAE | F1@4.0 |
| :--- | ---: | ---: | ---: | ---: |
| python | 3,000 | **0.584** | 0.508 | 0.000 |
| javascript | 2,500 | **0.619** | 0.503 | 0.000 |
| cpp | 2,000 | **0.537** | 0.534 | 0.004 |
| 合计 | 7,500 | — | — | 预测均值 2.719 |

**F1 ≈ 0 是真实结果，不是 bug**：教师分 ≥4.0 的样本只占 13.8%，而集成模型的预测集中在
2.7 附近（P90 ≈ 3.3），阈值 4.0 上几乎没有正例。**排序能力（Spearman 0.54–0.62）可用，
但"绝对分 ≥4 才算高质量"这个硬阈值在本模型上不成立** —— 报告 03 的结论以此为准，
下游若要"高分池"应按分位数选，不要按绝对分。

### 3.3 分语言阈值与留存（底部 25% 分位 + 底线 2.2）

| 语言 | P10 | P25 | P50 | P75 | P90 | 阈值（=P25） | 留存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| python | 2.00 | 2.43 | 2.81 | 3.07 | 3.28 | **2.4312** | 75.0% |
| javascript | 1.83 | 2.25 | 2.65 | 2.94 | 3.14 | **2.2541** | 75.0% |
| cpp | 2.25 | 2.70 | 3.03 | 3.27 | 3.46 | **2.6992** | 75.0% |

`floor=2.2` 未生效（三个分位阈值都高于它）—— 这符合预期：**floor 是抬高门槛的**，
真正防"清空某语言"的是 `retention_by_lang` 告警（本轮三语言均 75%，无告警）。

## 4. 3C L3 全量 SemDeDup（K-Means 1024 簇，阈值 0.92）

| 语言 | 输入（3B 保留） | 保留 | 删除率 | 耗时 | 簇统计 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| python | 692,691 | 647,165 | 6.6% | ~47 s | k=1024 |
| javascript | 557,204 | 483,298 | 13.3% | ~38 s | k=1024 |
| cpp | 432,847 | 348,202 | **19.6%** | 32.1 s | 均值 340 条/簇，最大 1,081 |
| **合计** | **1,682,742** | **1,478,665** | **12.1%** | ~2 min | — |

- 吞吐 **13,475 docs/s**（cpp）。
- **质量分注入生效**：簇内代表样本按 `quality_score` 择优，而非原始行序。
- 输出 `kept_ids.jsonl`（`doc_id/lang/cluster_id`），**不重写正文** —— M4 打包时 join 一次即可。
- **C++ 删除率最高（19.6%）**：模板/头文件写法高度同构，语义上确实更"重复"；
  这与 L2 的判断相反（C++ 的 MinHash 删除率最低 3.2%），说明 L2 抓字面、L3 抓语义。

## 5. 3D 流式去污（N-gram 倒排 + 语义双信号，`mode=any`）

题库：`HumanEval+` 164 + `MBPP+` 378 + `LiveCodeBench` 175 + `MultiPL-E`（js/cpp 各 161+397）。

| 语言 | 文档数 | 删除 | 删除率 | N-gram 命中 | 语义命中 | 耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| python | 923,588 | 4,723 | **0.511%** | 3,785 | 986 | 123 s |
| javascript | 742,939 | 479 | 0.065% | 446 | 33 | 78 s |
| cpp | 577,129 | 2,254 | 0.391% | 699 | 1,557 | 83 s |
| **合计** | **2,243,656** | **7,456** | **0.332%** | 4,930 | 2,576 | 284 s |

**按题库归因**：python 主要命中 `LiveCodeBench` 2,198 与 `HumanEval+` 2,025；
js 命中 `humaneval_js` 454；cpp 命中 `humaneval_cpp` 1,944（cpp 的语义命中 1,557 远超 ngram 699，
说明存在**改写过的翻译稿**，这正是双信号的价值）。

**阈值敏感性**（语义单信号命中数）：

| 语言 | 0.80 | 0.85 | 0.90 |
| :--- | ---: | ---: | ---: |
| python | 8,797 | 986 | 70 |
| javascript | 505 | 33 | 1 |
| cpp | 28,064 | 1,557 | 4 |

cpp 在 0.80 有 28,064 条 —— 这类"宽松阈值下大面积命中"正是**不能用单一阈值一刀切**的证据；
0.85 是规范值，0.90 几乎不命中。

**与 3C 的交集**：7,456 条中被 L3 保留的只有 4,693 条（python 3,244 / js 364 / cpp 1,085），
故最终再降 4,693 条。

## 6. 3E bits-per-byte（`Qwen/Qwen2.5-Coder-1.5B`，留出 repo 10%）

**配对比较（同一批 doc_id，原文 → 清洗后；表内 `Δ = before − after`，正数表示清洗后更低）**

| 语言 | 配对文档 | bpb 原文 | bpb 清洗后 | Δ (before−after) | 95% CI（repo 重采样） |
| :--- | ---: | ---: | ---: | ---: | :--- |
| python | 120 | 0.2777 | 0.2780 | **−0.000249** | [−0.000569, +0.000000] 不显著 |
| javascript | 120 | 0.3124 | 0.3126 | **−0.000133** | [−0.000405, +0.000000] 不显著 |
| cpp | 120 | 0.2454 | 0.2457 | **−0.000278** | [−0.000838, +0.000004] 不显著 |

**结论：本项目的清洗是保守的（Stage 0 已剥离元数据前缀，Stage 1 只做空白归一化、不重写正文），
所以"同一篇文档清洗前后"的 bpb 几乎不变（相对差 0.04%–0.11%，CI 均含 0）。这是设计选择，不是缺陷。**

**分布比较（独立抽样：原始池 vs 过滤后池，每语言 400 条；表内 `Δ = after − before`，负数表示过滤后更低/更好）**

| 语言 | bpb 原始池 | bpb 过滤后 | Δ (after−before) | Δ% | 95% CI | 显著 |
| :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| python | 0.3335 | 0.2884 | −0.0450 | **−13.5%** | [−0.0823, −0.0095] | ✅ |
| javascript | 0.3921 | 0.3079 | −0.0842 | **−21.5%** | [−0.1319, −0.0449] | ✅ |
| cpp | 0.2695 | 0.2360 | −0.0335 | **−12.4%** | [−0.0606, −0.0061] | ✅ |

**三语言全部显著下降（bootstrap CI 不含 0）**，符合 spec 验收项 6 的要求。
模型与版本：`Qwen2.5-Coder-1.5B`、transformers 版本写入 JSON、`--model-path` 可替换。

## 7. 已知限制

| # | 限制 | 说明 |
| :--- | :--- | :--- |
| 1 | **F1@4.0 ≈ 0** | 教师分 ≥4 仅 13.8%，预测集中在 2.7；排序可用、绝对阈值不可用。下游选"高分池"应按分位数 |
| 2 | **bpb 的"清洗"口径** | 配对比较几乎为 0 是因为我们不重写正文；显著下降来自**过滤**（分布比较）。两者都必须在报告里分开写，不能混引 |
| 3 | **3D 在 L2 语料上跑** | 与 `emb/` 1:1 对齐；之后用 `kept_ids ∩ ¬removed` 与 L3 合成最终集（已做）。若在 `scored/` 上直接跑会因行数变少而错配（代码已加 1% 缺失率守卫） |
| 4 | **教师重复调用** | 两次启动共 12,182 次调用（唯一 doc_id 7,500），多花约 ¥5；续跑去重按 `id` 生效，但首次中断仍会产生重复计费 |
| 5 | **3E 抽样粒度** | 过滤后池取「前 8 个分片 × 400 条/语言」；原始池按语言过滤后取同样条数。分片顺序即语言顺序，已显式按语言过滤（否则会出现跨语言比较） |
| 6 | **Ray 路径** | 见 §8 |
| 7 | **L3 不重写正文** | 只产出 `kept_ids.jsonl`；M4 打包时 join。因此 `scored/` 里仍含 L3 已删文档（体积 2.9 GB） |

## 8. Ray Data 对照（验收 4a 的异构流水线部分）

cpp 语言、单 GPU actor、`map_batches`（CPU 侧过滤+截断 → GPU 编码）：

| 路径 | 文档数 | 耗时 | docs/s | 峰值 RSS | 分片数 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 本地单进程 | 577,129 | 732 s（12.2 min） | 910.57 | ~1.76 GB（VmHWM） | 64 |
| **Ray Data（1 actor）** | 577,129 | **620.5 s** | **930.12** | **499 MB**（驱动进程） | 289 |

- Ray 路径 **吞吐 +2.1%、驱动进程峰值内存 −72%**（499 MB vs 1.76 GB）—— 内存优势来自
  「边算边写、不把整语料堆在驱动里」，吞吐受 CPU 侧文本准备限制（GPU 利用率观测在
  19–79% 间波动，未逐秒采样）。
- **环境坑**：ray 2.60 的 `path_util` 依赖 `fsspec.implementations.http.HTTPFileSystem`，
  `aiohttp` 缺失时该名字不存在 → `ImportError`，装 `aiohttp` 后恢复。
- Ray 输出分片数由 Ray 决定（289），与本地路径的 64 不同 —— **不能拿两者直接做逐分片对比**，
  只能比吞吐/内存。

## 9. 复现命令

```bash
# 3A（三语言，GPU）
for lang in python javascript cpp; do
  python scripts/run_scale_stage.py --stage 3 --only embed \
    --stage1-dir data/scale/dedup/l2/$lang --emb-dir data/scale/dedup/emb/$lang \
    --embed-device cuda --embed-batch-size 256
done

# 3B（抽样 → 打分 → 双打分 κ；再 score → apply）
python scripts/run_scale_stage.py --stage 3 --only teacher \
  --teacher-sample 3000,2500,2000 --teacher-budget 45 --teacher-double 150 \
  --teacher-double-model gmodel --teacher-concurrency 24
python scripts/run_scale_stage.py --stage 3 --only score
python scripts/run_scale_stage.py --stage 3 --only apply \
  --quality-bottom-quantile 0.25 --quality-floor 2.2

# 3C（每语言一次）
python scripts/run_scale_stage.py --stage 2 --only l3 --langs python --shards-per-lang 24 \
  --l3-emb-dir data/scale/dedup/emb/python --l3-quality-dir data/scale/dedup/scored/python \
  --l3-kept-out data/scale/dedup/l3/python --semdedup-clusters 1024 --semdedup-threshold 0.92

# 3D（每语言一次，题库在 data/benchmarks/）
python -m src.scale.stream_decontam --corpus-dir data/scale/dedup/l2/python \
  --emb-dir data/scale/dedup/emb/python --langs python --mode any --threshold 0.85 \
  --removed-out data/scale/dedup/decontam/python/removed.jsonl \
  --out reports_scale/03d_decontam_python.json

# 3E（配对 + 分布两种口径）
python -m src.scale.bpb_eval --after data/scale/dedup/scored/python \
  --before data/scale/stage0_3m_clean --model-path Qwen/Qwen2.5-Coder-1.5B \
  --per-lang 120 --out reports_scale/03e_bpb_python.json
python -m src.scale.bpb_eval --unpaired --after data/scale/dedup/scored/python \
  --before data/scale/stage0_3m_clean --per-lang 400 --limit-shards 8 \
  --model-path Qwen/Qwen2.5-Coder-1.5B --out reports_scale/03e_bpb_unpaired_python.json
```
