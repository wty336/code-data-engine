# Code-Data-Engine 全流程技术指南：从百万级开源语料到可验证后训练闭环

> **适用读者**：首次接触本项目的开发者、面试官、合作者或需要复现某一段管线的工程师。  
> **阅读收获**：读完本文即可完整掌握项目「**为什么这样设计、数据怎么逐级流动、遇到哪些真实工程/算法坑、以及每一步拿到了什么可验证结果**」。

---

## 0. 项目现状与整体定位：两条互锁引擎、均已收口交付

**是的，项目整体已经完成阶段性闭环与收口交付**：

1. **V1 后训练数据合成与因果对齐引擎**（标签 [`v1.0-posttrain-ablation`](../docs/superpowers/specs/2026-11-28-code-data-engine-design.md)）：  
   回答「**微调与强化学习阶段的高质量可验证代码数据怎么造、怎样证明数据配比有效且不靠污染刷分**」—— 已完成指令清洗、两波次正交可验证合成、单卡 A800 80GB 严格等 token 消融实验与统计显著性评测。
2. **V2 大规模多语言预训练数据引擎**（[`src/scale/`](../docs/superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md)）：  
   按 **Route A** 完成 M0–M5 全部工程交付 —— 在单机 32 GB 内存约束与单卡 RTX 4090 上跑通 **300 万** 篇 Python / JavaScript / C++ 多语言闭环（并单独压测了 **1,336 万** 篇 60 分片全量摄入能力），产出报告 `01`–`05`、`uint32 mmap` 预训练分片、`20,000` 条高分 AST 种子包，并已将 **`1,473,972` 条** 纯净语料公开发布至魔搭社区 [**ModelScope: `wtyu336/code-data-engine`**](https://modelscope.cn/datasets/wtyu336/code-data-engine)。

### 0.1 V1 与 V2 如何咬合成一个完整故事？

```text
                    [上游开源代码 bigcode/starcoderdata]
                                      │
  ┌───────────────────────────────────▼───────────────────────────────────┐
  │ V2 大规模预训练数据引擎 (src/scale/, Python / JavaScript / C++)          │
  │                                                                       │
  │  Stage 0 流式摄入 (60片=13.36M 全量能力验证; 3.00M 确定性闭环主线)        │
  │     │  ▼  Stage 1 DataTrove 六级清洗 + 占位符归一化 (峰值 RSS 97.2 MB)    │
  │     │  ──▶ 2,734,673 (91.16%)                                         │
  │     │  ▼  Stage 2A PySpark L1 去重+仓库截断(≤20) [6GB堆溢写 17.2GiB]     │
  │     │  ──▶ 2,532,038                                                  │
  │     │  ▼  Stage 2B DataTrove 4-Stage 外存 MinHash (AST 归一化分词)     │
  │     │  ──▶ 2,243,656                                                  │
  │     │  ▼  Stage 3A/3B BGE 向量 + 教师蒸馏打分 (7500条, κ=0.746) 过滤     │
  │     │  ──▶ 1,682,742                                                  │
  │     │  ▼  Stage 3C/3D FAISS L3 语义去重 + EvalPlus/LCB/MultiPL-E 去污    │
  │     │  ──▶ 1,473,972 (49.1%) —— 并用 Qwen2.5-Coder-1.5B bpb 验证 (-12%~-22%)
  │     │                                                                 │
  │     ├──▶ 出口 A (4A 预训练): 1.685B tokens uint32 mmap (.bin/.idx)     │
  │     ├──▶ 出口 C (4C 开源数据集): ModelScope wtyu336/code-data-engine   │
  │     └──▶ 出口 B (4B 反哺种子): 20,000 条高分去重 Python AST 函数        │
  └───────────────────────────────────┬───────────────────────────────────┘
                                      │  严格对齐 CodeSample Schema
                                      ▼
  ┌───────────────────────────────────────────────────────────────────────┐
  │ V1 后训练数据合成与对齐引擎 (src/curation, synthesis, training, eval)    │
  │                                                                       │
  │  Stage 1 指令数据清洗 (60,000 原始指令 → 11,870 去重去污纯净 Python 池)    │
  │  Stage 2 Simula 两波次可验证合成 (Naive 7% → Wave1 32.6% → Wave2 51.4%) │
  │     └── 合并互不相交池 2,070 条: verifiable_sft(1,000) + rl_pool(1,070) │
  │  Stage 3 Qwen3-4B-Base 单卡 A800 严格等 token (70 steps) LoRA 因果消融  │
  │     └── Exp 0 → Exp 1(脏) → Exp 2a(洗) → Exp 2b(+合成 70.11%) → DPO/GRPO │
  │     └── EvalPlus(542) + LiveCodeBench Holdout + GSM8K/MMLU 防遗忘评测   │
  └───────────────────────────────────────────────────────────────────────┘
```

---

## 第一部分：V2 大规模预训练数据引擎（`src/scale/`）怎么做

V2 要解决的是 **真实工业级语料规模下的内存墙、O(N²) 复杂度墙与断电恢复问题**：不能把几百万条文本一次性读进 Python `list` 或 `pandas.DataFrame`，也不能用全量两两余弦矩阵去重。

### 1.1 底座设计：统一 Schema、原子续跑与零重依赖隔离

| 底座组件 | 代码位置 | 解决什么问题 |
| :--- | :--- | :--- |
| **唯一列契约** | [`src/scale/schemas.py`](../src/scale/schemas.py) | 锁定 11 列 `CodeFileRecord` Arrow Schema（`doc_id`, `lang`, `content`, `repo_name`, `repo_path`, `license`, `size_bytes`, `content_sha256`, `ast_metrics_json`, `quality_score`, `cluster_id`），杜绝上下游静默错位 |
| **原子分片与续跑** | [`src/scale/sharded_io.py`](../src/scale/sharded_io.py) | 每个 Parquet 分片先写临时文件，落盘成功再写 `.done` marker 与 SHA-256 清单。`kill -9` 强杀重跑跳过已完成分片，输出逐字节一致 |
| **依赖分层隔离** | [`pyproject.toml`](../pyproject.toml) | `datatrove`/`pyspark`/`ray`/`faiss`/`tree-sitter`/`modelscope` 全放入可选 `[scale]` 并懒加载；CI 无 GPU 环境跑 `.[dev]` 照样全绿 |

### 1.2 Stage 0：流式摄入与上游数据的 4 个真实修正

- **工具**：[`src/scale/ingest.py`](../src/scale/ingest.py)
- 从 `bigcode/starcoderdata` 拉取按语言比例抽取的 **60 / 172** 个 Parquet 分片（Python 24 / JS 20 / C++ 16）。
- **全量摄入能力压测（T3）**：实测跑通 60 片全量 **`13,365,383` 篇**（≈23 GB，Python 5.23M / JS 6.01M / C++ 2.12M），吞吐 `4,662 docs/s`，耗时 `47.8 min`，峰值 RSS 仅 `1.5 GB`。
- **实测改写口径的 4 个上游事实**（详见 [报告 01](../reports_scale/01_ingest_and_cleaning_funnel.md)）：
  1. 单文件极小（中位数 `1.9 KiB`），导致文件总数是初始估测的 **9 倍**。为在合理云端预算内打穿全链路，后续 Stage 1–4 采用「60 片每片前 5 万行 = **`3,000,000` 篇**」确定性抽样闭环。
  2. 上游 Parquet 不含 `license` 列（R1 许可证过滤规则保留单测但在该数据源上为空转，在报告中诚实标注）。
  3. 上游自带 `<KEY>` / `<PASSWORD>` / `<NAME>` / `<EMAIL>` 脱敏占位符，占比加权约 **14.2%**，会直接打断 `tree-sitter` 解析。
  4. 仓库深度很浅（平均 `<2` 个文件/仓，p99 仅 5–13），原假设「单仓 ≤500 截断」几乎空转，据此下游 L1 将上限校准为 **`20`**。

### 1.3 Stage 1：DataTrove 六级清洗 + 两轮误杀审计校准

- **工具**：[`src/scale/code_cleaner.py`](../src/scale/code_cleaner.py)、[`src/scale/tree_sitter_utils.py`](../src/scale/tree_sitter_utils.py)、[`src/scale/steps.py`](../src/scale/steps.py)
- 流水线通过 R1（尺寸/元数据）→ R2（编码/非文本过滤）→ R3（自动生成/Vendor 路径）→ R4（`tree-sitter` 语法树特征）→ R5（5-gram 重复度）→ R6（语言特定启发式 + 6 类 PII/密钥脱敏）逐级筛查，并把淘汰样本写入 `ExclusionSink`。
- **用数据否定直觉的两次校准**：
  - 第一轮抽查 60 条淘汰样本（三语言各 20），发现误杀率 **`21.67%`（13/60）**，其中 R4 `tree_sitter_error_ratio` 误杀 `5/5`，R5 `dup_5gram_ratio` 误杀 `4/7`。
  - 第二轮定向加测 80 条（R4 40 + R5 40），发现 **R4 误杀率达 `75.0%`（30/40）且阈值越严误杀越高（74% → 85% → 88% → 92%）**——原因是它把 C++ 复杂宏/模板和 JSX 判成了语法损坏；而 R5 在阈值从 `0.35` 放宽到 `0.55` 后误杀从 `42.5%` 降至 **`0% (n=8)`**。
  - **据此改掉 3 处**：① 解析前白名单 `normalise_placeholders()` 仅替占位符、不动 C++ `<T>` 且不改落盘正文；② R4 改为默认只记录入 `ast_metrics_json` 不直接淘汰（`syntax_reject=False`）；③ R5 阈值调整为 `0.55`。
- **校准后实测**：`3,000,000 → 2,734,673`（留存率 **`91.16%`**，16 worker `3,219 docs/s`，`/usr/bin/time -v` 单进程峰值 RSS **`97.2 MB`**，输出 `3.6 GB`）；真实 `kill -9` 中断续跑实现 **24/24 分片 SHA-256 逐字节一致**。

### 1.4 Stage 2：受限内存下的 L1（PySpark）与 L2（DataTrove 外存 MinHash）

详见 [报告 02](../reports_scale/02_dedup_scale_and_v1_benchmark.md)：

1. **L1 精确去重 + 仓库级截断**（[`src/scale/spark_dedup.py`](../src/scale/spark_dedup.py)）：
   - 在 **`driver.memory=6g`** 故意压低堆内存运行 PySpark 4.2：精确去重删除 `83` 条，仓库上限 `repo_max_files=20` 截断删除 **`202,552` 条（7.41%）** → `2,532,038` 条（耗时 `100.8 s`）。
   - 解析 zstd 压缩版 Spark EventLog，实测到 **11.5 GiB 单向 Shuffle、12.3 GiB 内存溢写、4.9 GiB 磁盘溢写，全程零 OOM**；同时落地「关闭 Parquet 向量化读取 + 小列决策后按 `doc_id` join 宽表」防 OOM 实践。
2. **L2 外存四阶段 MinHash**（[`src/scale/datatrove_minhash.py`](../src/scale/datatrove_minhash.py)，回退路径 [`minhash_external.py`](../src/scale/minhash_external.py)）：
   - `MinhashConfig(n_grams=5, num_buckets=14, hashes_per_bucket=8)`（112 哈希/文档），使用 Tree-sitter 标识符归一化分词（标识符→`ID`、字面量→`STR`/`NUM`、去注释）并关闭会破坏代码的文本小写归一化。
   - 移除 **`288,382` 条（11.39%）** → **`2,243,656` 条**（JS 因脚手架重复率高达 `15.42%`，C++ 仅 `3.15%`）；签名/桶/并查集全外存落盘。
   - 另实测单机 `datasketch` 内存随文档数近似线性增长（~1.4 KB/文档，50 万条 `706.7 MB`），诚实区分外存机制差异而非捏造 OOM。

### 1.5 Stage 3：异构向量抽取、OOF 质量过滤、L3 FAISS、流式去污与 bits-per-byte

详见 [报告 03](../reports_scale/03_embedding_and_quality_classifier.md)：

| 子阶段 | 模块 | 核心机制与实测结论 |
| :--- | :--- | :--- |
| **3A 向量抽取** | [`ray_embed_score.py`](../src/scale/ray_embed_score.py) | 单 RTX 4090 上用 `BAAI/bge-small-en-v1.5` 对 `2,243,656` 篇编码 384 维 `float16` 向量（`~918 docs/s`，`42.2 min`，`1.7 GB` 1:1 分片）。对比 Ray Data 单 Actor：吞吐 `+2.1%`，驱动进程峰值内存 **−72%**（499 MB vs 1.76 GB） |
| **3B 教师蒸馏** | [`ray_embed_score.py`](../src/scale/ray_embed_score.py) | 抽样 `7,500` 条交 `dfmodel` 打分（实花 **¥16.47**），其中 150 条交 `gmodel` 双打分得到二次加权 Cohen's κ = **`0.746`**（强一致）。按 `repo_name` `GroupKFold` 训练 `LGBM+Ridge` 集成，OOF Spearman 达 **0.537–0.619**（如实报告 `F1@4.0 ≈ 0` 因预测集中于 2.7，改用分语言分位数 P25 淘汰底部 25%）→ **`1,682,742` 条** |
| **3C L3 SemDeDup** | [`semdedup_faiss.py`](../src/scale/semdedup_faiss.py) | 全量 K-Means（`k=1024`，阈值 `0.92`，**按质量分优先保留簇内代表**）→ `1,478,665`（删除 12.1%，C++ 语义删除高达 19.6% 与 L2 互补）。在 V1 同源 `24,497` 条基准上相对暴力 `O(N²)` 实现 **`82.9×` 加速**（`98.50 s → 1.19 s`），保留集 Jaccard `0.9999`；与 V1 端到端同硬件回归（73.6s/48.0s vs 1.04s）保留集 Jaccard `0.8951` |
| **3D 流式去污** | [`stream_decontam.py`](../src/scale/stream_decontam.py) | 覆盖 `HumanEval+` (164) + `MBPP+` (378) + `LiveCodeBench` (175) + `MultiPL-E` JS/C++ (161+397)，采用 `10-gram` 倒排 + FAISS 语义 `0.85` 双信号 `any` 命中：224 万池拦截 7,456 条（0.332%），与 L3 交集扣减 4,693 条 → **最终净交付 `1,473,972` 条** |
| **3E bpb 验证** | [`bpb_eval.py`](../src/scale/bpb_eval.py) | 不训模型的前提下，用固定模型 `Qwen/Qwen2.5-Coder-1.5B` 在留出仓库测 `bits-per-byte`：同文档清洗前后不损害编码（配对不显著），过滤前后分布三语言均**显著下降 `−12.4% ~ −21.5%`**（bootstrap 95% CI 全不含 0） |

### 1.6 Stage 4：三出口交付（`mmap` 入训分片、V1 种子、ModelScope 数据集）

详见 [报告 04](../reports_scale/04_mmap_packing_and_seeds.md) 与 [报告 05](../reports_scale/05_dataset_card_and_release.md)：

1. **前置交集与契约对齐**（[`src/scale/final_corpus.py`](../src/scale/final_corpus.py)）：把 `l3/kept_ids.jsonl` 与 `decontam/removed.jsonl` 求差集生成 `final/` 白名单并回填 `cluster_id`，避免直接读取 `scored/` 时混入 12% L3 死文档。
2. **出口 A · 预训练 `mmap` 打包与吞吐压测**（[`mmap_packer.py`](../src/scale/mmap_packer.py)、[`scripts/bench_mmap_loader.py`](../scripts/bench_mmap_loader.py)）：
   - 按 `python 60% / js 20% / cpp 20%` 配比纳入 **`1,129,296` 篇**（含全局跨语言比例与局部采样解耦修复），经同仓路径拼接、50.03% FIM 重排（先包内再外存）、64 桶外存 Shuffle 与多进程 `Qwen/Qwen3-4B-Base` tokenizer，写出 `uint32` 定长流：**`1,685,430,272` tokens**（`411,482 × 4096` 序列，仅末尾截断丢弃 `1,695` tokens）。
   - 多 Worker `MmapTokenDataset` 随机读压测（`workers=8`）：**`651,781 tokens/sec`**（`159.13 batches/s`）。
3. **出口 B · V1 种子包反哺**（[`seed_exporter.py`](../src/scale/seed_exporter.py)）：
   - 使用多进程 `spawn` + AST 抽取出 Python 高分池（按分位数 top 20% = `score >= 2.5879`）内独立函数，经簇内配额与质量排序采样 **`20,000` 条**，覆盖 `9,999 / 10,000` 个 L3 聚类簇，导出 `python_oss_seeds.parquet` 并逐条通过 V1 `CodeSample` Pydantic 契约校验。
4. **出口 C · ModelScope 公开数据集发布**（[`modelscope_release.py`](../src/scale/modelscope_release.py)）：
   - 从 `final/` 联接 `scored/` 流式导出干净且无死文档的 **30 个 `zstd` Parquet 分片（`1,473,972` 条 / `2.39 GiB`）** + 带 YAML `configs` 的卡片 `README.md` + SHA-256 清单。
   - 通过 `HubApi` 推送至 [**ModelScope: `wtyu336/code-data-engine`**](https://modelscope.cn/datasets/wtyu336/code-data-engine)（`v1.0.0`, `MIT`, `public`），远端下载首个 Parquet 分片回读校验通过（`verified=true`）。

---

## 第二部分：V1 后训练数据合成与因果对齐引擎怎么做

V1（已封板于 Git tag `v1.0-posttrain-ablation`）的目标是：**用同一份基座（`Qwen/Qwen3-4B-Base`）、统一等 token 预算（`max_steps=70`），严格因果地验证"指令清洗 + 合成可验证题目 + DPO/GRPO"到底有没有用**。

### 2.1 Stage 1：指令语料清洗、OOF 蒸馏与零泄漏去污（`src/curation/`）

详见 [curation_funnel.md](../reports/curation_funnel.md)、[dedup_report.md](../reports/dedup_report.md)、[classifier_distill.md](../reports/classifier_distill.md)、[decontamination_report.md](../reports/decontamination_report.md)：

1. **语言隔离快照**：从 `code_alpaca`、`evol_instruct_code`、`magicoder_oss` 共扫描 `60,000` 条原始指令样本，第一步先提取纯 Python 构建 **`27,258` 条** 原始脏池快照（`raw_python_dirty_pool.parquet`），专供后续 `Exp 1 / Exp 1'` 对照，隔离「过滤出 Python」与「质量清洗」两类变量。
2. **六级 AST 清洗漏斗**：语法校验 + Stub/拒绝回复剔除 + Qwen token 长度筛 + 重复度过滤 + PII 脱敏 → **`24,497` 条**。
3. **三级渐进去重**：L1 SHA-256 (0) + L2 AST 归一化 MinHash (`1,916`) + L3 BGE 语义 (`cos >= 0.90` 删 `3,624`) → **`18,957` 条**（近邻多样性从 `0.1385` 升至 `0.1571`）。
4. **防泄漏质量蒸馏与双模去污**：2,000 条教师打分严格按 5 折 OOF（`LightGBM+TFIDF_SVD` Spearman `0.4054`），按 `2.5` 分阈值筛选至 `12,281` 条；随后对 `EvalPlus`（HumanEval+ 164 + MBPP+ 378 = 542 题）做 10-gram（命中 62）+ 语义（额外命中 349）双模去污，**不触碰 LiveCodeBench Holdout**，得到 **`11,870` 条**纯净池。

### 2.2 Stage 2：可验证盲写合成与「叶子饱和」破局（`src/synthesis/`）

详见 [synthesis_ablation.md](../reports/synthesis_ablation.md)：

- **核心闭环机制**：
  1. **盲写解耦**：先生成题目 + 单元测试；随后**隐藏参考答案视角独立写解**，防止参考解照抄测试硬编码。
  2. **AST 反作弊 + 锁死沙盒自愈**：检查静态作弊特征；将单元测试物理锁死执行，Round 0 未过则仅允许根据报错自愈修复一轮。
  3. **Fail-Closed 门控 + 跨波去重**：低温 `CuratorKIT` 语义审查后，做严格 `cos < 0.90` 语义去重与 EvalPlus 去污。
- **关键实验发现（三组消融对比）**：

| 组别 | 槽位数 | 锁死自愈效果 | 内部语义去重淘汰率 | 最终净入库（净留存率） |
| :--- | ---: | :--- | ---: | ---: |
| **Naive Prompt 基线** | 300 | — | **92.62%**（276/298 撞车） | **21**（7.00%） |
| **Simula Wave 1（27 叶子）** | 3,200 | Round 0 90.67% → 自愈后 96.83% | 61.66%（27 叶触达饱和天花板） | **1,042**（32.56%） |
| **Simula Wave 2（27 新正交叶 × 18 场景）** | 2,000 | Round 0 90.69% → 自愈后 98.20% | **40.65%**（条件空间 16× 扩容破局） | **1,028**（**51.40%**） |

- 两波次合并并做二次跨波去重（0 碰撞），获得 **`2,070` 条**独立难题，**100% 物理互不相交**切分为：
  - `verifiable_sft.jsonl`：`1,000` 条（easy 125 / medium 438 / hard 437）→ 专供 SFT；
  - `verifiable_rl_pool.jsonl`：`1,070` 条（easy 134 / medium 469 / hard 467）→ 专供 DPO / GRPO。

### 2.3 Stage 3：A800 单卡严格因果消融与防遗忘评测（`src/formatting/`, `src/training/`, `src/evaluation/`）

详见 [stage3_eval_report.md](../reports/stage3_eval_report.md)：

- **实验统一设定**：基座 `Qwen/Qwen3-4B-Base`，全程非思考 ChatML 模板与统一 EOS/loss mask 校验；所有 SFT 实验臂均锁定 **`max_steps=70` 等 token 预算**（`global_batch_size=16`），以数据构成为唯一自变量。

| 实验臂（seed=42 主表） | EvalPlus 542 题 (95% CI) | HumanEval+ (164) | LiveCodeBench Holdout | GSM8K (n=200) | MMLU (n=5700) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Exp 0` (Base Anchor) | 67.71% [63.84%, 71.77%] | 69.51% | 25.47% | 82.50% | 73.86% |
| `Exp 1` (8K 脏池上限) | 67.71% [63.84%, 71.40%] | 71.34% | **13.21%**（重度退化） | 77.00% | 73.72% |
| `Exp 1'` (2K 脏对照) | 67.53% [63.46%, 71.41%] | 71.34% | 18.87% | 78.00% | 74.14% |
| `Exp 2a` (2K 清洗池) | 67.53% [63.47%, 71.59%] | 70.73% | 21.70% | 69.50% | 73.77% |
| **`Exp 2b` (1K 清洗 + 1K 可验证合成)** | **70.11%** [65.87%, 73.81%] | **75.00%** | **25.47%** | **83.00%** | 73.58% |
| `Exp 3a` (On-policy DPO) | 69.19% [65.13%, 72.88%] | 72.56% | 22.64% | 82.50% | 73.60% |
| `Exp 3b-filtered` / `random` (GRPO) | 68.63% / 69.74% | 71.95% / 73.78% | 24.53% / 25.47% | 83.00% / 83.50% | 73.70% / 73.61% |

- **科学诚实性边界**：在 `Exp 2b` vs `Exp 2a` / `Exp 1'` 上，EvalPlus 取得 `+2.58%`（`+33/-19` 净修复）正向趋势且 **未发生 LCB Holdout 与 GSM8K/MMLU 遗忘**；同时报告明确给出 Holm-Bonferroni 多重校正后的 McNemar `p=0.3571 > 0.05`（未校正 `p=0.0714`），在 542 题检验样本量下未做夸大宣称。

---

## 第三部分：工程方法论与项目文档地图

### 3.1 这套工程为什么靠谱？（5 条贯穿全项目的习惯）

1. **每一步先做契约和反漏斗检查，再跑算子**：`final_corpus` 强制守恒校验（`final + dropped == l3_kept`）、Stage 3 污染双向审计、Stage 1 `ExclusionSink` 人工盲审抽检。
2. **用实测数据否定并修正先验假设**：R4 反向指标果断降级、L1 仓库截断上限从 500 调到 20、V1 基线同硬件复现后弃用 2,375s 改用 73.6s、发现 `F1@4.0≈0` 后改用分位数门槛。
3. **重框架外存化与故障可恢复**：PySpark 溢写、DataTrove 外存 MinHash、FAISS 聚类去重、外存分桶 Shuffle 与 `.done` 原子提交，保障受限内存下跑通百万级数据且 `kill -9` 零损续跑。
4. **实验报告只认实跑落盘产物**：所有 `reports/` 与 `reports_scale/` 指标均由脚本读取真实 JSON/Manifest 渲染，连样本量不够与统计噪声带都原文保留。
5. **严格的隔离测试体系**：本地无 GPU / 无 `[scale]` 依赖隔离全套回归 **`657 passed, 7 skipped`**（M4/M5 无重依赖模拟 **`64 passed`**），`ruff check` 零新增告警。

### 3.2 深入阅读导航

| 你想了解的内容 | 对应文档路径 |
| :--- | :--- |
| 项目总入口 & 快速命令 | [README.md](../README.md) |
| **V2 架构规范 & M0–M5 决策** | [2026-12-03-code-data-engine-v2-scale-design.md](superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md) |
| V2 报告 01：摄入、六级清洗与两轮误杀审计 | [01_ingest_and_cleaning_funnel.md](../reports_scale/01_ingest_and_cleaning_funnel.md) |
| V2 报告 02：L1 PySpark Spill、L2 MinHash 与 V1 回归 | [02_dedup_scale_and_v1_benchmark.md](../reports_scale/02_dedup_scale_and_v1_benchmark.md) |
| V2 报告 03：向量、教师信度、L3、去污与 bpb | [03_embedding_and_quality_classifier.md](../reports_scale/03_embedding_and_quality_classifier.md) |
| V2 报告 04：`mmap` 打包、Loader 吞吐与种子契约 | [04_mmap_packing_and_seeds.md](../reports_scale/04_mmap_packing_and_seeds.md) |
| V2 报告 05：数据集卡片与 ModelScope 发布信息 | [05_dataset_card_and_release.md](../reports_scale/05_dataset_card_and_release.md) |
| V2 里程碑施工记录（M0–M4） | [M0](superpowers/records/2026-12-03-m0-completion-record.md) · [M1](superpowers/records/2026-12-03-m1-completion-record.md) · [M2](superpowers/records/2026-12-03-m2-completion-record.md) · [M3](superpowers/records/2026-12-03-m3-completion-record.md) · [M4](superpowers/records/2026-12-04-m4-packing-and-seeds.md) |
| **V1 架构规范 & 各阶段报告** | [2026-11-28-code-data-engine-design.md](superpowers/specs/2026-11-28-code-data-engine-design.md) · [Stage 1](../reports/curation_funnel.md) · [Stage 2](../reports/synthesis_ablation.md) · [Stage 3](../reports/stage3_eval_report.md) |
| **ModelScope 在线公开数据集** | [wtyu336/code-data-engine (v1.0.0)](https://modelscope.cn/datasets/wtyu336/code-data-engine) |
