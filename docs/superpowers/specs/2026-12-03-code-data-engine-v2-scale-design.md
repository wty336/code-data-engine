# Code-Data-Engine V2（`src/scale/`）：百万级多语言代码预训练数据引擎与全链路衔接 — 架构设计规范

> **日期**：2026-12-03（Rev 1.2 — 经 `/grill-me` 6 项核心架构决策锁定；Rev 1.2 追加 §0 六项执行决策与实测数据修正）  
> **定位**：在不训练大模型的前提下，补齐 **原始开源代码语料 → 预训练级大规模流式清洗、受限内存外存去重、CPU+GPU 异构质量推理与流式去污、仓库级 FIM/`mmap` 入训分片** 的工业级数据基建能力，并与已封板的 V1 后训练引擎（`v1.0-posttrain-ablation`）通过统一 Schema 与 AST 种子包无缝衔接。  
> **运行环境与预算**：Linux 云服务器（开发与 CPU 阶段：`16 vCPU / 32GB RAM / 150~200GB NVMe SSD` + Ubuntu 22.04 + Java 17；Stage 3 异构推理按需切换单卡 `RTX 4090 / A10` 2~4 小时）；预计总成本 `¥30 ~ ¥60`（含 2,000~3,000 条多语言质量打分 API 约 `¥15 ~ ¥20`）。

---

## 0. Rev 1.2 执行决策锁单（2026-12-03 定稿）

以下六项为**已拍板决策**，实现与验收一律以本节为准；与后文冲突时以本节为最高优先级。

| # | 决策 | 结论 | 对 spec 的影响 |
| :--- | :--- | :--- | :--- |
| **D1** | 机器规格 | 设计基线 `16 vCPU / 32GB RAM / 200GB NVMe`（实租云机 `16 vCPU / 96GB RAM / 4090 / 400GB SSD`） | "32GB 内零 OOM" 以各阶段实测峰值 RSS 远低于 32GB + Spark `driver.memory=6g` 硬限 + `datasketch` 内存增长对比落地，不靠 cgroup 造假 |
| **D2** | 数据规模 | 取子集 **≈23GB**：`python` 24 片 + `javascript` 20 片 + `cpp` 16 片 | 推翻原文"220 万文件 / 44 分片 / 18–25GB"的估算（实测见 §0.1） |
| **D3** | 下游信号 | 保留"零训练"约束，但**新增零训练成本的 perplexity / bits-per-byte 评测**（模型待定，接口先留） | 新增 Stage 3E 与验收项，见 §1.2 第 6 行 |
| **D4** | 语言深度 | **Python 深做**（全量 6 级清洗 + AST 种子出口），**JS/C++ 浅做**（复用同一套算子、分语言阈值，不做 AST 出口） | 验收指标按语言分级，见 §1.2 第 7 行 |
| **D5** | 教师信度 | 2,400 条教师打分中**抽 100 条双打分**，报告自一致性（Cohen's κ / Spearman） | 追加到 Stage 3B 与报告 `03_*` |
| **D6** | 交付物 | 除 5 份报告外，**清洗后语料发布为 ModelScope 数据集**（非 HuggingFace） | 新增 `modelscope` 依赖与 Stage 4C 出口，见 §2 与 §5 M5 |

### 0.1 数据源实测修正（2026-12-03 于原服务器核对 HF API）

| 语言 | 实际分片数 | 实际体积 | 本方案取用 |
| :--- | ---: | ---: | :--- |
| `python` | **59** | **23.2 GB** | 24 片（≈9.4 GB） |
| `javascript` | **65** | **24.9 GB** | 20 片（≈7.7 GB） |
| `cpp` | **48** | **16.4 GB** | 16 片（≈5.5 GB） |
| **合计** | **172** | **64.5 GB** | **60 片 ≈ 22.6 GB** |

> **必须注意**：`bigcode/starcoderdata` 为 `gated: "auto"`，需在网页接受条款并提供 `HF_TOKEN`，否则返回 401；下载走 `HF_ENDPOINT=https://hf-mirror.com`。原始"220 万文件"仅为量级假设，**实际文件数以流式读取时统计为准**，报告中的分母一律用实测值。

---


## 1. 项目总览与量化验收标准（Definition of Done）

### 1.1 全链路数据生命周期（V2 + V1 统一视角）

```text
[Stage 0] 原始多语言开源语料分片摄入 (bigcode/starcoderdata 子集: Py 24片 + JS 20片 + C++ 16片 = 60片 ≈23GB, 见 §0.1)
    │     Sharded Parquet + 原子 .done Checkpoint + 内容寻址 Manifest (支持 kill -9 断点续跑)
    ▼
[Stage 1] DataTrove 流式清洗漏斗 (LocalPipelineExecutor, 零全量内存加载)
    │     许可证白名单 → 分语言启发式规则 YAML → Tree-sitter 统一语法校验 → PII/密钥脱敏 → ExclusionSink 淘汰抽样审计
    ▼
[Stage 2] 受限内存下的 L1/L2 分布式与外存去重
    ├── L1: PySpark 全局 SHA-256 精确去重 + 按 repo_name 分组截断 (刻意压低内存观测 Shuffle Read/Write 与 Disk Spill)
    └── L2: 按语言分桶的 DataTrove 4-Stage 外存 MinHash (启用 Tree-sitter 标识符归一化) + Band 分桶排序 + Union-Find
    ▼
[Stage 3] Ray Data CPU+GPU 异构流式推理、L3 SemDeDup 与多语言流式去污
    ├── 3A: Ray Data Streaming + GPU Actor 单次批推理 BGE-small-en-v1.5 抽取全量 384-d Embedding (一鱼三吃)
    ├── 3B: 多语言 OOF 质量分类器蒸馏 (2,000~3,000 条 3 语言教师打分，其中 100 条双打分 → BGE + Tree-sitter 静态特征 → LightGBM/Ridge) → 全量批打分过滤
    ├── 3C: L3 FAISS K-Means 聚类 + 簇内检索 SemDeDup (消灭 O(N²); 含同源 V1 24,497 条 2375s→数十秒回归压测)
    ├── 3D: N-gram 倒排预筛 + FAISS 流式去污 (EvalPlus + LiveCodeBench + MultiPL-E JS/C++)
    └── 3E: 零训练下游信号 —— 用固定基座对留出真实仓库算 bits-per-byte，对比清洗前后 (D3)
    ▼
[Stage 4] 三出口产物交付 (不训模型，用硬核工程与质量指标闭环)
    ├── 出口 A (预训练/中训): 按语言配比 (Py 60%/JS 20%/C++ 20%) → 仓库级文件拼接 → 50% FIM (PSM/SPM) → 外存分桶 Shuffle → 多进程 Qwen Tokenizer → uint32 mmap (.bin + .idx) + 多 Worker DataLoader 吞吐压测
    ├── 出口 B (衔接 V1 后训练): 高分去重去污 Python 池 → AST 函数抽取 + 聚类多样化采样 → python_oss_seeds.parquet (严格对齐 CodeSample Schema + 跨阶段契约集成测试)
    └── 出口 C (数据发布, D6): 清洗后各语言语料 → ModelScope 数据集 (数据集卡片 + 溯源与许可证说明 + 发布校验)
```

### 1.2 量化成功验收标准（全部直接反哺简历实测数字）

| 验收维度 | 硬性指标 / 产物要求 |
| :--- | :--- |
| **1. 版本隔离与 CI 绿灯** | 动手前对 V1 打 `git tag v1.0-posttrain-ablation`；`pyproject.toml` 新增 `[project.optional-dependencies] scale` 分组；重型框架懒加载 + `pytest.importorskip`；GitHub Actions `pip install -e ".[dev]"` + `pytest` 保持全绿；V2 离线单测 `< 10s`，全套（含 V1 Tokenizer 加载用例）`< 30s`。 |
| **2. 流式分片与容错** | 完成**子集 60 片（Py 24 / JS 20 / C++ 16，≈23GB，D2）**的分片摄入与 DataTrove Stage 1 清洗；在 **32GB RAM 预算红线**内零 OOM（D1：以实测各阶段峰值 RSS 远低于 32GB 落地，禁止用 cgroup 人为放宽）；构造 `kill -9` 中断重跑测试，验证跳过已完成分片且最终分片 SHA-256 逐字节一致；输出清洗漏斗表（分母用实测文件数）与 **60 条（每语言 20 条）人工抽检误杀率报告**。 |
| **3. L1/L2/L3 去重与性能压测** | ① PySpark L1 实测低内存下 **Shuffle Read/Write 与 Disk Spill** 日志/指标；<br>② DataTrove L2 外存 4-Stage MinHash 在 32GB RAM 内跑通全量，并对比单机 `datasketch` OOM 临界点；<br>③ FAISS L3 SemDeDup 在 V1 同源 `24,497` 条数据上相对**同算法 O(N²) 基线的绝对吞吐（docs/s、QPS）与复杂度对比**，并稳定扩展至子集全量幸存语料，汇报去重前后最近邻平均距离提升。 |
| **4. 异构推理、分类器与去污** | Ray Data CPU+GPU 流水线记录端到端 `docs/s`、GPU 利用率与背压峰值 RSS 曲线（对比串行全量基线）；3 语言 OOF 分类器汇报分语言 5 折 Spearman/MAE/F1 与清洗前后质量分分布右移；**教师信度：100 条双打分的 Cohen's κ / Spearman（D5）**；EvalPlus + LiveCodeBench + MultiPL-E 零全量密集矩阵 OOM 去污报告。 |
| **5. 入训分片带宽与种子契约** | `uint32 mmap` 分片通过完整性校验（token id 范围、FIM 特殊 token、repo 边界）；多 Worker DataLoader 实测随机读 `seq_len=4096` 带宽（`Tokens/sec`）显著高于单卡/八卡消费上限；`python_oss_seeds.parquet` 通过下游 `CodeSample` 契约集成测试。 |
| **6. 零训练下游信号（新增, D3）** | 在**留出真实仓库**（不参与训练池，按 repo 划分避免泄漏）上，用固定基座计算 **bits-per-byte**：清洗后语料相对原始语料必须**显著下降**（bootstrap CI 不含 0），并给出分语言数值；模型与 tokenizer 版本写入报告，接口 `--model-path` 可替换。 |
| **7. 语言分级交付（新增, D4）** | **Python 深做**：6 级清洗 + AST 函数抽取 + `python_oss_seeds.parquet` 出口；**JS/C++ 浅做**：复用同一套算子与分语言阈值，产出清洗/去重/去污统计，不要求 AST 与种子出口。两类指标在报告中分表呈现。 |
| **8. 数据发布（新增, D6）** | 清洗后语料发布至 **ModelScope**：数据集页可访问、含**数据卡片**（语言配比、token 总量、清洗漏斗、去重率）、**溯源与许可证声明**（源自 `bigcode/starcoderdata`，保留原 license 字段与链接）、发布后抽样回读校验通过。 |


---

## 2. 仓库目录结构与依赖隔离设计

严格遵守 **“不破坏 V1 代码、不覆盖 `data/curated/` 与 `reports/`、不污染默认依赖”** 三条红线：

```text
code-data-engine/
├── configs/                          # [V1 YAML；V2 阈值/超参已收口至各模块 *Config dataclass + CLI 参数]
│   ├── curation.yaml                 # [V1 封板]
│   ├── synthesis.yaml                # [V1 封板]
│   └── experiments.yaml              # [V1 封板]
├── src/
│   ├── common/                       # [复用] schemas.py / io.py / async_llm.py / repro.py / token_utils.py
│   ├── curation/                     # [V1 封板，同时充当 V1 性能对照基准]
│   ├── synthesis/                    # [V1 封板]
│   ├── formatting/ training/ evaluation/  # [V1 封板]
│   └── scale/                        # [V2 新增] 大规模预训练数据引擎（零训练框架依赖）
│       ├── __init__.py
│       ├── schemas.py                #   CodeFileRecord (预训练文件级 Schema) & StageManifest
│       ├── sharded_io.py             #   PyArrow 流式分片读写、原子 .done 提交、内容寻址 Manifest、断点续跑
│       ├── ingest.py                 #   Stage 0: bigcode/starcoderdata 按语言流式分片拉取与规整
│       ├── tree_sitter_utils.py      #   tree-sitter-language-pack 统一解析、语法错误检测、跨语言标识符归一化、静态复杂度特征
│       ├── code_cleaner.py           #   Stage 1: 6 级规则漏斗 + PII/密钥脱敏（校准后）
│       ├── steps.py                  #   Stage 1: DataTrove PipelineStep & ExclusionSink 并发执行封装
│       ├── spark_dedup.py            #   Stage 2A: L1 PySpark 全局 SHA-256 去重 + repo_name 截断 + Shuffle/Spill 采集
│       ├── datatrove_minhash.py      #   Stage 2B (生产): DataTrove 4-Stage 外存 MinHash（5-gram）
│       ├── minhash_external.py       #   Stage 2B (回退/归一化对比): 外存桶 MinHash + 并查集
│       ├── semdedup_faiss.py         #   Stage 3C: L3 FAISS K-Means 聚类 + 簇内检索 SemDeDup (支持百万级分块训练与查询)
│       ├── ray_embed_score.py        #   Stage 3A/3B: Ray Data / 批处理 BGE 向量抽取 + 多语言 OOF 质量分类器蒸馏与全量打分
│       ├── stream_decontam.py        #   Stage 3D: N-gram 倒排 + FAISS 流式多语言去污 (EvalPlus + LCB + MultiPL-E)
│       ├── bpb_eval.py               #   Stage 3E (D3): Qwen3-4B-Base bits-per-byte 下游分布/配对统计检验
│       ├── final_corpus.py           #   Stage 4 前置 (C1/C3): L3 ∩ 去污交集与 cluster_id 统一清单
│       ├── mmap_packer.py            #   Stage 4A: 语言配比 → Repo-level 拼接 → 50% FIM → 外存分桶 Shuffle → uint32 mmap (.bin/.idx)
│       ├── seed_exporter.py          #   Stage 4B: 高分 Python AST 函数抽取 + 聚类采样 → 对齐 CodeSample 的种子导出
│       ├── report_writer.py          #   统一生成 reports_scale/ 报告 04/05 与统计校验
│       ├── modelscope_release.py     #   M5/D6: L3+3D 纯净 Parquet 导出与 ModelScope 发布
│       └── benchmark_v1_vs_v2.py     #   V1 vs V2 同源 24,497 条回归与 FAISS 加速压测核心逻辑
├── scripts/
│   ├── run_scale_stage.py            # [V2 新增] 分阶段统一 CLI (--stage 0|1|2|3|4|all --only ... --smoke ...)
│   ├── benchmark_v1_vs_v2.py         # [V2 新增] 同源 24,497 条回归对比 + 大规模内存/OOM 压测入口
│   └── bench_mmap_loader.py          # [V2 新增] 多 Worker mmap DataLoader 随机读吞吐压测脚本
├── tests/
│   ├── fixtures/scale_sample/        # [V2 新增] 离线 3 语言微型分片 Fixture (Python/JS/C++ 各 ~30 条，覆盖脏/重复/压缩/语法错/敏感密钥)
│   ├── test_scale_sharded_io.py      #   流式分片、原子写、中断续跑单测 (CI 必跑)
│   ├── test_scale_cleaner.py         #   分语言阈值、Tree-sitter/AST 回退、PII 脱敏单测 (CI 必跑)
│   ├── test_scale_dedup_faiss.py     #   FAISS SemDeDup 正确性与 V1 对齐单测 (importorskip faiss)
│   ├── test_scale_mmap_and_seeds.py  #   Repo 拼接、FIM 变换、uint32 mmap 读写、CodeSample 契约集成单测 (CI 必跑)
│   └── test_scale_distributed.py     #   PySpark / DataTrove / Ray 端到端微型集成测试 (importorskip, 云端必跑)
├── data/scale/                       # [运行期产物，.gitignore 忽略]
└── reports_scale/                    # [V2 自动化量化报告，提交入库]
    ├── 01_ingest_and_cleaning_funnel.md
    ├── 02_dedup_scale_and_v1_benchmark.md
    ├── 03_ray_hetero_and_quality_distill.md
    ├── 04_multilang_decontamination.md
    └── 05_mmap_dataloader_and_seeds.md
```

### `pyproject.toml` 可选依赖规划
```toml
[project.optional-dependencies]
scale = [
    "polars>=1.0",
    "tree-sitter>=0.22",
    "tree-sitter-language-pack>=0.4",
    "datatrove>=0.3.0",
    "pyspark>=3.5.0",
    "ray[data]>=2.30.0",
    "faiss-cpu>=1.8.0",
    "modelscope>=1.15",
    "psutil>=5.9",
]
```
> 注：CI 仅运行 `pip install -e ".[dev]"`，不安装 `scale` 重型依赖；云服务器创建独立 conda 环境 `cde-scale`（Python 3.10 + OpenJDK 17），执行 `pip install -e ".[dev,scale]"`。

---

## 3. 核心 Schema 与各阶段详细技术设计

### 3.1 统一预训练文件记录（`CodeFileRecord`）

所有分片 Parquet 统一列结构（列式压缩 `zstd`，每片目标 `50,000` 行或 `~128MB`）：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `doc_id` | `string` | 全局唯一 ID（`{lang}_{shard_idx:05d}_{row_idx:06d}`） |
| `lang` | `string` | `python` / `javascript` / `cpp` |
| `content` | `string` | 源代码全文（Stage 1 脱敏后原地更新） |
| `repo_name` | `string` | 原始仓库名（来自 `max_stars_repo_name`，供 L1 仓库截断与 Stage 4 仓库级拼接） |
| `repo_path` | `string` | 仓库内相对路径（来自 `max_stars_repo_path`，供 Repo-level 拓扑排序与路径过滤） |
| `license` | `string` | 开源协议（宽松白名单过滤用） |
| `size_bytes` | `int32` | UTF-8 字节数 |
| `content_sha256` | `string` | 归一化文本 SHA-256（供 L1 全局去重与内容血缘追踪） |
| `ast_metrics_json` | `string` | Tree-sitter 静态特征 JSON（函数数、注释率、平均行长、最大行长、缩进/嵌套深度等） |
| `quality_score` | `float32` | Stage 3B 多语言 OOF 分类器预测的 0~5 教育质量分（初值 `NaN`） |
| `cluster_id` | `int32` | Stage 3C FAISS K-Means 簇 ID（供 L3 去重与下游多样化采样） |

### 3.2 Stage 0：多语言分片摄入与幂等容错（`sharded_io.py`, `ingest.py`）
* **数据源**：`bigcode/starcoderdata`，按子目录流式拉取：
  * `python`：24 个分片（共 59 片，≈9.4 GB）
  * `javascript`：20 个分片（共 65 片，≈7.7 GB）
  * `cpp`：16 个分片（共 48 片，≈5.5 GB）
  * 合计 **60 个输入分片 ≈ 22.6 GB**（D2）。**文件数不预先假设**：以流式读取时的实测计数为准并写入报告分母。
  * **实测（2026-12-03）**：60 片全量摄入 = **13,365,383 个文件**（Python 5,233,896 / JavaScript 6,013,639 / C++ 2,117,847），耗时 47.8 min、峰值 RSS 1.5 GB。文档数远高于早期「150 万条」的估算，原因是该数据集文件极小（`size_bytes` p50 = **1.9 KiB**）。
  * **规模口径（修订）**：主压测闭环采用「**全 60 片各取前 50,000 行 = 300 万条**」的确定性抽样（`--limit-rows 50000`），校准前留存 `2,686,304` 条（89.54%），R4/R5 审计校准后实测留存 **`2,734,673` 条（91.16%）**；全量 1336 万条留作后续刷极限数值的备选。**不得**再把「60 片」与「150 万条」当成同一件事。
  * **仓库元数据前缀归一化（必须）**：该数据集约 **36%** 的文件在开头插入了 `<reponame>owner/repo` / `<filename>path` / `<gh_stars>N` 标记。它们不是代码，且会让 tree-sitter 把整份文件判成一个 `ERROR` 节点（`error_byte_ratio = 1.0`）。摄入阶段必须在计算 `content_sha256` **之前**剥离（`schemas.strip_metadata_prefix`），否则：① JavaScript 会被 R4 误杀近一半；② 训练语料开头携带非代码垃圾。实测剥离后 JS 的 R4 拒绝率由 **48.6% → 2.2%**。
  * 该数据集为 `gated: "auto"`，需在网页接受条款并配置 `HF_TOKEN`；支持 `HF_ENDPOINT=https://hf-mirror.com` + 指数退避重试。
* **原子写与断点续跑契约**：
  * 每个分片先写入 `shard_XXXXX.parquet.tmp`，`fsync` 后原子 `os.replace` 为 `shard_XXXXX.parquet`，再落盘 `shard_XXXXX.done`（含行数与 SHA-256）；
  * `--resume` 启动时扫描 `.done` 清单跳过已完成分片；每个 Stage 完成后生成内容寻址 `stage_manifest.json`（记录 git commit、config hash、输入/输出分片 SHA-256、耗时与峰值 RSS）。

### 3.3 Stage 1：DataTrove 流式分语言清洗漏斗（`code_cleaner.py`, `tree_sitter_utils.py`）
* **执行底座**：`DataTrove LocalPipelineExecutor(tasks=N_shards, workers=16)`，单进程生成器流水线 `DocumentsPipeline`，任意时刻内存仅驻留当前文档。
* **6 级分语言清洗算子**（M1 阶段内聚于 `CleanerConfig` 默认值并经审计校准，M4 统一收口由 `configs/scale_pretrain.yaml` 驱动，遵循 StarCoder2 / DeepSeekCoder 规范）：
  1. **路径与许可证过滤**：剔除 `node_modules/`、`dist/`、`build/`、`.min.js`、`vendor/`、自动生成标记（`Generated by`, `DO NOT EDIT`, `protobuf`）及非宽松协议。**实测限制**：`bigcode/starcoderdata` 的 parquet 只有 `max_stars_repo_path` / `max_stars_repo_name` / `max_stars_count` / `id` / `content` 五列，**不含许可证字段**，因此「非宽松协议过滤」在该数据集上永不触发；规则与单测保留，报告须如实标注；
  2. **分语言行长与形态过滤（防误杀核心）**：
     * `javascript`：严控 `max_line_len <= 1000`、`avg_line_len <= 100`、`alpha_frac >= 0.25`（专治压缩单行与 base64 内嵌）；
     * `cpp`：允许较高符号密度，过滤纯超长版权头/纯宏定义配置文件、`max_line_len <= 1500`；
     * `python`：复用 V1 经验，过滤空壳 Stub（`pass`/`...`/`NotImplementedError`）、超短脚本（`< 3` 有效行）与超大日志/数据字典文件；
  3. **字符与编码健康度过滤**：控制字节大小（`100B ~ 500KB`）、非 UTF-8 乱码比例、十六进制/Base64 占比；
  4. **Tree-sitter 语法健康度与静态特征（降级为特征，不淘汰）**：按语言加载**独立 wheel**（`tree-sitter-python/javascript/cpp`；`tree-sitter-language-pack` 仅作兜底 —— 它在 Linux 上首次调用会联网下载语法包并可能挂死），一次解析同时产出 `error_node_ratio` / `error_byte_ratio` 与静态特征（函数/类/注释/标识符密度），全部写入 `ast_metrics_json` 供 Stage 3B 质量分类器消费。
     * **默认不据此淘汰文档**（`CleanerConfig.syntax_reject=False`）。依据 2026-12-03 的 40 条定向审计：R4 误杀率 **75%（95% CI 60–86%）**，且阈值扫描显示「ratio 越高 → 误杀率越高」（0.05 → 74%，0.90 → 92%），说明该指标在真实语料上测的是**语法是否冷门**（C++ 模板/宏、JSX/TS-in-`.js`），而非代码是否损坏。真正损坏的内容由 R2/R3 的字符健康度规则拦截。
     * **解析前必须归一化上游脱敏占位符**：`bigcode/starcoderdata` 有 **python 14.3% / javascript 8.0% / cpp 21.9%**（加权约 14%）的文档含 `<KEY>` / `<PASSWORD>` / `<NAME>` / `<EMAIL>` 等标记，且它们不只替换字符串，**还会替换标识符**（`bcrypt.hashSync` → `<PASSWORD>.<PASSWORD>Sync`），导致整篇解析失败。`tree_sitter_utils.normalise_placeholders()` 在解析前把白名单占位符换成中性标识符 `PLACEHOLDER`；**只影响解析、不改落盘内容**（上游脱敏是隐私措施，不得写回真实凭据）。不可用 `<[A-Z_]+>` 通配 —— 会误伤 C++ 模板形参。
  5. **行级 5-gram 重复度过滤**：过滤循环日志/模板代码膨胀（`dup_5gram_ratio <= 0.55`）。原值 0.35 在真实语料上误杀 **42.5%**（多为测试文件与骨架代码），2026-12-03 按 40 条定向审计校准到 0.55（误杀率 0%，仍拦住最极端的模板膨胀）；
  6. **代码安全与 PII 脱敏**：正则 + 高熵密钥检测替换 Email、IPv4、AWS/GitHub/OpenAI Token、私钥块（保留文档不误杀，记录命中统计）。
* **误杀审计**：每条过滤规则挂载 `ExclusionSink` 按蓄水池采样留存被淘汰样本，自动生成 60 条（Py/JS/C++ 各 20 条）人工核验清单。

### 3.4 Stage 2：受限内存下的 L1/L2 去重（`spark_dedup.py`, `minhash_external.py`）
* **L1（PySpark 全局精确去重 + 仓库级截断）**：
  * `SparkSession.builder.master("local[16]")` 读入 Stage 1 分片 Parquet；
  * 归一化空白符后算 `sha256`，执行全局 `dropDuplicates(["content_sha256"])`；
  * 按 `repo_name` 做窗口函数截断（单仓库每语言最多保留 **`20`** 个文件；基于实测分布 `p99 = 5–13`、`max = 654` 校准，原 `500` 阈值仅命中 1 个仓库形同空转）；
  * **专项压测模式**：配置 `spark.driver.memory=6g`（或 `8g`）+ `spark.sql.shuffle.partitions=200`，通过 Spark EventLog / Metrics 采集真实的 **Shuffle Read/Write Bytes、Memory Bytes Spilled、Disk Bytes Spilled**，写入报告 02。
* **L2（按语言分桶的 DataTrove 4-Stage 外存 MinHash + Union-Find）**：
  * 按 `python` / `javascript` / `cpp` 独立跑 3 组 4-Stage 流水线（防止跨语言模板误撞且天然分片降内存）：
    * **核心创新**：自定义 `TreeSitterNormalizedMinhash` Tokenizer，先用 Tree-sitter 将非关键字标识符替换为 `ID`、字面量替换为 `STR`/`NUM`（将 V1 的 Python `tokenize` 升级为 3 语言统一版），再生成 5-gram shingle 与 128/256-perm MinHash 签名；
    * **4 阶段外存执行**：`MinhashDedupSignature`（写签名分片）→ `MinhashDedupBuckets`（按 `b=14/20` 个 Band 拆桶落盘并桶内排序找候选对）→ `MinhashDedupCluster`（外存并查集求连通分量，生成 `remove_ids`）→ `MinhashDedupFilter`（回溯删除重复文档）；
  * **对照压测**：在独立脚本 `benchmark_v1_vs_v2.py` 中对 10 万/50 万/100 万子集测出单机 `datasketch.MinHashLSH` 的内存增长斜率与 OOM 临界点，与 DataTrove 4-Stage 恒定内存峰值对比。

### 3.5 Stage 3：Ray Data 异构流式推理、多语言 OOF 质量分类器、L3 SemDeDup 与去污
* **Stage 3A（Ray Data CPU+GPU 异构流式抽取 Embedding）**：
  * `ray.data.read_parquet(l2_shards)` → CPU `map_batches` 截断前 512 tokens（代码头部+前几个函数签名）→ GPU Actor（`ActorPoolStrategy(size=1)`, `num_gpus=1`, `BAAI/bge-small-en-v1.5`, `fp16`, `batch_size=256`）→ 流式落盘为分片 `emb_shard_XXXXX.parquet`（`doc_id`, `lang`, `embedding: float16[384]`，按 Stage 1 留存 273.5 万条经去重后约 180–240 万条计，占 ~1.4–1.9 GB 磁盘）；
  * 开启 `DataContext` 流式执行与内存背压监控，对比“全量读入再推理”基线的峰值 RSS 与端到端 `docs/s`。
* **Stage 3B（多语言 OOF 质量分类器蒸馏与全量筛选）**：
  * 从 L2 幸存池按 `(lang, size_bucket)` 分层抽样 **2,400 条**（Py 1,200 + JS 600 + C++ 600），复用 `src/common/async_llm.py`（带断点续传与预算上限 `¥25`）调用 Teacher LLM 按 0~5 教育代码价值 Rubric 打分；
  * 特征工程：`384-d BGE Embedding` + `Tree-sitter 静态特征`（函数密度、注释率、平均/最大行长、语法复杂度、语言 one-hot），训练 5 折交叉验证 **LightGBM + Ridge 集成模型**（严格无 in-sample 泄漏），分语言汇报 OOF Spearman / MAE / F1；
  * 将轻量模型（< 10MB）广播至 Ray Data CPU 批处理，对全量约 200 万幸存文档完成打分；淘汰底部低分分位（如 `score < 2.2` 或底部 25%，按语言校准阈值防单语种过度淘汰），输出清洗前后质量分分布右移直方图。
* **Stage 3C（L3 FAISS K-Means SemDeDup）**：
  * 按语言分别在 FAISS 上训练 `K = 1024 ~ 2048` 的球面 K-Means（`IndexFlatIP` + 归一化向量，抽样 20 万向量训练质心只需几秒），将所有向量分配到对应 Cluster 并按簇落盘/分组；
  * 逐簇读取向量执行簇内批量近邻去重（余弦阈值 `0.92`，保留质量分更高者！复杂度从 $O(N^2)$ 降为 $O(N^2/K)$）；
  * **V1 vs V2 同源回归压测**：在 V1 的 `24,497` 条 `code-data-engine` 样本上，直接对比 V1 `dedup.py`（**2,375s**）与 V2 `semdedup_faiss.py` 的耗时、峰值内存与去重重合度。
* **Stage 3D（多语言流式评测去污）**：
  * 汇总评测题库：`HumanEval+` (164) + `MBPP+` (378) + `LiveCodeBench` + `MultiPL-E` (`humaneval-js`, `humaneval-cpp`, `mbpp-js`, `mbpp-cpp`)；
  * 构建评测集 10-gram 倒排集合 + 评测集小规模 FAISS `IndexFlatIP`（几千条向量，内存 < 5MB）；
  * 流式逐片扫描百万级洁净分片 + 对应向量分片，执行 N-gram 精确命中 + 语义余弦 `>= 0.85` 双重去污（绝不构造全量 `sample_vecs @ bench_vecs.T` 矩阵），输出阈值敏感性表与 Top-K 审计样例。

### 3.6 Stage 4：预训练 `mmap` 入训分片 & 下游 V1 种子导出
* **Stage 4A（`mmap_packer.py` + `bench_mmap_loader.py`）**：
  1. **多语言配比混合（Data Mixing）**：按目标配比（如 `Python 60% / JS 20% / C++ 20%`）通过确定性采样权重配平各语言 Token 占比；
  2. **仓库级文件拼接（Repo-level Packing）**：按 `repo_name` 聚合同仓库文件，按 `repo_path` 目录字典序/依赖启发式排序，用特殊分隔符 `<|repo_name|>{repo}\n<|file_sep|>{path}\n{code}` 拼接成仓库级文档流；
  3. **50% FIM（Fill-in-the-Middle）变换**：对随机 50% 的文件按行切分 `(prefix, middle, suffix)`，以 1:1 比例构造 PSM（`<|fim_prefix|>...<|fim_suffix|>...<|fim_middle|>...`）与 SPM 格式；
  4. **两级外存全局 Shuffle + 多进程 Qwen Tokenizer**：先将文档哈希散列到 `B=64` 个外存临时桶，再逐桶内存内 Shuffle 并多进程调用 `Qwen/Qwen3-4B-Base` Tokenizer 编码拼接为定长 `seq_len=4096` 序列，写入 `uint32` 二进制分片 `train_XXXXX.bin` + 索引 `train_XXXXX.idx`（记录每个分片样本数与偏移）；
  5. **零饥饿 DataLoader 吞吐压测**：用 PyTorch `Dataset` + `np.memmap(mode="r")` + `DataLoader(num_workers=0/4/8/16, shuffle=True)` 实测随机读取 `seq_len=4096` batch 的 **Tokens/sec 与 IOPS**，对比单卡/八卡 A800 训练消费速度上限。
* **Stage 4B（`seed_exporter.py` — 衔接 V1 后训练引擎）**：
  * 从 Stage 3D 产出的高分（如 Top 20%）去重去污 Python 分片中，用 Python `ast` 抽取独立、完整、带 docstring/类型注解、复杂度适中的函数与类（过滤过短/依赖外部私有模块的片段）；
  * 按 `cluster_id` 分层均衡采样导出 `20,000` 条高质量开源代码种子 `data/scale/exports/python_oss_seeds.parquet`；
  * 字段严格对齐 [src/common/schemas.py](../../../src/common/schemas.py#L8-L17) 的 `CodeSample`（`id`, `source="starcoderdata_scale_v2"`, `instruction`, `response`, `extracted_code`, `quality_score`, `meta` 含 `repo_name`/`repo_path`/`ast_complexity`/`cluster_id`/`decontam_max_sim`），并提供离线集成测试验证 V1 `src/curation/` 与 `src/synthesis/` 可直接加载校验。

---

## 4. 压测矩阵与 5 份自动化报告规划

> **Rev 1.3 编号修订（2026-12-04，M4 开工前定稿）**：原「04 = 去污专报、05 = mmap/种子/bpb/ModelScope」
> 作废。实际落地时 3D 去污与 3E bits-per-byte 的全部结论已写入报告 03（含阈值敏感性
> `0.80/0.85/0.90` 与按题库归因），单独成篇只会复制表格；而 D6 的数据卡片面向**外部数据集
> 使用者**，与 04 的工程指标是两类读者。故按**里程碑**重新编号如下（C6）。

所有报告由 `src/scale/report_writer.py` 从各阶段 `stage_manifest.json` 与 benchmark JSON 自动渲染至 `reports_scale/`：

1. **`01_ingest_and_cleaning_funnel.md`**：3 语言摄入统计、6 级清洗漏斗表（按语言拆解留存率）、峰值内存与吞吐（`docs/s`, `MB/s`）、断点续跑一致性验证结果、60 条淘汰样本人工误杀审计区。
2. **`02_dedup_scale_and_v1_benchmark.md`**：PySpark L1 去重与低内存 Shuffle/Disk Spill 统计；DataTrove L2 外存 MinHash 各阶段耗时/临时盘/峰值 RSS 及 `datasketch` OOM 临界点对比；FAISS L3 SemDeDup 在 **V1 同源 24,497 条**上的**绝对吞吐（docs/s、QPS）与 O(N²) 基线复杂度对比**，以及子集全量的性能与多样性（最近邻平均距离）报告。
3. **`03_embedding_and_quality_classifier.md`**：Ray 异构背压 vs 串行基线的吞吐与内存曲线；3 语言 OOF 分类器 5 折 Spearman/MAE/F1；**教师信度（双打分的 Cohen's κ / Spearman，D5）**；L3 全量；**3D 多语言流式去污（EvalPlus + LiveCodeBench + MultiPL-E 双模命中、阈值敏感性、按题库归因）**；**3E bits-per-byte 下游信号（D3）**；清洗前后分语言质量分分布。
4. **`04_mmap_packing_and_seeds.md`**：语言配比（目标 vs 实际 token 占比）、仓库级拼接与 FIM 比例、Token 总量、`num_workers=0/4/8/16` 下 `mmap` DataLoader `Tokens/sec` 与 IOPS 吞吐表、导出给 V1 的 `python_oss_seeds.parquet` 质量分布与契约校验结果（含分位数阈值与簇覆盖）。
5. **`05_dataset_card_and_release.md`**：面向外部使用者的数据集卡片 —— schema、许可与 provenance、最终语料统计、**ModelScope 数据集发布信息与数据卡片（D6）**。

---

## 5. 分阶段实施里程碑（总计 ~9–10 天，D1–D6 锁单后重估）

| Milestone | 核心交付内容 | 验证方式 |
| :--- | :--- | :--- |
| **M0（0.5 天）** ✅ | 给 V1 打 `git tag v1.0-posttrain-ablation`；更新 `pyproject.toml` `[scale]` 分组；构造 3 语言微型离线 Fixture（90 条） | `pytest` CI 保持全绿 —— **已完成 2026-12-03**，详见 [M0 完成记录](../records/2026-12-03-m0-completion-record.md) |
| **M1（2 天）** ✅ | `schemas.py` + `sharded_io.py` + `ingest.py` + `tree_sitter_utils.py` + `code_cleaner.py` + `steps.py` + 驱动 | 离线单测 **461 条**（Linux 462）+ 云端 60 片全量摄入 **1336 万条** + 全量清洗 **273.5 万条 / 留存 91.16%** + `kill -9` 续跑**逐字节一致** + 60 条误杀审计（21.67%，据此校准 R4/R5）+ 峰值 RSS **97 MB**。详见 [M1 完成记录](../records/2026-12-03-m1-completion-record.md) |
| **M2（2.5 天）** ✅ | `spark_dedup.py` + `datatrove_minhash.py`（生产）+ `minhash_external.py`（回退）+ `semdedup_faiss.py` + `benchmark_v1_vs_v2.py` | L1 273.5 万条：6 GB 堆内 **12.3 GiB（12,600 MiB）内存溢写 + 4.9 GiB（5,039 MiB）磁盘溢写**；L2 datatrove 四阶段移除 **11.39%**；L3 在 24,497 条上 **82.9×** 加速、保留集 Jaccard 0.9999；V1 同源回归 Jaccard 0.895。详见 [M2 完成记录](../records/2026-12-03-m2-completion-record.md) |
| **M3（3 天）** ✅ | `ray_embed_score.py`（3A/3B）+ `stream_decontam.py`（3D）+ `bpb_eval.py`（3E）+ `semdedup_faiss.py`（3C 出口） | 2,243,656 条向量（910–937 docs/s，42 min）；教师 7,500 条（κ **0.746**，¥16.47）；OOF Spearman 0.537–0.619（**F1@4≈0** 如实报告）；质量过滤→1,682,742；L3→1,478,665；去污 0.332%；**bpb 分布 −12.4%~−21.5%（CI 均不含 0）**；最终 **1,473,972 条**。详见 [M3 完成记录](../records/2026-12-03-m3-completion-record.md) 与 [报告 03](../../../reports_scale/03_embedding_and_quality_classifier.md) |
| **M4（2 天）** ✅ | `final_corpus.py` + `mmap_packer.py` + `bench_mmap_loader.py` + `seed_exporter.py`（多进程 AST）+ `report_writer.py` + `run_scale_stage.py --stage 4` | **3M 云端全链路实测**：`1,473,972` → `1,129,296` 文档入包、`1,685,430,272` Packed Tokens（411,482 × 4096 seq，~29.6 min，50.03% FIM）、Loader `workers=8` 达 **651,781 tok/s**、产出 **20,000** 条高分去重 Python AST 种子（覆盖 9,999/10,000 簇，~660 s）与报告 04/05。详见 [M4 完成记录](../records/2026-12-04-m4-packing-and-seeds.md) |
| **M5（Route A 收口）** ✅ | 以已完成的 **60 片确定性 3M 全链路闭环**为主交付版本（T3 13.36M 全量摄入能力已单独压测）：补齐 [报告 01](../../../reports_scale/01_ingest_and_cleaning_funnel.md)、实现 `modelscope_release.py`（仅导出 L3+3D 过滤后的 1,473,972 条清洁 Parquet + 发布 ModelScope）、更新总 `README.md` 与文档对齐，并在云端推送后用 `--release-json` 刷新报告 05 | 报告 `01`–`05` 齐全、CI 无 `[scale]`/GPU 全绿、`release.json` 回填报告 05 |
| **M6（并入 M3/M5）** ✅ | 交付收尾：Stage 3E bits-per-byte（D3 ✅ 于 M3）、教师双打分 κ=0.746（D5 ✅ 于 M3）、ModelScope 发布与数据卡片（D6 → M5 Route A 完成） | 三项全部对齐实测报告 03/05 |

---

## 6. 敏捷止损与务实增补原则（MVP 交付铁律）

> **核心指导思想**：**因时间有限，本项目以“短时间内做出一个逻辑严密、可自圆其说、指标可复现的端到端工程”为第一目标。** 实施过程中不追求在边缘技术卡点上死磕到底——**多次尝试仍不奏效或投入产出比过低的模块果断降级/跳过；对讲清故事或保障流水线自洽至关重要的必要步骤则果断补齐**。

### 6.1 酌情跳过 / 降级兜底清单（Time-Boxing 止损阀）
若某项组件在云端调试超过 **2~3 次 / 半天** 仍受限于环境兼容、网络下载或资源瓶颈，直接切换至预设稳健兜底方案，并在对应报告中如实记录边界条件，绝不卡死主链路：

1. **数据源或体量灵活缩容**：若 `starcoderdata` 镜像拉取过慢或磁盘吃紧，可将全量从 `220 万` 下调至 **100 万~150 万文件**（仍足以打穿单机内存墙并完成所有外存/OOM 压测），或补充免审批公开代码分片。
2. **重型分布式框架遇阻时的等价降级**：
   * 若 `DataTrove` 自定义 `TreeSitterNormalizedMinhash` 适配成本过高，L2 可退回 `DataTrove` 原生标准 5-gram 分词跑通 4-Stage 外存 MinHash，标识符归一化单独保留为 Python 轻量子模块测试；
   * 若 `PySpark` 本地 JVM / EventLog 采集配置反复报错，L1 可先跑通标准 `PySpark` 去重与截断并仅记录进程峰值 RSS/耗时，或直接用 `Polars Streaming / DuckDB` 外存哈希去重+分组截断作为受限内存对照组；
   * 若 `Ray Data` 多算子异构背压在特定驱动/版本下不稳定，Stage 3A 可拆分为“多进程 CPU 预截断落盘 → 纯 PyTorch/SentenceTransformer GPU 批抽向量”（保留 Ray Data 的轻量验证即可）。
3. **非主干能力可裁剪**：
   * `MultiPL-E` 若在特定镜像环境拉取异常，去污基准可先保底覆盖 `EvalPlus` + `LiveCodeBench` + 自建小型 JS/C++ 关键词/模板校验集；
   * `Stage 4A` 若仓库级拓扑拼接收益/耗时比不划算，可退化为同仓库按路径字典序拼接；`FIM` 与 `uint32 mmap` 保留核心打包与带宽压测即可。

### 6.2 有必要果断加上的关键步骤（让项目彻底自圆其说）
只要发现能显著提升工程可信度、防止“跑一半全白费”或填补叙事逻辑缺口的步骤，即使原设计未细写也应顺手加上：

1. **`--smoke` 全链路 5 分钟冒烟模式**：在真正烧钱拉几百万条数据前，必须先支持用 1,000~5,000 条样本从 Stage 0 一键贯通到 Stage 4 产出全部 5 份报告，确保所有接口、Schema 和报告模板 100% 咬合。
2. **阶段前置预检与预算/磁盘熔断（Preflight Gate）**：借鉴 V1 经验，开始每个重阶段前自动检查可用磁盘空间（如 `< 30GB` 预警停机）、Java/GPU/HF Token 可用性与 API 预算上限，避免跑 2 小时后爆盘失败。
3. **异常分片隔离与空值/脏编码防御**：真实开源代码存在大量非 UTF-8 字节、超长单行（数 MB）及异常损坏文件，在 Stage 0/1 加上单样本超时/异常捕获与坏样本计数器，保证批处理永不因个别奇葩文件崩溃。
4. **“自圆其说”的一致性校验脚本**：在汇报前自动核对漏斗守恒（`输入 = 保留 + 淘汰`）、各阶段 `doc_id` 血缘未丢失、以及 `python_oss_seeds.parquet` 与 V1 `CodeSample` 的字段/非空/去污零重叠断言，确保所有报告数字前后严格自洽、经得起面试逐行追问。
