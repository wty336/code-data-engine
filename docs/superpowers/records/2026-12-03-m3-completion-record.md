# M3 完成记录：向量抽取、质量分类器蒸馏、L3 全量、流式去污与 bits-per-byte（2026-12-04 收口）

> 上游产出见 [M2 完成记录](2026-12-03-m2-completion-record.md) §10；对外结论见
> [报告 03](../../../reports_scale/03_embedding_and_quality_classifier.md)。
> 本文档由 M3 执行计划原地改写而来（同一阶段只保留一份文档，收口即改写 —— M2 的教训）。

## 1. 模块总览

| # | 模块 | 规范章节 | 状态 | 行数 | 单测 |
| :--- | :--- | :--- | :--- | ---: | ---: |
| 1 | `src/scale/ray_embed_score.py` | §3.5 3A + 3B | ✅ | 2,150 | 87 |
| 2 | **`src/scale/stream_decontam.py`** | §3.5 3D | ✅ **本轮新建** | 523 | 9 |
| 3 | **`src/scale/bpb_eval.py`** | §3.5 3E（D3） | ✅ **本轮新建** | 782 | 7 |
| 4 | `src/scale/semdedup_faiss.py`（L3 出口 / 读取） | §3.5 3C | ✅ | 552 | 并入 #1 |
| 5 | 驱动 `--stage 3 --only embed,teacher,score,apply` + `--stage 2 --only l3` | 驱动 | ✅ | 1,234 | 1 |

```text
本轮新增实现                   1,305 行（3D 523 + 3E 782）
本轮新增测试                   16 条（3D 9 条 + 3E 7 条）
```

## 2. 验收结果

| 指标 | 结果 |
| :--- | :--- |
| 测试 | 本地 **593 passed / 7 skipped**；云端 **598 passed / 2 skipped** |
| 代码规范 | `ruff check src/scale tests scripts/run_scale_stage.py` 全绿（仓库仍有 5 条历史告警，未动） |
| 最终交付 | **1,473,972 条**（Python 643,921 / JS 482,934 / C++ 347,117）= Stage 0 的 **49.1%** |

### 2.1 验收口径映射（spec §1.2 验收项 4 / 6）

| # | 验收要求 | 落地方式 | 结果 |
| :--- | :--- | :--- | :--- |
| 4a | 端到端 `docs/s`、GPU 利用率与背压峰值 RSS | 本地单进程 vs Ray Data 单 actor 跑同一份 cpp | 见 §8.2 / §8.7 |
| 4b | 3 语言 OOF 分语言 Spearman/MAE/F1 + 5 折方差 | GroupKFold 按 repo 切折，LGBM+Ridge | 见 §8.3 |
| 4c | 教师信度：100 条双打分 κ / Spearman | 150 条交 `gmodel` 复核 | 见 §8.3 |
| 4d | 清洗前后质量分分布右移 + 分语言留存 | 分语言分位阈值 + `retention_by_lang` | 见 §8.3 |
| 4e | 去污报告 + 阈值敏感性 + Top-K 审计 | 10-gram 倒排 + 语义双信号，流式分块 | 见 §8.5 |
| 6 | bits-per-byte：清洗后显著下降（CI 不含 0） | `Qwen2.5-Coder-1.5B` + repo 级留出 + repo 级 bootstrap | 见 §8.6 |

### 2.2 三个关键决策

**① 3A 的分片计划必须"认布局"，不能让调用方记住目录形状**

M2 的真实产物有三种形态：扁平、datatrove `part-XXXXX`、以及语言目录再套一层 `part-*`
（`l2/<lang>/part-XXXXX/`）。`discover_shard_groups` + `plan_shard_units` 把三种形态统一展开成
确定的 `(全局索引 → 分片)` 映射，输出始终扁平且索引连续。**排序键用 POSIX 相对路径**，
因为 `output_index` 会进 `input_digest`，`os.sep` 会让同一份输入在 Linux/Windows 上算出不同指纹。

**② OOF 必须按 `repo_name` 分组，且 `group_keys` 要能降级**

同仓库的文件是近重复的：随机 KFold 会让同仓库样本同时出现在训练折与验证折，指标虚高。
但规范顺序是 3B 在 3C 之前 —— 那时还没有 `cluster_id`。因此 `group_keys` 按
`cluster_id` → `repo_name` → `doc_id` 依次降级，两种顺序都成立。

**③ bpb 要用"两种口径"而不是一个数**

规范写的是"清洗后语料相对原始语料显著下降"。但本项目的清洗是**保守**的：
Stage 0 已剥离元数据前缀，Stage 1 只做空白归一化、**不重写正文**。所以"同一篇文档清洗前后"
的 bpb 几乎不变（配对口径），而"过滤后整体池 vs 原始池"才显著下降（分布口径）。
把两者混引会得出错误结论 —— 报告里分了两张表。

### 2.3 环境修复（Ray 路径的前置）

```text
症状：ray 2.60 启动即 ImportError: cannot import name 'HTTPFileSystem'
      from 'fsspec.implementations.http'
根因：fsspec 的 http 模块延迟导入 aiohttp；aiohttp 缺失时 HTTPFileSystem 不存在，
      而 ray.data 的 path_util 在解析路径时会无条件引用它
修法：pip install aiohttp
```

装好后 Ray 路径跑通（数字见 §8.7）。此外 `torch` 的 cu128 修复已在 M2 记录 §2.3 固化。

## 3. `ray_embed_score.py` — 3A 向量抽取 + 3B 质量分类器

### 3.1 3A 的三条硬口径

1. **manifest 先写、分片后写**：`embed_manifest.json` 在第一个向量分片之前落盘，
   崩在中间不会留下"无法归属的向量分片"。
2. **续跑校验两样东西**：输入指纹（`(group, index, rows, sha256)` 摘要）与编码配置
   （模型/维度/截断长度/语言子集）。换模型或只跑一种语言，都必须重算 —— 否则同一份语料
   会有两种语义的向量。
3. **`limit_rows` 与 `resume` 互斥并直接抛错**：只编码前 N 行却写 `.done`，
   下次续跑会把残缺分片当已完成，剩下的行永久丢失。

### 3.2 3B 的四条硬口径

1. 教师抽样走**两遍流式**（先只读 `doc_id/lang/size_bytes`，再回捞选中行）：
   嵌套布局下 `list(iter_shard_rows(...))` 会返回 `[]`，而且 224 万条正文 ≈ 3.8 GB。
2. 打分**按 `id` 断点续跑**，预算按累计 token 熔断（实测 ¥16.47，上限 ¥45 未触发）。
3. `apply_quality_scores` 写 `quality_manifest.json`（输入指纹 + 阈值 + **分数指纹**）：
   重训模型后复用旧输出目录，会把新旧分数缝进同一份语料。
4. **NaN 语义分离**：未打分 → 保留且 `quality_score=NaN`（"未知"不等于"差"），
   只有有限分才参与淘汰与择优。

### 3.3 分语言阈值：`floor` 是抬高门槛的

`threshold = max(floor, bottom_quantile)`，然后 `score >= threshold` 才留。
`floor` 防的是"阈值太低什么都过"，**它会让分数整体偏低的语言更容易被清空**。
真正防清空的是 `retention_by_lang` + `--quality-min-retention`（默认 50%）告警。

## 4. `stream_decontam.py` — 3D 流式去污（本轮新建）

### 4.1 为什么必须流式

`sample_vecs @ bench_vecs.T` 是 224 万 × 1,833 ≈ 41 亿个 float32 ≈ 15 GB，规范明确禁止。
实现按「分片 → 4096 行分块」推进：每块只与 1,833 条评测向量相乘（约 29 MB），
**峰值内存与语料规模无关**。实测三语言合计 284 s，进程峰值 RSS 未随分片数增长。

### 4.2 两条信号各自抓什么

| 信号 | 抓到什么 | 抓不到什么 |
| :--- | :--- | :--- |
| 词级 10-gram 倒排 | 直接搬运题目正文/参考解的实现 | 换变量名、换写法的改写稿 |
| 语义余弦（阈值 0.85） | 改写版、翻译版（cpp 的 1,557 条语义命中里仅 699 条有 n-gram 命中） | 结构相似但语义无关的模板代码 |

`mode=any` 召回优先、`mode=both` 精度优先；报告给 0.80/0.85/0.90 的阈值敏感性表。

### 4.3 一个必须记住的约束：同索引同顺序

`corpus_dir` 与 `emb_dir` 必须逐片、逐行对应（3A 对 L2 的产物即是）。
若语料被过滤过（例如 3B 的 `scored/` 行数变少），按下标对齐会**静默错配** ——
因此缺失率 > 1% 直接抛错，确需部分对齐要显式 `allow_partial=True`。
最终集由 `kept_ids ∩ ¬removed` 合成（不是二次扫描正文）。

## 5. `bpb_eval.py` — 3E 零训练下游信号（本轮新建）

### 5.1 指标与留出划分

`bpb = Σ(-log2 p(token)) / len(text.encode("utf-8"))`：用字节数归一而不是 token 数，
这样不同 tokenizer 的模型可比。留出集按 `repo_name` 的稳定哈希划分（整仓库进出），
**bootstrap 也以 repo 为重采样单位** —— 同仓库文档不独立，按文档重采样会把 CI 压窄。

### 5.2 配对与分布

| 口径 | 回答的问题 | 实现 |
| :--- | :--- | :--- |
| **配对** | 同一篇文档清洗后是否更容易预测 | 从 `scored/` 抽 doc_id，回 `stage0` 取同一条正文 |
| **分布** | 过滤后的语料整体是否更容易预测 | 两侧独立抽样（原始池按语言过滤后抽、过滤后池直接抽），差异用独立双样本 bootstrap |

## 6. `semdedup_faiss.py` — 3C 的出口与质量分交接

- `--l3-quality-dir` + `restrict_to_kept`：只保留 3B 通过阈值的文档，并把 `quality_score`
  注入 `semdedup`，**簇内代表样本按质量分择优**而不是按原始行序。
- `--l3-kept-out`：写 `kept_ids.jsonl`（`doc_id/lang/cluster_id`）+ summary sidecar，
  流式 `tmp → fsync → os.replace`（2.24 M 行 ≈ 90 MB，不拼整串）。
- **不重写正文**：M4 打包时按 `doc_id` join 一次即可，省掉一次 2.24 M × 3.6 GB 的全量重写。

## 7. 实现过程中发现并修复的缺陷

| # | 缺陷 | 影响 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | `embed_manifest` 把"全语言"记成列表而非 `None` | 同一批数据两种写法指纹不同 → 无故拒绝续跑 | 归一化为 `None`（`108ae79`） |
| 2 | 续跑的 `rows_encoded` 只算新写分片 | 全续跑报 0 条，与磁盘实际矛盾 | 新增 `rows_on_disk`；`apply_quality_scores` 同改 |
| 3 | `_quality_order` 对 NaN 排序 | `sorted(key=(-nan, i))` 比较全为 False，择优静默失效 | `nan_to_num(..., nan=0.0)` |
| 4 | 分片计划排序键用 `os.sep` | Windows `\`(92) vs Linux `/`(47) → `output_index`/指纹跨机漂移 | 改 POSIX 相对路径 |
| 5 | 风险清单把 `floor` 说成"防清空" | 因果写反：floor 会抬高门槛、更容易清空 | 改 `retention_by_lang` + `--quality-min-retention` 告警 |
| 6 | 3D 读向量列名写成 `vector`，且未 cast float16 | 直接 KeyError；即便命中也会半精度累加 | 改 `embedding` + `astype(float32)` |
| 7 | 3D 对"语料被过滤"会静默跳过 | 大量文档 `usable=False` 而不报错，结果看似正常 | 缺失率 >1% 抛错；`allow_partial` 显式放行 |
| 8 | 3D 归因逻辑残留临时 `argmin` 代码 | 会把命中归因到错误题目 | 改为"语义 argmax 优先，否则最小题号" |
| 9 | 3E `holdout_fraction=1.0` 被拒 | "全量评测"无法表达 | 允许 `(0, 1]` |
| 10 | 3E 配对差值≈0 被当成"清洗无效" | 会得出与事实相反的结论 | 增 `--unpaired` 分布比较 + 独立双样本 `delta_ci` |
| 11 | 3E 顶层均值在三语言间相同 | 分语言跑却报"混合池"数字 | 单语言时用该语言均值 |
| 12 | 3E 抽样跨语言 | Stage 0 的 60 分片按语言顺序写，只扫前 8 片全是 python → js/cpp 变成跨语言比较 | `_scan_rows` 按语言过滤 + `max_rows` 提前停止 |
| 13 | Ray 路径 `ImportError: HTTPFileSystem` | Ray 完全不可用 | 缺 `aiohttp`（fsspec 的 http 模块延迟导入） |
| 14 | 教师续跑产生重复计费 | 两次启动共 12,182 次调用（唯一 doc_id 7,500） | 观测并记录：按 `id` 去重只对已落盘的成功记录生效 |

## 8. 实测结果（详见报告 03）

### 8.1 留存漏斗

| 阶段 | 文档数 | 相对上一阶段 | 相对 Stage 0 |
| :--- | ---: | ---: | ---: |
| Stage 0 摄入 | 3,000,000 | — | 100% |
| Stage 1 六级清洗 | 2,734,673 | 91.2% | 91.2% |
| L1 精确去重 + 仓库截断 | 2,532,038 | 92.6% | 84.4% |
| L2 外存 MinHash | 2,243,656 | 88.6% | 74.8% |
| 3B 质量过滤（底部 25%） | 1,682,742 | 75.0% | 56.1% |
| 3C L3 语义去重 | 1,478,665 | 87.9% | 49.3% |
| 3D 去污（与 L3 交集后） | **1,473,972** | 99.7% | **49.1%** |

### 8.2 3A 向量抽取（`BAAI/bge-small-en-v1.5`，GPU）

| 语言 | 文档数 | docs/s | 耗时 | 向量分片 | 磁盘 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| python | 923,588 | 936.71 | 16.6 min | 64 | 677 MB |
| javascript | 742,939 | 934.65 | 13.4 min | 64 | 545 MB |
| cpp | 577,129 | 910.57 | 12.2 min | 64 | 424 MB |
| **合计** | **2,243,656** | **~918** | **42.2 min** | 192 | **1.7 GB** |

向量以 `float16` 存储（384 维），读回后 cast 到 float32 再做点积。表中 `docs/s` 为编码吞吐，`耗时` 为墙钟总耗时（含模型加载与提交；按总墙钟 42.2 min 折算整体端到端约 886 docs/s）。

### 8.3 3B 教师蒸馏

| 项 | 值 |
| :--- | :--- |
| 主模型 / 双打分模型 | `dfmodel`（deepseek，网关 `litellm.infox-med.com`）/ `gmodel`（GLM，同 URL 同密钥） |
| 抽样 | 7,500 条（python 3,000 / javascript 2,500 / cpp 2,000） |
| 成功 / 跳过 / 失败 | 7,500 / 2,816 / 0（2,816 为二次续跑命中缓存的跳过数，最终 7,500 条全部齐备） |
| 实际花费 | **¥16.47**（上限 ¥45，未熔断） |
| 双打分 κ（二次加权） | **0.746**（Spearman 0.746，完全一致 68.7%，n=150） |

**OOF（GroupKFold 按 repo，LGBM + Ridge 各半）**

| 语言 | n | Spearman | MAE | F1@4.0 |
| :--- | ---: | ---: | ---: | ---: |
| python | 3,000 | 0.584 | 0.508 | 0.000 |
| javascript | 2,500 | **0.619** | 0.503 | 0.000 |
| cpp | 2,000 | 0.537 | 0.534 | 0.004 |

**阈值与留存**（`floor=2.2` 未生效，三个分位阈值都高于它）

| 语言 | P10 | P25 | P50 | P75 | P90 | 阈值 | 留存 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| python | 2.00 | 2.43 | 2.81 | 3.07 | 3.28 | 2.4312 | 75.0% |
| javascript | 1.83 | 2.25 | 2.65 | 2.94 | 3.14 | 2.2541 | 75.0% |
| cpp | 2.25 | 2.70 | 3.03 | 3.27 | 3.46 | 2.6992 | 75.0% |

### 8.4 3C L3 全量（K-Means 1024 簇，阈值 0.92）

| 语言 | 输入（3B 保留） | 保留 | 删除率 | 耗时 |
| :--- | ---: | ---: | ---: | ---: |
| python | 692,691 | 647,165 | 6.6% | ~47 s |
| javascript | 557,204 | 483,298 | 13.3% | ~38 s |
| cpp | 432,847 | 348,202 | **19.6%** | 32.1 s（13,475 docs/s） |
| **合计** | **1,682,742** | **1,478,665** | **12.1%** | ~2 min |

C++ 删除率最高（模板/头文件高度同构），与 L2 的结论相反（C++ 的 MinHash 删除率最低 3.2%）——
说明 **L2 抓字面、L3 抓语义**。

### 8.5 3D 流式去污（`mode=any`，阈值 0.85）

| 语言 | 文档数 | 删除 | 删除率 | N-gram 命中 | 语义命中 | 耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| python | 923,588 | 4,723 | 0.511% | 3,785 | 986 | 123 s |
| javascript | 742,939 | 479 | 0.065% | 446 | 33 | 78 s |
| cpp | 577,129 | 2,254 | 0.391% | 699 | 1,557 | 83 s |
| **合计** | **2,243,656** | **7,456** | **0.332%** | 4,930 | 2,576 | 284 s |

阈值敏感性（语义单信号）：python 8,797/986/70、js 505/33/1、cpp 28,064/1,557/4
（对应 0.80/0.85/0.90）。cpp 在 0.80 的大面积命中，正是"单一阈值不能一刀切"的证据。

与 3C 的交集：7,456 条中被 L3 保留的 4,693 条（py 3,244 / js 364 / cpp 1,085）才是真正下线。

### 8.6 3E bits-per-byte（`Qwen/Qwen2.5-Coder-1.5B`，留出 repo 10%）

**配对（同一批 doc_id，原文 → 清洗后；`Δ = before − after`）**：
py `0.2777 → 0.2780`（Δ = −0.000249）/ js `0.3124 → 0.3126`（Δ = −0.000133）/ cpp `0.2454 → 0.2457`（Δ = −0.000278），
三个 95% CI 都含 0 → **不显著**。

**分布（原始池 vs 过滤后池，每语言 400 条；`Δ = after − before`，负值为更好）**

| 语言 | bpb 原始池 | bpb 过滤后 | Δ (after−before) | Δ% | 95% CI | 显著 |
| :--- | ---: | ---: | ---: | ---: | :--- | :---: |
| python | 0.3335 | 0.2884 | −0.0450 | −13.5% | [−0.0823, −0.0095] | ✅ |
| javascript | 0.3921 | 0.3079 | −0.0842 | −21.5% | [−0.1319, −0.0449] | ✅ |
| cpp | 0.2695 | 0.2360 | −0.0335 | −12.4% | [−0.0606, −0.0061] | ✅ |

### 8.7 3A 的 Ray Data 对照（验收 4a）

cpp、单 GPU actor：**620.5 s / 930.12 docs/s / 峰值 RSS 499 MB / 289 分片**；
本地单进程：**732 s / 910.57 docs/s / VmHWM 1.76 GB / 64 分片**。

Ray 吞吐 +2.1%，驱动进程峰值内存 −72%（边算边写，不把整语料堆在驱动里）。
两者分片数不同（289 vs 64），**只能比吞吐/内存，不能逐分片对比**。

## 9. 已知偏差与限制（如实登记）

| # | 限制 | 说明 |
| :--- | :--- | :--- |
| 1 | **F1@4.0 ≈ 0** | 教师分 ≥4 仅 13.8%，集成预测集中在 2.7（P90≈3.3）；排序能力可用（Spearman 0.54–0.62），**"绝对分 ≥4 = 高质量"在本模型上不成立**。下游选高分池必须按分位数 |
| 2 | **bpb 两种口径不可混引** | 配对 ≈0（清洗不重写正文，属设计选择）；分布显著下降（过滤）。混引会得出相反结论 |
| 3 | **3D 在 L2 语料上跑** | 与 `emb/` 严格 1:1；与 L3 的交集用 id 集合运算合成。若在 `scored/` 上直接跑会因行数变少而错配（已加 1% 缺失率守卫） |
| 4 | **教师重复计费** | 中断重启会产生重复调用（本轮 12,182 次 vs 唯一 7,500）；预算熔断按累计 token 估算 |
| 5 | **3E 抽样为分片抽稀** | "前 8 个分片 × 400 条/语言"，非全量；已按语言过滤（否则会跨语言比较） |
| 6 | **L3 不重写正文** | `kept_ids.jsonl` + join；`scored/` 仍含 L3 已删文档（2.9 GB） |
| 7 | **Ray 只跑 cpp 单语言** | 未做三语言 Ray 全量；分片数不可比 |
| 8 | **阈值与模型强相关** | L3 的 0.92 只对 bge-small 有意义（见报告 02 §6） |
| 9 | **3D 用 `any` 模式** | 召回优先；`both` 模式的精度/召回权衡未做大规模实测，只在阈值表里给了语义单信号的分布 |

## 10. 复现与维护

```bash
# 3A（三语言，GPU）
for lang in python javascript cpp; do
  python scripts/run_scale_stage.py --stage 3 --only embed \
    --stage1-dir data/scale/dedup/l2/$lang --emb-dir data/scale/dedup/emb/$lang \
    --embed-device cuda --embed-batch-size 256
done

# 3A（Ray 对照，单语言）
python scripts/run_scale_stage.py --stage 3 --only embed --embed-ray --langs cpp \
  --shards-per-lang 16 --stage1-dir data/scale/dedup/l2/cpp \
  --emb-dir data/scale/dedup/emb_ray/cpp --embed-actors 1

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

# 3D（每语言一次，题库在 data/benchmarks/，不入库）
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

**日常纪律**

- **manifest 先写、分片后写**：崩在中间不留无主产物。
- **续跑校验输入指纹 + 配置指纹**，报告里区分"本次新增"与"磁盘累计"（`rows_on_disk`）。
- **NaN 语义要分离**：未打分 ≠ 低质量；排序前先 `nan_to_num`。
- **跨机指纹只用 POSIX 相对路径**（名字和排序键都是）。
- **要 1:1 对齐就显式守卫缺失率**，不能静默跳过。
- **bpb 的"清洗"与"过滤"是两件事**，报告里分表。
- **流式任务先问"最坏情况的矩阵有多大"**：3D 的一次性矩阵必须与语料规模无关。

## 11. 下一步（M4）

| M4 任务 | 依赖 M3 的什么 |
| :--- | :--- |
| 4A `mmap_packer`（配比 + 仓库级拼接 + FIM + uint16/uint32） | `l3/<lang>/kept_ids.jsonl` + `scored/<lang>` 正文 + `decontam/<lang>/removed.jsonl` |
| 4B V1 种子导出（AST 函数抽取 + 聚类多样采样） | 最终 1,473,972 条 + `cluster_id` |
| 4C 跨阶段契约测试（11 列 schema、mmap 回读） | 本阶段冻结的 `CodeFileRecord` 契约 |

**M4 开机前必须先做两件事**：

1. 按 `kept_ids ∩ ¬removed` 落盘最终清单（本轮只算了总数 1,473,972，没落文件）；
2. 打包时**不要整目录扫 `scored/`** —— 它含 L3 已删的 12% 死数据（2.9 GB 里约 0.35 GB 是死重）。
