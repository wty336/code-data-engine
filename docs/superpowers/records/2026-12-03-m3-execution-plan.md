# M3 完成记录：向量抽取（3A）、质量分类器蒸馏（3B）、L3 全量、流式去污（3D）与 bits-per-byte（3E）

> 状态：**代码全部完成并在云端跑完全量**（2026-12-04）。本文档由 M3 执行计划原地改写而来
> （同一份文件只保留一个，收口即改写 —— M2 的教训）。
> 上游产出见 [M2 完成记录](2026-12-03-m2-completion-record.md) 与
> [报告 02](../../../reports_scale/02_dedup_scale_and_v1_benchmark.md)；
> 本次数字见 [报告 03](../../../reports_scale/03_embedding_and_quality_classifier.md)。

## 1. 模块总览

| # | 模块 | 行数 | 单测 | 状态 |
| :--- | :--- | ---: | ---: | :--- |
| 1 | `src/scale/ray_embed_score.py`（3A + 3B） | 2,150 | 87 | ✅ |
| 2 | `src/scale/semdedup_faiss.py`（3C 出口 / 读取） | 552 | 15 | ✅ |
| 3 | **`src/scale/stream_decontam.py`（3D，新建）** | 523 | **9** | ✅ |
| 4 | **`src/scale/bpb_eval.py`（3E，新建）** | 782 | **7** | ✅ |
| 5 | 驱动 `--stage 3 --only embed,teacher,score,apply` + `--stage 2 --only l3` | 1,234 | — | ✅ |

```text
pytest -q → 593 passed, 7 skipped（本地）；云端 598 passed, 2 skipped
ruff check src scripts tests → 本次改动全绿（仓库仍有 5 条历史告警，未动）
```

## 2. 验收结果（spec §1.2）

| # | 验收要求 | 结果 |
| :--- | :--- | :--- |
| 4a | 3A 端到端 docs/s 与 GPU 利用率 | ✅ 本地 python 936.71 / js 934.65 / cpp 910.57 docs/s（42.2 min）；**Ray 路径 cpp 930.12 docs/s、峰值 RSS 499 MB（本地 1.76 GB）** |
| 4b | 分语言 OOF Spearman/MAE/F1 + 5 折方差 | ✅ Spearman 0.584 / 0.619 / 0.537；**F1@4.0 ≈ 0（如实报告）** |
| 4c | 教师信度：100 双打分 κ / Spearman | ✅ 150 条：κ 0.746、Spearman 0.746、完全一致 68.7% |
| 4d | 清洗前后质量分分布与分语言留存 | ✅ P10–P90 见报告 03 §3.3；三语言留存各 75% |
| 4e | 去污报告 + 阈值敏感性 + Top-K 审计 | ✅ 三语言 0.511% / 0.065% / 0.391%，阈值表 0.80/0.85/0.90 |
| 6 | bits-per-byte：清洗后显著下降（CI 不含 0） | ✅ py −13.5%、js −21.5%、cpp −12.4%，**三语言 CI 均不含 0** |

**最终交付 1,473,972 条**（Python 643,921 / JS 482,934 / C++ 347,117）= Stage 0 的 **49.1%**。

## 3. 3A：向量抽取

**分片计划统一三种布局**（扁平 / datatrove `part-XXXXX` / 语言目录套 `part-*`）：
`discover_shard_groups` + `plan_shard_units` 把任意形态展开成确定的
`(全局索引 → 分片)` 映射，输出始终扁平且索引连续。

**三条硬口径**

1. `embed_manifest.json` 在**第一个分片之前**写入：崩在中间不会留下无法归属的向量分片；
2. 续跑校验**输入指纹**（`(group, index, rows, sha256)` 摘要）与**编码配置**（模型/维度/截断/语言子集），
   换模型或换语言子集必须重算；
3. `limit_rows` 与 `resume` **互斥并直接抛错** —— 只编码前 N 行却写 `.done`，下次续跑会把残缺分片当完成。

**Ray 路径**：`map_batches` 在 CPU 侧先按语言过滤再截断（否则 `--langs` 在 Ray 路径会静默失效），
GPU actor 只做 `encode`。**实测前先撞到一个环境坑**：ray 2.60 的 `path_util` 依赖
`fsspec.implementations.http.HTTPFileSystem`，而 `aiohttp` 缺失时该名字不存在 →
`ImportError`。装 `aiohttp` 后 Ray 路径跑通。

## 4. 3B：质量分类器蒸馏

**流程**：教师抽样（两遍流式，先读 `doc_id/lang/size_bytes` 再回捞选中行）→ LLM 打分
（按 `id` 断点续跑、预算熔断）→ 100+ 条双打分 κ → GroupKFold OOF 蒸馏（LGBM + Ridge 各半）
→ 全量打分（2.24 M）→ 分语言阈值回写 `scored/`。

**四条硬口径**

1. **`group_keys` 自动降级**（`cluster_id` → `repo_name` → `doc_id`）：规范顺序是 3B 在 3C 之前，
   此时还没有 `cluster_id`；降级链保证两种顺序都成立；
2. **OOF 必须按 repo 分组**：同仓库文件近重复，随机 KFold 会把指标抬高；
3. `apply_quality_scores` 的 `quality_manifest.json` 记 **输入指纹 + 阈值 + 分数指纹**：
   重训模型后复用旧输出目录会把新旧分数缝进同一份语料；
4. **NaN 语义分离**：未打分 → 保留且 `quality_score=NaN`（"未知"不等于"差"），只有有限分才参与淘汰与择优。

**分语言阈值**：`max(floor, bottom_quantile)`。注意 `floor` 是**抬高**门槛的，防的是阈值太低，
不是防清空；防清空靠 `retention_by_lang` + `--quality-min-retention`（默认 50%）告警。

## 5. 3C：L3 全量 SemDeDup

- 输入 = 3A 向量 + **3B 的 `scored/` 保留集与质量分**（`--l3-quality-dir` + `restrict_to_kept`）；
  不接这一步，L3 会在未裁剪池上聚类、并按原始行序而非质量分选簇内代表。
- 输出 = `kept_ids.jsonl`（`doc_id/lang/cluster_id`）+ summary sidecar，**不重写正文**：
  M4 打包时按 doc_id join 一次即可，省掉一次 2.24 M × 3.6 GB 的全量重写。
- 写盘走 `tmp → fsync → os.replace`，2.24 M 行不拼整串。

## 6. 3D：流式去污（本轮新建）

**为什么流式**：`sample_vecs @ bench_vecs.T` 是 224 万 × 1,833 ≈ 15 GB，规范明确禁止。
实现按「分片 → 4096 行分块」推进，每次只与 1,833 条评测向量相乘（约 29 MB），
峰值内存与语料规模无关。

**两条信号**：词级 10-gram 倒排（精确记忆）+ 语义余弦（改写/翻译）。`mode=any` 召回优先、
`mode=both` 精度优先，报告给阈值敏感性表（0.80/0.85/0.90）。

**一个必须记住的约束**：`corpus_dir` 与 `emb_dir` 必须**同索引同顺序**（3A 对 L2 的产物即是）。
若语料被过滤过（`scored/` 行数变少），按下标对齐会静默错配 —— 因此缺失率 >1% 直接报错，
确需部分对齐要显式 `--allow-partial`。最终集由 `kept_ids ∩ ¬removed` 合成。

## 7. 3E：bits-per-byte（本轮新建）

`bpb = Σ(-log2 p) / len(utf8 bytes)`，用 `Qwen/Qwen2.5-Coder-1.5B`（spec D3），
按 `repo_name` 稳定哈希划分 10% 留出集（整仓库进出，防同仓库泄漏）。

**两种口径，必须分开写**

| 口径 | 问题 | 结果 |
| :--- | :--- | :--- |
| **配对**（同一 `doc_id`：原文 → 清洗后） | 清洗是否让同一篇文档更容易预测 | Δ ≈ −0.0002（<0.03%），**不显著** |
| **分布**（原始池 vs 过滤后池，独立抽样） | 过滤是否让整体语料更容易预测 | py −13.5% / js −21.5% / cpp −12.4%，**三语言 CI 均不含 0** |

配对差值≈0 是**设计选择**：Stage 0 已剥离元数据前缀，Stage 1 只做空白归一化、不重写正文。
显著下降来自**过滤**（去重/质量/去污）。把两者混引会得出错误结论。

## 8. 实测结果（详见报告 03）

| 阶段 | 输入 | 输出 | 关键指标 |
| :--- | ---: | ---: | :--- |
| 3A 向量 | 2,243,656 | 1.7 GB / 192 分片 | 910–937 docs/s，42.2 min |
| 3B 教师 | 7,500 | 7,500 分 | ¥16.47；κ 0.746；失败 0 |
| 3B OOF | 7,500 | — | Spearman 0.584/0.619/0.537；F1@4 ≈ 0 |
| 3B apply | 2,243,656 | 1,682,742 | 三语言各留 75%，阈值 2.4312/2.2541/2.6992 |
| 3C L3 | 1,682,742 | 1,478,665 | 12.1% 删除；13,475 docs/s；cpp 19.6% 最高 |
| 3D 去污 | 2,243,656 | 7,456 命中 | 0.332%；与 L3 交集 4,693 |
| 3E 分布 | 各 400 条 | — | −13.5% / −21.5% / −12.4%，全显著 |
| Ray 对照 | 577,129（cpp） | — | 930.12 docs/s；峰值 RSS 499 MB（本地 1,760 MB） |
| **最终** | — | **1,473,972** | Stage 0 的 49.1% |

## 9. 本轮发现并修复的缺陷

| # | 缺陷 | 影响 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | `embed_manifest` 把"全语言"记成列表而非 `None` | 同一批数据两种写法指纹不同 → 无故拒绝续跑 | 归一化为 `None`（`108ae79`） |
| 2 | 续跑的 `rows_encoded` 只算新写分片 | 全续跑报 0 条，与磁盘实际矛盾 | 新增 `rows_on_disk`；`apply_quality_scores` 同改 |
| 3 | `_quality_order` 对 NaN 排序 | `sorted(key=(-nan, i))` 比较全 False，择优静默失效 | `nan_to_num(..., nan=0.0)` |
| 4 | 分片计划排序键用 `os.sep` | Windows `\`(92) vs Linux `/`(47) → `output_index`/指纹跨机漂移 | 改 POSIX 相对路径 |
| 5 | 风险清单把 `floor` 说成"防清空" | 因果写反：floor 会抬高门槛、更容易清空 | 改 `retention_by_lang` + `--quality-min-retention` 告警 |
| 6 | 3D 读向量列名写成 `vector`，且未 cast float16 | 直接 KeyError；即便命中也会半精度累加 | 改 `embedding` + `astype(float32)` |
| 7 | 3D 对"语料被过滤"会静默跳过 | 大量文档 `usable=False` 而不报错 | 缺失率 >1% 抛错；`allow_partial` 显式放行 |
| 8 | 3D 归因逻辑残留临时 `argmin` 代码 | 归因到错误题目 | 改为"语义 argmax 优先，否则最小题号" |
| 9 | 3E `holdout_fraction=1.0` 被拒 | 全量评测无法表达 | 允许 `(0, 1]` |
| 10 | 3E 配对差值≈0 被当成"清洗无效" | 会得出错误结论 | 增 `--unpaired` 分布比较 + `delta_ci` |
| 11 | 3E 顶层均值在三语言间相同 | 分语言跑却报混合池数字 | 单语言时用该语言均值 |
| 12 | 3E 抽样跨语言 | Stage 0 分片按语言顺序写，只扫前 8 片全是 python → js/cpp 变成跨语言比较 | `_scan_rows` 按语言过滤 + `max_rows` 提前停止 |
| 13 | Ray 路径 `ImportError: HTTPFileSystem` | Ray 完全不可用 | 缺 `aiohttp`，装上即可（fsspec 的 http 模块延迟导入） |
| 14 | 教师续跑产生重复计费 | 两次启动共 12,182 次调用（唯一 7,500） | 观测并记录：按 `id` 去重只对"已落盘的成功记录"生效 |

## 10. 已知限制

| # | 限制 | 说明 |
| :--- | :--- | :--- |
| 1 | **F1@4.0 ≈ 0** | 教师分 ≥4 仅 13.8%，预测集中在 2.7；排序可用、绝对阈值不可用。下游选高分池应按分位数 |
| 2 | **bpb 两种口径不可混引** | 配对≈0（不重写正文）；分布显著下降（过滤）。报告必须分开写 |
| 3 | **3D 在 L2 上跑** | 与 `emb/` 1:1；与 L3 的交集用 id 集合运算合成，不是二次扫描 |
| 4 | **教师重复计费** | 中断重启会产生重复调用；预算熔断按累计 token 估算，实测 ¥16.47 |
| 5 | **3E 抽样为分片抽稀** | "前 8 个分片 × 400 条/语言"，非全量；已按语言过滤 |
| 6 | **L3 不重写正文** | `kept_ids.jsonl` + join；`scored/` 仍含 L3 已删文档（2.9 GB） |
| 7 | **Ray 只跑 cpp 单语言对照** | cpp 930.12 docs/s / RSS 499 MB；未做三语言 Ray 全量，分片数（289）与本地（64）不同，只能比吞吐/内存 |
| 8 | **阈值与模型强相关** | L3 的 0.92 只对 bge-small 有意义（报告 02 §6） |

## 11. 日常纪律

- **manifest 先写、分片后写**：崩在中间不留无主产物。
- **续跑必须校验输入指纹 + 配置指纹**，且报告里区分"本次新增"与"磁盘累计"。
- **NaN 语义要分离**：未打分 ≠ 低质量；排序前先 `nan_to_num`。
- **跨机指纹只用 POSIX 相对路径**（名字和排序键都是）。
- **过滤后仍要 1:1 对齐的场合，必须显式守卫缺失率**，不能静默跳过。
- **bpb 的"清洗"与"过滤"是两件事**，报告里分表。
- **流式任务先问"最坏情况的矩阵有多大"**：3D 的一次性矩阵必须与语料规模无关。

## 12. 下一步（M4）

| M4 任务 | 依赖 M3 的什么 |
| :--- | :--- |
| 4A `mmap_packer`（配比 + 仓库级拼接 + FIM + uint16/uint32） | `l3/<lang>/kept_ids.jsonl` + `scored/<lang>` 正文 + `decontam/<lang>/removed.jsonl` |
| 4B V1 种子导出（AST 函数抽取 + 聚类多样采样） | 最终 1,473,972 条 + `cluster_id` |
| 4C 跨阶段契约测试（11 列 schema、mmap 回读） | 本阶段冻结的 `CodeFileRecord` 契约 |

**M4 开机前必须做**：按 `kept_ids ∩ ¬removed` 生成最终清单（本轮已算好总数，落盘建议在 M4 第一步）；
`scored/` 目录保留但不要在打包时整目录扫描（含 L3 已删文档）。
