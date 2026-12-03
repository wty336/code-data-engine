# M3 执行计划：向量抽取（3A）与质量分类器蒸馏（3B）

> 状态：**3A/3B 代码与 CLI 已完成（3A/3B 84 条 + L3 15 条单测），输入已就绪，
> 云端未跑真实规模**。
> 本文档在 **M2 收口（2026-12-03）之后**修订过一次：M2 的真实产物暴露出三处与
> 先前假设不符的地方，已在 §2 列出并全部落地到代码里。
> 上游产出见 [M2 完成记录](2026-12-03-m2-completion-record.md)、
> [报告 02](../../../reports_scale/02_dedup_scale_and_v1_benchmark.md)、
> [M1 完成记录](2026-12-03-m1-completion-record.md)。

## 1. 依赖矩阵（M2 收口后更新）

判断标准只有一条：代码依赖的是**契约**还是**数据**。契约（11 列 schema、`.done` 语义、
`load_embeddings` 的 4 列向量布局）在 M1 冻结；数据现在也已就位。

| M3 子模块 | 依赖 | 状态 | 何时能出数字 |
| :--- | :--- | :--- | :--- |
| **3A 向量抽取（本地）** | L2 幸存池 2,243,656 条 | ✅ 代码完成 | 现在就能跑（GPU 合计约 46 分钟） |
| **3A 向量抽取（Ray + GPU）** | 同上 + 4090 空闲 | ✅ 代码完成 | GPU 机空闲时 |
| **3B 教师抽样** | L2 幸存池（规范要求） | ✅ 代码 + CLI（`--only teacher`） | 现在就能抽 |
| **3B 教师打分** | API key + ¥25 预算 | ✅ 代码 + CLI（按 doc_id 续跑） | 需要预算批准 |
| **3B OOF 蒸馏 / 全量打分 / 阈值回写** | 教师标签 + 3A 向量 | ✅ 代码 + CLI（`--only score` / `apply`） | 教师打分之后 |
| **3C L3 全量 SemDeDup** | 3A 向量 + **3B 的 `scored/`** | ✅ 模块 + 保留集出口 + **质量分交接**（`--l3-kept-out` / `--l3-quality-dir`） | 3B 回写之后 |
| **3D 流式去污** | L2/L3 幸存池 | ❌ 未开始 | 下一步 |
| **3E bits-per-byte** | 基座模型待定（D3） | ❌ 未开始 | 定模型后 |

**关键结论不变**：`semdedup_faiss` 的输入就是 3A 产出的向量分片，所以 3A 是 M2 的
L3 的前置，不是并行抢跑。M2 收口后这条依赖已经兑现：L2 干净池就位，只差向量。

## 2. M2 收口后的修正（已落地）

| # | 先前假设 | M2 的真实情况 | 已做的修正 |
| :--- | :--- | :--- | :--- |
| 1 | 3A 输入是 Stage 1 的 2,734,673 条，扁平 `shard_*.parquet` | 真实输入是 **L2 幸存池 2,243,656 条**，布局是 `l2/<lang>/part-XXXXX/shard_XXXXX.parquet` 两层嵌套 | 新增 `discover_shard_groups` / `plan_shard_units`：扁平、part 目录、语言目录三种形态统一展开；输出始终扁平 + 全局连续索引 |
| 2 | 1:1 靠「输入索引 = 输出索引」就够 | M2 在 `steps.py` 踩过「输入变了却沿用旧 `.done`，新文档被静默丢弃」（2026-12-03 云端实测） | 新增 `embed_manifest.json`：写分片**之前**先落 `(group, input_index, rows, sha256)` 全量映射 + 编码配置；续跑校验指纹，不一致直接报错 |
| 3 | 质量分类器按仓库分组即可 | M2 记录 §10 说 3B 还依赖 L3 的 `cluster_id`；但规范顺序是 3B 在 3C 之前，此时 `cluster_id` 还是 null | 新增 `group_keys`：`cluster_id` → `repo_name` → `doc_id` 依次降级，谁有就用谁，两种顺序都成立 |

另有一批判定收口时补的修正（其中第 4 条是评审指出的数据流断链）：

* 分组名用 **POSIX 相对路径**（`as_posix()`）：manifest 可能在 Linux 云端写、Windows 本地读，
  用 `os.sep` 会让同一份输入在两台机器上算出不同指纹（本地单测实测踩到）。
* `run_local_embed` 增加 `reused_existing` 标记：全部命中 `.done` 时 `docs_per_sec` 报
  `None` 而不是 0 或一个漂亮的小数 —— 与报告 02 §6 第 6 条同一纪律。
* 3B 的 `apply_quality_scores` 同样加 `quality_manifest.json`（输入 + 阈值 + **分数指纹**）：
  换了模型重打分却复用旧输出目录，会把新旧分数缝进同一份语料。
* **3B → 3C 交接**：新增 `--l3-quality-dir` 与 `restrict_to_kept`。3A 写出的向量质量分是
  NaN、且仍含 3B 已淘汰的文档；不接这一步，L3 会在未裁剪的 L2 池上聚类，并按原始行序
  而不是质量分选择簇内代表样本（详见 §5 步骤 4）。
* `load_embeddings` 改为 Arrow `flatten().to_numpy()` + 按行数预分配：923,588 × 384 的
  `to_pylist()` 会瞬时构造约 3.55 亿个 Python float，是 M3 最大的单点内存风险。
* **分组排序键**用 POSIX 相对路径（`relative_to(root).as_posix()`），不只是分组**名**：
  `str(path)` 在 Windows 是 `\\`(92)、Linux 是 `/`(47)，`x/part-00000` 与 `x0part`
  这一对会给出相反的 `output_index`，进而算出不同的 `input_digest`。
* `run_local_embed` / `apply_quality_scores` 增加 **`rows_on_disk`**：续跑时
  `rows_encoded` 只算本次新写，必须另有字段给出磁盘实际条数，否则"全续跑 = 0 条"会误导。
* `_quality_order` 对 **NaN** 做 `nan→0.0` 降级：`sorted(key=(-nan, i))` 比较全为 False，
  排序结果未定义，择优会静默失效。
* `apply_quality_scores` 输出 **`retention_by_lang` + `warnings`**：分语言阈值可能把某语言
  清空，必须在 summary 里显式暴露（`--quality-min-retention`，默认 50%）。

## 3. 模块现状

| 模块 | 行数 | 单测 | 说明 |
| :--- | ---: | ---: | :--- |
| `src/scale/ray_embed_score.py` | 2,150 | **84** | 3A 文本/编码/分片计划/manifest/本地与 Ray 路径 + 3B 特征/OOF/教师打分/阈值/回写 |
| `tests/test_scale_embed_score.py` | 1,213 | — | 假编码器 + 假教师 backend；含嵌套布局、指纹拒绝、配置变更拒绝 |
| `src/scale/semdedup_faiss.py`（L3 出口 / 读取） | 552 | **15** | `load_embedding_langs`、`write_kept_documents`、`restrict_to_kept`；`load_embeddings` 改零拷贝读取 |
| 驱动（`--stage 3 --only embed,teacher,score,apply` + `--stage 2 --only l3`） | 1,234 | 5 | 3A/3B 全链路编排、本地/Ray、`--l3-quality-dir` / `--l3-kept-out`；子步骤按依赖顺序执行 |

本地验证（Windows，`cde-data`）：

```text
pytest -q                          → 574 passed, 7 skipped
ruff check src/scale scripts tests → 本次改动全过（仓库仍有 5 条历史告警，未动）
```

## 4. 已固化的口径（写进代码，不靠人记）

| # | 口径 | 为什么 |
| :--- | :--- | :--- |
| 1 | 输入文本 = `content` 头部，不是 V1 的 `instruction` | V2 预训练语料没有 instruction 列；V1 对比在 `benchmark_v1_vs_v2` 做，不能混表 |
| 2 | 截断按字符预算 2,048（≈512 token 上界），传 tokenizer 则按真 token | 224 万条逐条 tokenizer 是额外 CPU 阶段且与 GPU 抢资源 |
| 3 | 向量 float16 list，4 列 `doc_id/lang/embedding/quality_score` | 2.24 M × 384 × 2 B ≈ **1.72 GB**；列名是 `load_embeddings` 的隐式契约 |
| 4 | 向量必须有限，NaN/维度不符在写盘前抛异常 | NaN 会让 `cos >= threshold` 恒 False → 去重静默失效 |
| 5 | **输入指纹 + 配置指纹进 manifest，续跑必须一致** | M2 的「输入变了沿用 .done」事故的等价防线；3B 额外校验阈值与分数指纹 |
| 6 | 按语言建 emb 目录（`emb/python`、`emb/javascript`、`emb/cpp`） | L3 本来就按语言聚类；混在一起会让跨语言模板互撞、K 被三种分布摊薄 |
| 7 | 质量特征从 `ast_metrics_json` **读**，不重解析 tree-sitter | Stage 1 已解析落盘；重解析等于让 224 万条再付一遍 |
| 8 | OOF 分组 `cluster_id` → `repo_name` → `doc_id` | 有 3C 簇就用最严的（近重复必同折），没有就按仓库 |
| 9 | F1 正类固定 `label >= 4`；阈值按语言分位 + `floor=2.2` | 自适应阈值让 F1 好看但不可比；全局阈值会把 C++ 整种语言清空 |
| 10 | `limit_rows` 与 `resume=True` 禁止组合 | 只编码前 N 行却写 `.done`，续跑把残缺分片当完成 |
| 11 | Ray 路径不写 manifest，`score_shards` 明确拒绝 | 静默错 join 比报错危险 |
| 12 | **3C 必须吃 3B 的淘汰集与质量分**（`--l3-quality-dir`），且 NaN 不参与择优 | 否则 L3 在未裁剪池上跑，簇内代表样本按原始行序而非质量分选 |
| 13 | 嵌套布局下 `iter_shard_rows` 返回空 → 抽样走 `stream_teacher_sample`（`plan_shard_units` + 两遍流式） | 顶层没有 `.done`；且 224 万条正文不能一次进内存 |
| 14 | Stage 3 子步骤按**依赖顺序**执行（embed→teacher→score→apply），`--only` 只是选择跑哪些 | 书写顺序不该让 score 抢在 embed 前面；依赖顺序是固定的 |

## 5. 执行步骤（按 M2 的真实路径）

### 步骤 1：3A 按语言抽向量（GPU 约 819 docs/s）

```bash
for lang in python javascript cpp; do
  python scripts/run_scale_stage.py --stage 3 --langs "$lang" \
    --stage1-dir "data/scale/dedup/l2/$lang" \
    --emb-dir "data/scale/dedup/emb/$lang" \
    --embed-device cuda
done
```

预期：Py 923,588 / JS 742,939 / C++ 577,129 条，按 M2 实测 819 docs/s 约
**18.8 / 15.1 / 11.7 分钟**（合计 ≈ 46 分钟）；产物体积 ≈ 0.71 / 0.57 / 0.44 GB。
断点续跑只看 `emb/<lang>/shard_XXXXX.done`；换模型或改 `--embed-max-chars` 会被
manifest 拒绝（必须换目录重算）。

### 步骤 2：3B 教师抽样与打分（先 B 后 C）

```bash
# 抽样 + 打分；按 doc_id 断点续跑，重跑不会重复计费。
python scripts/run_scale_stage.py --stage 3 --only teacher \
  --langs python,javascript,cpp --teacher-sample 1200,600,600 \
  --teacher-model deepseek-chat \
  --teacher-double-model <另一家族的强模型> \
  --teacher-double-base-url <第二模型网关地址（可选，密钥用 DOUBLE_LLM_API_KEY）> \
  --teacher-budget 25
# → data/scale/dedup/teacher/scores.jsonl（+ scores_double.jsonl 与 κ 报告）
```

抽样走 `stream_teacher_sample`（两遍流式：先只读 `doc_id/lang/size_bytes`，再回捞选中行）。
不要 `list(iter_shard_rows(l2))`：嵌套布局下它返回 `[]`，而且 224 万条正文≈3.8 GB。

### 步骤 3：3B OOF → 全量打分 → 阈值回写（产出 `scored/`）

```bash
python scripts/run_scale_stage.py --stage 3 --only score
# → quality_scores.json（2.24 M 条分数）+ quality_oof.json（分语言 Spearman/MAE/F1 与 5 折方差）
#   重跑需 --force；否则视为已完成（避免重复 20 分钟打分）

python scripts/run_scale_stage.py --stage 3 --only apply \
  --quality-bottom-quantile 0.25 --quality-floor 2.2
# → scored/<lang>/（quality_score 已填、底部低质已按语言分位淘汰）+ quality_manifest.json
```

三个子步骤（及 3A）也可以一次跑完：`--stage 3 --only embed,teacher,score,apply`（执行顺序
由依赖决定，不按书写顺序；此时按 `--l2-dir/<lang> → --emb-dir/<lang>` 逐语言组织，与
单步 `--only embed --stage1-dir ...` 分开）。`scored/` 同时承担两件事：3C 的输入（保留集
+ 质量分），以及下游 4B 的语料。

### 步骤 4：3C 全量 L3（每语言一次，吃 3B 的质量分）

```bash
python scripts/run_scale_stage.py --stage 2 --only l3   --l3-emb-dir data/scale/dedup/emb/python   --l3-quality-dir data/scale/dedup/scored/python   --l3-kept-out data/scale/dedup/l3/python   --dedup-dir data/scale/dedup --semdedup-clusters 1024 --semdedup-threshold 0.92
```

- `--l3-quality-dir` 是 **3B → 3C 的交接**：只保留 `scored/` 里的 doc_id（3B 已按阈值淘汰），
  并把 `quality_score` 注入 `semdedup`，簇内代表样本按质量分选而不是按原始行序。
  不传它时 L3 仍在未裁剪的 L2 池上跑、质量分全 NaN —— 那是 M3 之前的行为。
- `--l3-kept-out` 给**目录**就写 `kept_ids.jsonl`（`doc_id/lang/cluster_id`）+ summary sidecar；
  给 `.jsonl` 路径按文件写；不给则只出计数。
- 未打分但被 3B 保留（NaN）的文档仍留在 L3 里，只是不参与"择优"；`restrict_to_kept`
  会把 NaN 挡在 quality 之外。

### 步骤 5：报告 03 与终态对齐

```text
reports_scale/03_embedding_and_quality_classifier.md
  1. 3A 吞吐：分语言 docs/s、GPU 利用率、峰值 RSS（Ray stats + 本地对照）
  2. 3B 分语言 OOF：Spearman / MAE / F1 + 5 折方差
  3. 教师信度：100 条双打分 κ（二次加权）/ Spearman / 完全一致率
  4. 清洗前后质量分分布（P10–P90）与分语言留存率
  5. L3 前后：簇数、删除率、代表样本的质量分 vs 原行序（证明"择优"生效）
  6. 限制：模型相关阈值（bge 16.2% vs jina-code 6.5%，Jaccard 0.29，报告 02 §6.2）
```

**L3 终态产物的口径（已定）**：M3 只产出 `kept_ids.jsonl`（含 `cluster_id`）而不重写
一份 L3 语料分片。M4 打包时按 `kept_ids.jsonl` 从 `scored/` 过滤正文并回填 `cluster_id`
（两列都在清单里，join 一次即可）。理由：再写一份 2.24 M 条正文要 ~3.6 GB 磁盘与一次
全量重写，而打包阶段本来就要顺序扫一遍。

## 6. 风险清单

| # | 风险 | 概率 | 应对 |
| :--- | :--- | :---: | :--- |
| 1 | ~~L3 驱动没有保留集出口~~ **已补**：`--l3-kept-out` 写 `kept_ids.jsonl` + summary sidecar，流式 tmp→`os.replace` | 已解决 | 跑全量 L3 时带上该参数 |
| 2 | ~~3B 的质量分/淘汰集传不到 3C~~ **已补**：`--l3-quality-dir` 过滤 + 注入 `quality_score` | 已解决 | 见 §5 步骤 4 |
| 3 | 4090 上 bge 达不到 819 docs/s | 中 | 先 1 万条测 `docs/s` 再报全量；报告只写实测值 |
| 4 | Ray `map_batches` 参数在版本间漂移 | 中 | Ray 只在云端跑；本地 `importorskip`；失败先看 `ds.stats()` |
| 5 | 3B 教师分偏严/偏松，OOF 指标好看但阈值留存不合理 | 中 | 同时报 OOF Spearman 与阈值下留存率，不把 F1 当唯一结论 |
| 6 | 分语言阈值清空某语言 | 中 | `max(floor, quantile)` 里的 `floor` 是**抬高**门槛的，对分数整体偏低的语言（C++ 模板代码）反而更容易清空；现由 `retention_by_lang` + `warnings`（`--quality-min-retention`，默认 50%）显式告警，报告列实际阈值与留存率 |
| 7 | 跨机 manifest 指纹不一致（Linux 写、Windows 读） | 已防 | 分组名统一 `as_posix()` |
| 8 | 3B 若在 3C 之前跑，样本里还没有 `cluster_id` | 已防 | `group_keys` 自动降级到 repo 分组 |
| 9 | ~~3B 没有正式 CLI~~ **已补**：`--stage 3 --only teacher,score,apply`（按依赖顺序执行、教师按 doc_id 续跑、score 有 `--force` 闸门、apply 逐语言回写） | 已解决 | 见 §5 步骤 2/3 |

## 7. 待办与建议（M3 收口前）

1. **3B 教师后端**：主批量用 `deepseek-chat`（OpenAI 兼容批处理已接通）；100 条双打分
   换一个不同家族的强模型做交叉验证（同一家族自评会把 κ 抬高）。
2. **3C 顺序**：坚持 3A → 3B → 3C，OOF 分组用 `repo_name`（此时 `cluster_id` 还不存在；
   3C 跑完后可用 `group_keys` 补一版 `cluster_id` 分组的敏感性对照）。
3. **3E 基座模型**：优先与 Stage 4 同一词表家族的小基座
   （`Qwen/Qwen2.5-Coder-1.5B` 或 `Qwen/Qwen3-1.7B-Base`），单卡即可算完 bits-per-byte，
   也能直接对照代码偏好。
