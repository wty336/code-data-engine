# M4 完成记录：`mmap` 入训分片、V1 种子导出与报告 04/05 骨架（2026-12-04 收口）

> **日期**：2026-12-04
> **所属里程碑**：V2 `src/scale/` 大规模数据引擎 · **M4（2 天）**
> **对应设计规范**：[v2-scale-design](../specs/2026-12-03-code-data-engine-v2-scale-design.md)
> §3.6 Stage 4A/4B、§4 报告 04/05、§5 M4 行
> **前置记录**：[M3 完成记录](2026-12-03-m3-completion-record.md)（§11 留下两个钩子）
> **状态**：✅ **代码 + 离线验收 + 云端 3M 闭环完成**（按 Route A 收口至 M5：报告 01、清洁 Parquet 导出、ModelScope 发布与报告 05 最终刷新）
>
> 本文档由 M4 执行计划**原地改写**而来 —— 与 M2/M3 同一纪律：同一阶段只保留一份文档，
> 收口即改写，不再单独留 plan 副本。

---

## 交付快照

```text
新增实现：
  src/scale/final_corpus.py       420 行   最终清单 + cluster_id 回填（C1–C3）
  src/scale/mmap_packer.py      1,428 行   4A 打包（配比/仓库拼接/FIM/Shuffle/tokenize/mmap）
  src/scale/seed_exporter.py      813 行   4B 种子导出（分位数池 + 多进程 AST + 按簇分层）
  src/scale/report_writer.py      574 行   报告 04/05 渲染（C6）
  scripts/bench_mmap_loader.py    269 行   DataLoader 吞吐/IOPS 压测 + 预热 + .bin 往返校验
  scripts/run_scale_stage.py      +247 行   --stage 4（finalize,pack,bench,seeds,report）

新增测试：
  tests/test_scale_mmap_and_seeds.py  1,504 行 / 59 条

验收：
  本地 pytest        652 passed / 7 skipped（基线 593 / 7，新增 59 条全绿）
  ruff check         M4 新增文件零告警（仓库仍为文档记载的 5 条历史告警，未动 V1）
```


---

## 0. 开工前必须先卡住的六件事（六条约束的落地方式）

M3 收口记录 §11 已经标出前两件；后四件是 M4 开工前追加的硬约束。全部写在这里，
实现与验收一律以此节为准。

| # | 约束 | 来源 | 落地方式 | 验收判据 |
| :--- | :--- | :--- | :--- | :--- |
| **C1** | 落盘最终清单 `kept_ids ∩ ¬removed` | M3 §11-1 | 新增 `final_corpus.py::build_final_manifest`，按语言写 `final/<lang>/doc_ids.jsonl` + `final_manifest.json` | 三语言合计 **1,473,972**；= L3 保留 − 去污命中 |
| **C2** | 打包禁止整目录扫 `scored/` | M3 §11-2 | 一律按 `final/<lang>/doc_ids.jsonl` 白名单过滤读取 | 打包读入行数 == 白名单行数（缺失率守卫，不静默跳过） |
| **C3** | `cluster_id` 回填位置 | 本轮追加 | `scored/` 的 `cluster_id` 是 **null**（3B 在 L3 之前写出），簇号只在 `l3/<lang>/kept_ids.jsonl`。`final_corpus` 在建清单时就把 `cluster_id` 并进去；`mmap_packer` 与 `seed_exporter` 只吃 `final/`，不再自己 join | `seed_exporter` 的 4B 分层采样**必须**能读到非空 `cluster_id`；单测断言 100% 非空 |
| **C4** | 4B 严禁写死 `quality_score >= 4.0` | 本轮追加（报告 03 §7-1：预测均值 2.719、Python P90 = 3.28、F1@4.0 = 0.000） | 一律用**分位数**：默认 Top 20%（`--seed-quantile 0.8`），阈值从**实际落盘分数**现算并写进 manifest | 单测：构造一组集中在 2.7 的分数，断言仍能抽出样本（写死 4.0 会抽 0 条） |
| **C5** | 4A Tokenizer 选型统一 | 本轮追加（spec §3.6 写 `Qwen/Qwen3-4B-Base`，3E bpb 用 `Qwen/Qwen2.5-Coder-1.5B`） | 4A 默认 `Qwen/Qwen3-4B-Base`（**须与被训练的基座一致**，bpb 的选型不参与打包）；`--tokenizer` 可覆盖；`resolve_tokenizer` 先试本地缓存，落盘时记录**实际解析到的路径 + 词表大小 + sha** | `pack_manifest.json` 与报告 04 记录同一个 tokenizer 字符串；bench 脚本只读 manifest 里的值 |
| **C6** | 报告 04 / 05 分工对准 | 本轮追加（报告 03 已囊括 3A–3E） | **不再写去污专报**（3D 已在报告 03 §5）。`04 = Stage 4 打包与吞吐`（mmap/FIM/loader/seeds），`05 = 数据集卡片与发布`（D6 ModelScope + 最终语料统计）。同步修订 spec §4 | 05 不重复 03/04 的表格；04 不重复 03 §5 的去污数字 |

### 0.1 为什么 C3 必须单独成一个模块

`scored/<lang>/` 是 **3B `apply` 的输出**，写出时间早于 L3；`cluster_id` 列在那里恒为
`null`。簇号只在 `semdedup_faiss.write_kept_documents` 落盘的 `l3/<lang>/kept_ids.jsonl`
（`doc_id / lang / cluster_id`）里。如果 4B 直接从 `scored/` 读，`cluster_id` 全是 null，
分层均衡采样就退化成"每个文档一个簇"，`cluster_id` 也永远写不回 `CodeFileRecord`。

因此 `final_corpus.py` 是**唯一**做这次 join 的地方：它一次性把
「L3 保留 ∩ 未被去污移除 ∩ 非空簇号」落成 `final/`，下游两个消费者只读 `final/`。

### 0.2 为什么 C4 要用分位数而不是绝对分

报告 03 §7-1 已实测：教师分 ≥ 4 的样本只占 13.8%，而蒸馏模型预测集中在 **2.719**，
Python P90 只有 **3.28**。`quality_score >= 4.0` 在最终池里几乎必然抽到 0 条 ——
这不是"抽少了"，是**静默失败**：流水线照常跑完，种子包是空的。

分位数阈值则天然自适应：取 `scored` 里 Python 分数的 P80，无论模型怎么漂移，
总能拿到 20%。阈值本身写进 manifest，报告里可复核。

---

## 1. 模块总览

| # | 模块 | 规范章节 | 状态 | 实际行数 |
| :--- | :--- | :--- | :--- | ---: |
| 1 | **`src/scale/final_corpus.py`** | §3.6 前置（C1–C3） | ✅ 新建 | 420 |
| 2 | **`src/scale/mmap_packer.py`** | §3.6 4A | ✅ 新建 | 1,428 |
| 3 | **`src/scale/seed_exporter.py`** | §3.6 4B | ✅ 新建 | 813 |
| 4 | **`scripts/bench_mmap_loader.py`** | §3.6 4A-5 | ✅ 新建 | 269 |
| 5 | **`src/scale/report_writer.py`** | §4 报告 04/05 | ✅ 新建 | 574 |
| 6 | `scripts/run_scale_stage.py`（`--stage 4`） | 驱动 | ✅ 增量 | +247 |
| 7 | **`tests/test_scale_mmap_and_seeds.py`** | §5 M4 验收 | ✅ 59 条 | 1,504 |

---

## 2. `final_corpus.py` — 最终清单与簇号回填（C1–C3）

### 2.1 输入 / 输出契约

```
输入：
  l3/<lang>/kept_ids.jsonl          # {"doc_id","lang","cluster_id"}，L3 幸存者
  decontam/<lang>/removed.jsonl     # {"doc_id","problem_id","source","mode","cosine",...}

输出：
  final/<lang>/doc_ids.jsonl        # {"doc_id","cluster_id"}，按 doc_id 升序
  final_manifest.json               # 三语言计数、留存、输入指纹、阈值
```

### 2.2 三个必须处理的边界

1. **去污文件可能不存在**：3D 未跑或该语言未被去污时，`removed.jsonl` 缺失应视为
   "空移除集"，并在 manifest 里标 `decontam_present=false`，而不是抛错；
2. **`kept_ids` 里可能有 `cluster_id` 为负或 null**：`semdedup` 用 `-1` 表示噪声簇（HDBSCAN 风格）
   或从未分配。这些**不丢弃**（文档仍合格），但种子分层时要单独成组，不能当合法簇参与均衡；
3. **doc_id 排序**：`doc_id` 形如 `{lang}_{shard:05d}_{row:06d}`，定宽零填充，所以
   **字典序 == (shard, row) 序**。清单保持升序，下游可按顺序流式 merge。

### 2.3 缺失率守卫（C2 的另一半）

`iter_final_rows()` 从 `scored/<lang>/*.parquet` 流式读，只保留白名单行并回填
`cluster_id`。读完必须满足：

```
读到的白名单行数 == 清单行数
```

不等就 `raise`，不静默跳过 —— 这与 3D 的 `missing_vectors` 守卫同一口径。

---

## 3. `mmap_packer.py` — 4A 打包（C5）

### 3.1 流水线

```text
final/<lang>/doc_ids.jsonl + scored/<lang>/*.parquet
   │  ① 白名单过滤 + cluster_id 回填（final_corpus.iter_final_rows）
   ▼
② 语言配比（Py 60% / JS 20% / C++ 20%，按字节确定性采样）
   ▼
③ 仓库级拼接（hash(repo_name) → B=64 外存桶；桶内按 repo_path 字典序拼）
   │     <|repo_name|>{repo}\n<|file_sep|>{path}\n{code}
   ▼
④ 50% FIM（按 doc_id 确定性抽签；PSM:SPM = 1:1）
   ▼
⑤ 二级外存 Shuffle（桶内洗牌 → 二次哈希分桶，训练时随机顺序消费）
   ▼
⑥ 多进程 Tokenizer（Qwen3-4B-Base）→ 定长 seq_len=4096 拼接
   ▼
train_XXXXX.bin（uint32）+ train_XXXXX.idx（JSON）
```

### 3.2 关键决策

* **配比按字节确定，不用随机数**：`w_lang` 通过把 `doc_id` 哈希到 `[0,1)` 后与目标比例
  比较来实现，同一份输入重跑得到同一份输出（可复现是验收项）；
* **仓库级拼接在桶内完成**：整语料按 repo 分组需要把 1.47M 篇的 `repo_name` 全放内存
  （约 100 MB，可接受），但**正文**不行。所以先按 `hash(repo_name)` 落桶，桶内再分组；
* **FIM 只动行边界**：按行切 `(prefix, middle, suffix)`，不切断 token，保证 FIM 后的文本
  仍是合法代码；`middle` 为空时跳过该文档的 FIM（记为 `fim_skipped`）；
* **uint32 而非 uint16**：Qwen 词表 151,936 > 65,535，uint16 装不下。顺序写 `.bin`，
  `.idx` 记录每个分片的 `num_samples / seq_len / dtype / byte_offset`；
* **Tokenizer 记录**：`resolve_tokenizer()` 先 `local_files_only=True`，失败再联网；
  最终把 `name / resolved_path / vocab_size / revision` 写进 manifest（C5）。

### 3.3 内存与磁盘预算

**进 4A 的不是 Stage 0 的 23 GB**，而是「最终白名单（1,473,972 条）∩ 60/20/20 配比」之后
的子集。按实测口径估：

| 量 | 估算 | 依据 |
| :--- | ---: | :--- |
| 选中语料正文 | 实测 **6.72 GB**（3M 演练） | 1,129,296 篇选中字节：py 4.03 GB + js 1.34 GB + cpp 1.34 GB |
| 一级桶（文档行） | 约 3~4 GB | `zstd` 压缩后略小于选中原始正文 |
| 二级桶（仓库文档） | 约 3~4 GB | 只改组织方式，不复制正文 |
| 单桶峰值内存 | 几十 ~ 一两百 MB | 全量 / 64 桶 |

因此 `_work/` 峰值占用约 **6~8 GB**（两级桶各一份，都会落盘），跑完默认删除；
若加 `--keep-work` 保留，需额外预留同等空间。单桶内存远低于 32 GB 基线（D1）。

**计数恒等式**（报告 04 与任何人复核时都该用这一条）：

```
入盘 tokens（= seqs × seq_len） + dropped_tail_tokens == tokens_by_lang 之和
```

末尾不足一条 `seq_len` 的 token 不补 pad、直接丢弃，**可能包含最后一个仓库的 EOS**；
`pack_manifest.json` 的 `stats.dropped_tail_tokens` 就是它的数量。

> 早期版本这里按「23 GB / 64 ≈ 360 MB」估算，口径错了：23 GB 是 Stage 0 的原始摄入量，
> 与 4A 实际读入量差一个数量级。上面的数字以最终子集为准。

---

## 4. `seed_exporter.py` — 4B 种子导出（C3 + C4）

### 4.1 四步

1. **高分池**：从 `final/` 的 python 文档里按 `quality_score` 取 **P80 以上**（`--seed-quantile`，
   默认 `0.8`），阈值现算并写进 manifest；
2. **AST 抽取**：`ast.parse` 后抽顶层函数/类，要求带 docstring 或类型注解、行数在
   `[6, 80]`、嵌套深度 ≤ 3、不 import 私有模块（`_xxx` / `tests.`）；
3. **分层均衡**：按 `cluster_id` 分层，每簇配额 = `总配额 × 该簇文档数 / 总文档数`，
   至少 1 条；`cluster_id < 0` 单独归一簇；
4. **契约对齐**：输出 `python_oss_seeds.parquet`，字段严格按 `src/common/schemas.py::CodeSample`
   （`id / source="starcoderdata_scale_v2" / instruction / response / extracted_code /
   quality_score / meta{repo_name, repo_path, ast_complexity, cluster_id, decontam_max_sim}`）。

### 4.2 `decontam_max_sim` 从哪来

`decontam/<lang>/removed.jsonl` 只记**被移除**的文档，幸存者没有精确的最大余弦值（可能处于
0.84 这种"低于 0.85 但非零"的区间）。因此 `meta` 记为 `decontam_max_sim = null`、
`decontam_flagged = false`、`decontam_threshold = 0.85`（直接引用 3D 的阈值常量）——
语义是"已过 3D 筛查且未越过阈值"，避免把"未记录最大分"误写成 `0.0`（见陷阱 #13）。

---

## 5. 报告分工（C6）

| 报告 | 内容 | 与已有报告的关系 |
| :--- | :--- | :--- |
| `01` ✅ | Stage 0/1 漏斗、清洗、续跑 | 不动 |
| `02` ✅ | L1/L2/L3 去重与 V1 回归 | 不动 |
| `03` ✅ | 3A/3B/3C/3D/3E + Ray 对照 | 不动（3D 去污专报**并入此处**） |
| `04` 🆕 | Stage 4：配比、仓库拼接、FIM、Token 总量、mmap 吞吐、种子质量 | 只引用 03 的数字，不重述 |
| `05` 🆕 | 数据集卡片与发布（D6）：ModelScope 元数据、schema、许可、provenance | 面向外部读者 |

**spec §4 的编号修订**：原「04 = 去污专报、05 = mmap/种子/bpb/ModelScope」作废，
改为上表。理由：3D 的全部结论已在 03 §5 落地（含阈值敏感性与交集），单独成篇只会
复制表格；而 D6 的数据卡片面向外部使用者，与 04 的工程指标是两类读者。

---

## 6. 测试计划（离线可跑，不依赖 scale 重型依赖）

| 测试 | 覆盖 |
| :--- | :--- |
| `test_final_manifest_*` | C1/C3：交集计数、簇号非空、缺失 removed 文件的降级 |
| `test_iter_final_rows_guard` | C2：白名单缺失 → 抛错 |
| `test_fim_transform` | PSM/SPM 格式、行边界不破坏代码 |
| `test_repo_packing` | 同仓库按路径序拼接、跨仓库不串味 |
| `test_token_shard_writer_roundtrip` | uint32 写读一致、idx 偏移正确、负索引 |
| `test_bench_collate_is_picklable` | collate_fn 必须可 pickle（多 worker 崩溃回归） |
| `test_bench_sequential_and_roundtrip` | 无 torch 回退路径 + `.bin` 原文比对 |
| `test_repo_pieces_concat_equals_repo_document` | 切分与拼接同源（漏 `<|repo_name|>` 的回归） |
| `test_tokenize_repo_one_eos_per_repo_and_header_present` | 每仓库仅 1 个 EOS + `encode(片)==encode(全文)` |
| `test_iter_repo_records_shuffles_within_bucket` | 桶内洗牌生效、同 seed 可复现、不丢不重 |
| `test_pack_resume_verifies_config_and_cleans_work` | 续跑指纹校验 + `_work/` 默认清理 |
| `test_pack_keep_work_preserves_buckets` | `--keep-work` 保留两级桶 |
| `test_pack_rejects_injected_encoder_with_multiprocessing` | 注入 encoder 时禁止 `workers>1` |
| `test_extract_units_rejects_private_module_import` | 私有/`tests.*` import 过滤（含 `__future__` 放行） |
| `test_extract_units_rejects_unit_with_inner_private_import` | 单元内部私有 import 只废该单元 |
| `test_stratified_sample_never_exceeds_target` | 500 簇 / target 200 不再超额 |
| `test_stratified_sample_exact_total_with_skewed_clusters` | 多小簇+大簇时总数精确 |
| `test_report_04_handles_empty_runs` | bench `runs=[]` 时报告不崩 |
| `test_pack_token_accounting_conserves` | 入盘 tokens + 丢弃尾 == 分语言计数之和；EOS 数 == 仓库数（或 −1） |
| `test_pack_end_to_end` | 微型 fixture 全链路 + manifest 计数守恒 |
| `test_seed_quantile_not_absolute` | **C4 回归**：分数集中在 2.7 时仍能抽出 Top 20% |
| `test_seed_cluster_stratified` | C3：各簇都有样本、`cluster_id` 非空 |
| `test_codesample_contract` | 输出可被 `CodeSample` 直接校验 |
| `test_fim_rate_independent_of_mix_fraction` | 46% 配比裁切下 FIM 率仍保持 ~0.50（无条件偏置） |
| `test_report_05_uses_real_ingest_size` | 报告 05 取真实 Stage 0 规模，不硬编码 23 GB |
| `test_seed_collect_candidates_multiprocessing_matches_single_process` | 多进程 AST 与单进程候选/去重计数逐条一致 |

---

## 7. 实现中发现的陷阱（三轮，均已修）

| # | 陷阱 | 症状 | 处置 |
| :--- | :--- | :--- | :--- |
| 1 | **二级 Shuffle 名不副实** | 第一版让 tokenize 直接回读一级桶（按仓库分组那个），"随机顺序消费"实际没生效 —— 训练看到的仍是仓库哈希序，长仓库之间会连续出现 | 二级桶改成存**仓库文档**（嵌套 `files` 列表，`REPO_BUCKET_SCHEMA`），消费时按 `seed` 打乱桶序；一级桶只负责分组 |
| 2 | **JSONL 存正文又慢又涨** | 23 GB 正文经 `json.dumps` 转义后体积膨胀约 15%，且逐行序列化在 1.47M 文档上是分钟级开销 | 一级/二级桶都改 Parquet（`zstd`，512 行一批 flush） |
| 3 | **`list[int]` 缓冲区吃内存** | 20M token 的 Python int 列表约 560 MB，与"32 GB 内零 OOM"的叙事不符 | 换 `array("I")`（80 MB），`np.frombuffer(...).tofile()` 直落盘，不必二次转换 |
| 4 | **`ruff --fix` 会动 V1** | 全目录 `--fix` 顺手重排了 `scripts/export_base_nothink.py` 的 import —— V1 是冻结的 | 已 `git checkout` 回滚；ruff 现状回到文档记载的**恰好 5 条历史告警**，M4 新文件零告警 |
| 5 | **`collate_fn` 用了局部 lambda** | `num_workers>0` 时 DataLoader 要 pickle 它，spawn 下直接 `AttributeError: Can't pickle local object`；冒烟里真实复现 | 改成模块级 `_collate`；并加预热批次（worker 启动 1~2 s，不预热会被进程启动完全主导，实测 2 workers 只有 43 tokens/s 的假象） |
| 6 | **tokenize 与 `repo_document` 各写一遍** | `tokenize_repo` 只拼了 `<|file_sep|>{path}`，**漏了 `<|repo_name|>{repo}`**；且 `ids.append(eos)` 在文件循环内 —— 每个文件后都插 EOS，仓库级跨文件上下文等于没生效。单测只比对 `repo_document`，所以完全没暴露 | 抽出 `repo_pieces()` 作为**唯一切分来源**，`repo_document` 与 `tokenize_repo` 都从它派生；EOS 只在仓库末尾补一个；新增 `encode(切片) == encode(repo_document)` 的等价性断言 |
| 7 | **二级 Shuffle 只打乱了桶文件** | 桶内仍按一级桶的分组序 + repo 名字典序读出，训练会连续看到相邻仓库 | `_iter_repo_records` 改为**整桶读入按 `seed:桶名` 洗牌**（单桶几十~一两百 MB），同 seed 可复现 |
| 8 | **多进程 tokenize 的 fork 死锁风险** | 父进程先建 HuggingFace Rust FastTokenizer 再 `mp.Pool`（Linux 默认 fork），子进程继承已启动线程池的运行时 → `TOKENIZERS_PARALLELISM` 死锁/噪声；且 tokenizer 对象跨进程 pickle 属多余 | 父进程只传 `(tokenizer_name, prefer_local)`，子进程 `initializer` 内懒构建；显式 `mp.get_context("spawn")`；加载前 `TOKENIZERS_PARALLELISM=false`。注入 encoder 的测试路径禁止 `workers>1`（显式报错） |
| 9 | **分层采样超额 + 死代码** | `max(min_quota, floor(exact))` 在「簇数 × 1 > target」或「多小簇 + 一个大簇」时返回条数 > target；`rng.shuffle` 紧跟按质量排序，被完全覆盖 | 配额重写：簇数 > target 时按 seed 挑簇每簇 1 条；否则先每簇 1、余量按最大余数法并受簇容量约束；簇内改为「质量降序 + seed_id tiebreak」并如实写进 docstring |
| 10 | **续跑不校验、临时桶不清理** | `resume=True` 直接读旧 manifest 返回（配置/输入变了也复用）；`_work/` 两级桶跑完仍占 6~8 GB | manifest 落 `config` 与 `input_fingerprint`（取 `final_manifest.json` 的 `kept_digest/removed_digest`），不匹配**报错**而不是静默复用；成功后 `shutil.rmtree(work_dir)`，`--keep-work` 可保留 |
| 11 | **上一轮分片残留会静默混进新包**（收口后评审发现） | `TokenShardWriter` 永远从 `train_00000` 覆写，`run_pack` 不清理非空输出目录，而读取端是**扫描目录**拿分片 → 语料变少时残留的高序号分片被一并读入：实测第二轮只写 1 片，reader 仍读到 3 片（6 样本），而 manifest 只声明 2 条；报告用 manifest、训练用磁盘，两边从此对不上 | 新增 `_clear_previous_outputs()`（连 manifest 一起删，避免"清分片崩在写新 manifest 之前"留下指向已删分片的旧 manifest）；`MmapTokenDataset` 若有 manifest 就与磁盘分片列表**交叉校验**；`bench_mmap_loader` 断言 `samples == manifest.stats.seqs` |
| 12 | **token 恒等式只在单测里验，运行时不验** | `close()` 的 docstring 与报告 04 都把「入盘 + 丢弃尾 = 分语言计数之和」当结论打印，但 `run_pack` 只赋值求和、从不校验 → 未来改 `close()` 忘了同步，报告会自动印出一个错误等式 | 新增 `_assert_token_identity()` 在 `close()` 后硬校验（与 M1 的 `output_rows == rows_kept` 同一纪律）；manifest/`.idx`/`.bin` 一并改原子落盘（`.bin` 先写 `.tmp` + fsync 再 `os.replace`） |
| 13 | **种子无函数级去重 / `decontam_max_sim` 语义不准** | 同一段 helper 被 vendored 到多个仓库时重复入选（L3 只做文件级去重）；`decontam_max_sim` 恒写 `0.0`，但幸存者可能 cos=0.84（未越阈），`0.0` 会被读成"与题库完全不像" | `collect_candidates` 按 `sha256(code)` 去重并把 `duplicate_units` 写进 manifest；`meta` 改为 `max_sim=null` + `decontam_flagged=false` + `decontam_threshold`（直接引用 3D 的常量，避免两处漂移） |
| 14 | **FIM 抽签与配比抽样共用同一个哈希**（云端演练暴露） | 两个决定都按 `stable_unit(doc_id, seed)` 判，被 mix 裁过的语言发生条件偏置：cpp 的 keep 比例 0.462 < `fim_rate` 0.5 ⇒ 幸存 cpp **全部**被 FIM。实测 cpp 100%、js 74.3%、py 49.9%，整体 **64.1%** 而不是 50%，且打出来的包已经带着这个偏置 | FIM 判定改 `stable_unit(doc_id + ":fim", seed)`，两个抽样相互独立；重打后 none/psm/spm = **50.0% / 25.0% / 25.1%**；新增 `test_fim_rate_independent_of_mix_fraction`（4000 id 模拟 46% 配比后断言 FIM≈0.5，旧实现得 1.0） |
| 15 | **数据集卡片写死全量规模**（云端演练暴露） | 报告 05 §1 硬编码"Python 24 片 / JS 20 片 / C++ 16 片，≈23 GB"——那是 60 片全量的规模。300 万条子集跑出来的**对外数据集卡片**上写着 23 GB，与实际语料不符 | 新增 `--ingest-manifest`：从 Stage 0 `stage_manifest.json` 读真实 `rows_written` / `shards_committed` / `per_lang` 渲染；未提供时明确写"输入规模未提供"而不是编数字；报告改原子写；新增测试断言子集卡片不得出现 23 GB |

**职责边界**：`repo_document()` 只负责"按给定顺序拼接"，排序由 `group_repo_rows()` 承担。
两者在生产路径里成对使用，这样拼接保持纯函数、可单测，排序策略也能单独改。

---

## 8. 验收口径（对应 spec §5 M4 行）

| 要求 | 验收方式 |
| :--- | :--- |
| 离线 `mmap` 往返校验 | `test_mmap_roundtrip` + 端到端 fixture |
| `CodeSample` 跨阶段集成测试 | `test_codesample_contract`（用 V1 `CodeSample` 直接校验） |
| C1 最终清单 | 云端跑出三语言合计 1,473,972（M5 复核） |
| C4 不写死 4.0 | 单测 + 云端种子包非空 |

---

## 8.5 云端 3M 演练实测（2026-12-04，服务器）

在 300 万条子集的完整产物上跑通 finalize → pack → bench → seeds → report，作为 M5 全量前的规模验证。

| 步骤 | 结果 | 耗时 |
| :--- | :--- | ---: |
| **finalize** | ✅ **1,473,972 条**（py 643,921 / js 482,934 / cpp 347,117），与 M3 记账一致，簇号无缺失 | 10 s |
| **pack** | 85 片 / 411,482 序列 / **16.85 亿 tokens** / 6.3 GB；FIM none/psm/spm = 50.0/25.0/25.1%；恒等式 True（入盘 1,685,430,272 + 丢弃 1,695） | ~14 min（12 worker） |
| **bench** | workers=0：98.5M tokens/s、24,052 IOPS；4/8/16 workers 反而降到 31–38M（mmap + 页缓存下 IPC 是净开销） | 秒级 |
| **seeds** | **20,000 条**，阈值 P80 = 3.1997，AST 候选 145,888，簇覆盖 1,020/1,020，代码级去重跳过 392 | **35 min** |
| **report** | 报告 04/05 生成（04：配比/FIM/吞吐/种子；05：数据集卡片） | 秒级 |

**三处口径偏差（已在报告 04 §6 登记）**

1. **配比按字节、不是按 token**：目标 60/20/20，实际 token 占比 **58.51 / 19.53 / 21.95**（cpp +1.95pp）。原因是三语言 token/字节比不同；要严格按 token 配平需要迭代重打。
2. **配比裁掉 23.4% 的文档**（344,676 / 1,473,972）：python 只有 4.03 GB 而目标占 60%，导致 js 裁 32.7%、cpp 裁 53.8%。这是"最吃紧语言全留、其余按比例裁"的必然结果，不是 bug，但**值得在 M5 前确认 0.6/0.2/0.2 是不是想要的配比**（若要保留全部数据，可改成按实际可用比例的 45/22/33）。
3. **seeds 比预估慢 3 倍**：实测单进程 AST **18.9 ms/篇**（不是 2–5 ms），12.9 万篇 ⇒ 35 min；全量 13.36M 时单进程会到 ~2.5 小时。现已支持 `--workers` / `--seed-workers`（spawn 多进程保序抽取，后续如扩展全量可开 `--seed-workers 16`）。

## 9. 云端收口命令（Route A · M5 执行）

> 本项目已按 **Route A** 以实测 3M 全链路闭环作为主交付结果（见 [设计规范 §5](../specs/2026-12-03-code-data-engine-v2-scale-design.md)）：Stage 4 打包与压测已在云端 3M 语料上完成并写入报告 04/05，M5 仅需导出经 L3+3D 过滤后的纯净 Parquet 分片并发布至 ModelScope，再用 `--release-json` 刷新报告 05。下方同时保留 Stage 4 全流程与 M5 导出/发布命令。

```bash
# Route A · M5 第 1 步：导出经过 L3+3D 闭环筛选后的纯净 Parquet（1,473,972 条）+ 数据卡片
python -m src.scale.modelscope_release export \
  --final-root data/scale/dedup/final \
  --scored-root data/scale/dedup/scored \
  --out-dir data/scale/release_pkg \
  --card-path reports_scale/05_dataset_card_and_release.md

# Route A · M5 第 2 步：推送至 ModelScope 并抽样回读校验，产出 release.json
python -m src.scale.modelscope_release publish \
  --export-dir data/scale/release_pkg \
  --dataset-id <your_namespace>/code-data-engine-v2-3m \
  --out-release-json data/scale/release.json \
  --version v1.0.0 --license MIT --visibility public

# Route A · M5 第 3 步：回写报告 05 §5 ModelScope 发布表（如保留 Stage 0 manifest 可加上 --ingest-manifest）
python scripts/run_scale_stage.py --stage 4 --only report \
  --final-root data/scale/dedup/final \
  --packed-dir data/scale/packed \
  --seed-out data/scale/exports/python_oss_seeds.parquet \
  --release-json data/scale/release.json

# --- 完整 Stage 4 从头复现参考（finalize → pack → bench → seeds → report）---
python scripts/run_scale_stage.py --stage 4 --only finalize,pack,bench,seeds,report \
  --pack-tokenizer Qwen/Qwen3-4B-Base --pack-workers 12 \
  --seed-quantile 0.8 --seed-target 20000 --seed-workers 16 \
  --ingest-manifest data/scale/stage0_3m_clean/stage_manifest.json

# 或直接用 standalone report_writer（同样支持 --ingest-manifest 与 --release-json）：
python -m src.scale.report_writer \
  --out-dir reports_scale \
  --pack-manifest data/scale/packed/pack_manifest.json \
  --bench-json reports_scale/04_mmap_loader.json \
  --seed-manifest data/scale/exports/seed_manifest.json \
  --final-manifest data/scale/dedup/final/final_manifest.json \
  --ingest-manifest data/scale/stage0_3m_clean/stage_manifest.json \
  --release-json data/scale/release.json
```
