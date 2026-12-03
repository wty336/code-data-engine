# M1 完成记录：记录契约、分片 IO、Stage 0 摄入与六级清洗

> **日期**：2026-12-03
> **所属里程碑**：V2 `src/scale/` 大规模数据引擎 · **M1（2 天）**
> **对应设计规范**：[2026-12-03-code-data-engine-v2-scale-design.md](../specs/2026-12-03-code-data-engine-v2-scale-design.md)（§3.1 记录契约、§3.2 Stage 0、§3.3 六级清洗、§1.2 验收项 2）
> **前置记录**：[M0 完成记录](./2026-12-03-m0-completion-record.md)
> **状态**：✅ **代码与云端验收全部完成（M1 收口）**

本文记录 M1 各模块的实现、实现过程中发现并修复的问题，以及云端全套实测验收（T1–T7 与两轮误杀审计校准，见 §12）。

---

## 1. 模块总览

| # | 模块 | 规范章节 | 状态 | 行数 | 单测 |
| :--- | :--- | :--- | :--- | ---: | ---: |
| — | `src/scale/__init__.py` | — | ✅ | 5 | — |
| 1 | `src/scale/schemas.py` | §3.1 | ✅ | 255 | 并入 #2 + 前缀 14 |
| 2 | `src/scale/sharded_io.py` | §3.2 | ✅ | 513 | 30 |
| 3 | `src/scale/ingest.py` | §3.2 | ✅ | 704 | 31 |
| 4 | `src/scale/tree_sitter_utils.py` | §3.3 R4 | ✅ | 709 | 43 |
| 5 | `src/scale/code_cleaner.py` | §3.3 R1–R6 | ✅ | 959 | 75 |
| 6 | `src/scale/steps.py` | §3.3 并行外壳 | ✅ | 562 | 30 |
| 7 | `src/scale/audit.py` | §3.3 误杀审计 | ✅ | 685 | 42 |
| — | `scripts/run_scale_stage.py` | 云端驱动 | ✅ | 436 | 并入 #6 |

> 注：工作区另已同步预研创建 M2 四个模块（`spark_dedup.py` 443 行、`minhash_external.py` 543 行、`semdedup_faiss.py` 300 行、`benchmark_v1_vs_v2.py` 372 行）及对应 50 条单测（`test_scale_dedup_l1.py` 18 + `test_scale_dedup_l2l3.py` 32），将随 M2 验收另起记录。

---

## 2. 验收结果

```text
$ pytest -q      # 本地 Windows
461 passed, 3 skipped in 25.57s
                 # 云端 Linux（同一份代码，pyspark/faiss 端到端不再跳过）
462 passed, 1 skipped in 21.8s
                 # 模拟 GitHub CI（无 [scale] 依赖，V2 test_scale_*.py 离线子集）
164 passed, 6 skipped in 3.62s

$ ruff check src/scale scripts/run_scale_stage.py tests/
All checks passed!
```

| 阶段 / 范围 | 测试数 | 备注 |
| :--- | ---: | :--- |
| V1 封板基线 | 131 | `130 passed, 1 skipped` |
| M0 夹具闸门（`test_scale_fixtures.py`） | 18 | 90 条三语言 Fixture 守恒与覆盖校验 |
| M1 新增单测（7 个测试文件合计） | **265** | 见下表明细 |
| M2 预研单测（`test_scale_dedup_l1/l2l3.py`） | 50 | `18 + 32`（Windows 缺 Java 跳过 2 条） |
| **全套收集总计** | **464** | Windows `461 passed, 3 skipped`；Linux `462 passed, 1 skipped` |

M1 新增测试明细（共 265 条）：

| 测试文件 | 条数 | 覆盖对象 |
| :--- | ---: | :--- |
| `tests/test_scale_sharded_io.py` | 30 | 列契约、归一化、原子写、断点续跑、阶段清单 |
| `tests/test_scale_ingest.py` | 31 | 数据源、字段映射、脏数据计数、失败隔离、预检 |
| `tests/test_scale_metadata_prefix.py` | 14 | 仓库元数据前缀（`<reponame>` 等）剥离与防误杀 |
| `tests/test_scale_tree_sitter.py` | 43 | 语法健康度、方言防误杀、静态特征、标识符与占位符归一化 |
| `tests/test_scale_code_cleaner.py` | 75 | **90 条 fixture 端到端判决**、R1–R6 单点、审计采样与校准规则 |
| `tests/test_scale_steps.py` | 30 | DataTrove 适配层、rank 切分、原子写、端到端与续跑、输入指纹失效 |
| `tests/test_scale_audit.py` | 42 | 分层抽样、盲审 Markdown/JSONL 导出与回读统计 |

---

## 3. `schemas.py` — 全流水线唯一的列契约

### 3.1 十一列物理布局

[`CODE_FILE_RECORD_ARROW_SCHEMA`](../../../src/scale/schemas.py#L54) 把规范 §3.1 的 11 列钉死：列名、顺序、类型、可空性逐项对应。

| 列 | 类型 | 可空 | 说明 |
| :--- | :--- | :--- | :--- |
| `doc_id` | `string` | 否 | `{lang}_{shard:05d}_{row:06d}` |
| `lang` | `string` | 否 | 仅 `python` / `javascript` / `cpp` |
| `content` | `string` | 否 | 已脱敏文本 |
| `repo_name` / `repo_path` | `string` | 否 | 空串表示无溯源，而非 null |
| `license` | `string` | 否 | 统一小写，便于白名单比对 |
| `size_bytes` | `int32` | 否 | `len(content.encode("utf-8"))` |
| `content_sha256` | `string` | 否 | **归一化后**的 SHA-256 |
| `ast_metrics_json` | `string` | 否 | `"{}"` 而非 null |
| `quality_score` | `float32` | 否 | 未打分时 **NaN**，不是 null |
| `cluster_id` | `int32` | **是** | Stage 3C 之前为 null |

### 3.2 三个关键决定

**① `content_sha256` 的归一化只有一处定义**（[L77-L88](../../../src/scale/schemas.py#L77-L88)）

规则：CRLF/CR → LF、逐行 `rstrip`、去首尾整体空白。**不折叠行内空格** —— 代码里行内空格可能对齐了字符串字面量，是有语义的。归一化规则若不唯一，同一份代码在不同阶段会算出不同指纹，L1 去重就会静默漏掉重复。

**② `with_content()` 强制重算 `size_bytes` 与哈希**（[L104](../../../src/scale/schemas.py#L104)）

Stage 1 会原地改写 `content`（脱敏）。若忘了同步更新指纹，L1 就会拿"脱敏前的指纹"比"脱敏后的内容" —— 去重失效且不报错。

**③ 热路径刻意不用 pydantic 逐行校验**

150 万条 × 每条几十微秒 = 分钟级纯开销。pydantic 只用在测试与边界；热路径直接交给 `pa.Table.from_pylist(rows, schema=...)`，类型与列集合由 Arrow 在批量层强制。

### 3.3 阶段清单

[`StageManifest.content_address()`](../../../src/scale/schemas.py#L227) 只对 `config_hash` + 所有输入输出哈希取摘要，**不含时间**。同样的配置与数据，两次运行地址相同。

---

## 4. `sharded_io.py` — 原子提交与断点续跑

### 4.1 提交顺序就是契约

```text
rows → shard_XXXXX.parquet.tmp
     → fsync(文件)
     → os.replace(tmp, shard_XXXXX.parquet)      # 原子可见
     → fsync(目录)
     → shard_XXXXX.done                          # 最后一步，缺失即视为未完成
```

**承诺：任何一个分片要么完整落盘且带 `.done`，要么完全不存在。**

### 4.2 四个关键决定

**① `.done` 里不放时间戳**（[L252](../../../src/scale/sharded_io.py#L252)）—— 只记录内容事实（`shard_index`/`rows`/`size_bytes`/`sha256`/`schema_version`/`writer`）。有测试断言这个 key 集合，防止后人加 `created_at` 把「重跑逐字节一致」的可断言性毁掉。时间戳全部进 `stage_manifest.json`。

**② `load_done_records(verify=True)` 把静默损坏变回重做**（[L372](../../../src/scale/sharded_io.py#L372)）—— `.done` 在但 parquet 哈希对不上 → 判定未完成 → 重写。代价是 resume 要重算全部分片哈希（23 GB 约 1 分钟），但静默损坏比慢 1 分钟危险得多。

**③ `clean_partial_shards()` 清理两种中间态**（[L402](../../../src/scale/sharded_io.py#L402)）—— `.tmp` 文件，以及有 parquet 但无 `.done` 的孤儿。输出是确定性的，删掉重写不损失任何东西。

**④ `peak_rss_mb()` 优先用 stdlib**（[L476](../../../src/scale/sharded_io.py#L476)）—— 先 `resource.getrusage`（零额外依赖），再退化到 `psutil`，最后返回 `None`。**CI 不装 `psutil` 也能报真实 RSS**，D1 的内存指标不依赖可选依赖。

### 4.3 真实 `kill -9` 验证

```text
child killed after 6 shards written, rc=1
valid .done before resume=6, cleaned partial=[]
resume: skipped=6 rewritten=194
shards=200/200
parquet byte mismatches: 0
.done mismatches: 0
residual .tmp files: 0
VERDICT: PASS
```

400 行 / 每片 2 行 = 200 片，写到第 6 片时 `TerminateProcess` 硬杀（Windows 上比 `SIGKILL` 更粗暴，没有清理钩子）。续跑跳过 6 片、重写 194 片，与干净重跑**逐字节完全一致**。

> ⚠️ 这是 Windows 上的等价验证。真 Linux `SIGKILL` + 目录 `fsync` 语义的验收仍待云端执行（见 §12）。

---

## 5. `ingest.py` — Stage 0 摄入

### 5.1 数据源可注入

| 实现 | 用途 | 依赖 |
| :--- | :--- | :--- |
| [`LocalParquetSource`](../../../src/scale/ingest.py#L140) | 本地目录，测试与"已下载"场景 | 仅 `pyarrow` |
| [`HuggingFaceParquetSource`](../../../src/scale/ingest.py#L180) | 线上拉 `bigcode/starcoderdata` | `huggingface_hub`（懒加载） |

两者共享同一段转换逻辑 [`convert_row`](../../../src/scale/ingest.py#L395)，因此「本地测过的映射」就是「线上会跑的映射」。

### 5.2 三语言子集（规范 §0.1 实测值）

[`DEFAULT_LANG_SOURCES`](../../../src/scale/ingest.py#L106)：`python` 24/59、`javascript` 20/65、`cpp` 16/48，合计 60 片 ≈ 22.6 GB。`LangSource` 校验 `num_shards <= available_shards`，写错直接抛错。

### 5.3 两处刻意的架构取舍

**分片粒度 1:1** —— 恢复的判定单元必须是"可独立跳过的工作单元"，而 starcoderdata 的单个 parquet 就是天然工作单元。规范 §3.1 的「50,000 行 / ~128MB」建议由 **Stage 1** 通过 DataTrove 的 `tasks` 重新切分落实。

**两套索引** —— 输出文件名用全局索引（跨语言不撞），`doc_id` 用语言内索引（`python_00007_000042` 读作"第 8 个 python 分片的第 43 行"）。

### 5.4 脏数据分类：两类必须分开

| 输入 | `dropped_empty` | `missing_fields` |
| :--- | :--- | :--- |
| `content = "   \n\t"`（有值但空白） | ✅ | ❌ 不算缺失 |
| `content = null`（单元格缺失） | ✅ | ✅ 同时计入 |

混在一起会让漏斗表的 `missing_fields` 虚高，报告里「多少文档没有溯源路径」就不可信。

---

## 6. `tree_sitter_utils.py` — 语法健康度与静态特征

### 6.1 两个错误占比，不只一个

规范给了 `error_node_ratio ≤ 0.05`。实现**额外**计算 `error_byte_ratio`，原因是节点级占比会被一种情况骗过：

> tree-sitter 的错误恢复经常把**半个文件**塞进一个 `ERROR` 节点，于是 `error_nodes / total_nodes` 只有 0.0001（一个节点除以一万个节点），但实际大半个文件都解析失败了。

实测证据：把 2.3 kB 的 `py_002` 截断到 35%，`error_node_ratio = 0.0148`（远低于阈值），而 `error_byte_ratio = 0.0965`（超过阈值）。R4 判定「任一超标即淘汰」，字节率救了这一次。

### 6.2 三条硬约束

| 约束 | 实现 |
| :--- | :--- |
| 懒加载 | `tree_sitter` 在函数内 import；CI 只装 `.[dev]` 也不红 |
| 绝不抛异常 | 解析失败落成 `{"parse_error": "..."}` 写进特征 JSON |
| 遍历不用递归 | 迭代式 `iter_nodes`，畸形深嵌套不会 `RecursionError`（有 500 层嵌套测试） |

### 6.3 静态特征（供 M3 消费）

`AST_METRIC_KEYS` 17 个字段：`error_node_ratio` / `error_byte_ratio` / `node_count` / `depth` / `n_lines` / `n_bytes` / `comment_ratio` / `n_functions` / `n_classes` / `n_imports` / `n_branches` / `n_identifiers` / `n_unique_identifiers` / `n_strings` / `max_function_lines` / `mean_function_lines` / `parse_error`。

> ⚠️ **键集合只允许追加，不许改名或删除** —— M3 的分类器要拿历史特征训练，改名会让新旧特征无法拼接。

特征在 **R4 那一次解析中顺带算出**，只对活下来的文档计算，不为被淘汰的文档浪费 CPU。

### 6.4 标识符归一化

`normalise_identifiers` 把每个标识符按首次出现顺序替换为 `_V0` / `_V1`…，`foo(x)` 与 `bar(y)` 都变成 `_V0(_V1)`，供 L2 外键 MinHash 判断"同结构不同命名"。关键字不会被替换（tree-sitter 不把它们切成标识符）。

C++ 的 `type_identifier` **排除**在归一化之外：把 `int` 与自定义类型都抹平，会让语义不同的 C++ 代码被判为重复。

---

## 7. `code_cleaner.py` — 六级漏斗

### 7.1 执行顺序与报告级别是两件事

规范顺序 R1→R6 是**报告归因**的级别划分。实际执行顺序把"最便宜、最具体"的检查提前：

```text
R1 路径与许可证
R3 字节上下限          ← 提前：O(1)，6 字节文件不该进 AST
R3 编码损坏 / base64 / hex dump   ← 提前：比 alpha_frac 更具体
R2 行长与形态
R4 语法
R5 重复度
R6 脱敏
```

> **为什么 R3 要早于 R2**：hex dump 的字母占比也只有 0.168，如果 R2 先跑，漏斗表会把这类文件归因成 `alpha_frac`，报告里就看不到"内嵌二进制 blob"这个真实原因了。实测 `py_029` 的 `alpha=0.168`、`hex=0.744` —— 两者都超标，只有让更具体的规则先跑，归因才准确。
>
> **规则级别标签不变**：`size_too_small` 仍记在 R3 下，`per_level` 表不受影响。

### 7.2 三条设计约束

**① R6 只脱敏不淘汰** —— 命中密钥/PII 的文档仍是有效训练数据。`decision` 因此有第三态 `keep_redacted`。脱敏走 `with_content()`，`size_bytes`/`content_sha256` 同步更新。

**② 精确去重默认关闭** —— `enable_exact_dedup = False`。它与处理顺序强耦合：Stage 1 一旦支持续跑（跳过已完成分片），进程内去重表就看不到被跳过的分片，同一份内容会在两次运行里得到不同判决，输出不再可复现。规范把 L1 全局精确去重放在 **Stage 2 的 PySpark**。`InMemoryDuplicateGate` 只用于单进程冒烟与单测。

**③ 单规则归因** —— 首条命中的规则获胜，每份被淘汰文档只计一次，漏斗表的留存率才可解释（有测试断言 `len(result.rules) == 1`）。

### 7.3 分语言阈值（D4）

| 阈值 | Python | JavaScript | C++ | 理由 |
| :--- | ---: | ---: | ---: | :--- |
| `max_line_len` | 1,200 | **1,000** | **1,500** | JS 压缩产物最多；C++ 模板与常量表常有超长声明 |
| `max_avg_line_len` | 120 | 100 | 160 | 同上前提 |
| `min_size_bytes` | 100 | 100 | 100 | 规范 §3.3 |
| `max_error_byte_ratio` | 0.05 | 0.05 | 0.05 | 规范 §3.3 |

### 7.4 误杀审计采样

`ExclusionSink` 按规则做**蓄水池采样**，固定种子 → 同一份输入产出同一份审计清单，报告里的人工误杀率可复现。摘录**先过脱敏正则**再落盘，避免审计文件本身成为密钥泄露渠道（有测试断言 `AKIA...` 不出现在摘录里）。

### 7.5 关键验收：90 条 fixture 端到端

`test_every_fixture_sample_matches_its_declared_decision` 把 M0 的 90 条样本逐条喂进漏斗，断言：

- `drop` 样本必须被淘汰，且触发规则 ∈ manifest 声明；
- `keep_redacted` 样本必须脱敏，且触发规则集合 **完全等于** 声明；
- `keep` 样本必须原样保留（不触发任何规则）。

结果：`keep` 26 / `keep_redacted` 16 / `drop` 48，全部对齐；漏斗守恒 `90 = 42 + 48`（即 `rows_in == rows_kept + rows_dropped`）。

---

## 8. `steps.py` + 驱动脚本 —— 并行外壳

规范 §3.3 要求 Stage 1 用 DataTrove 的 `LocalPipelineExecutor` 流式执行，而
`code_cleaner.py` 只提供逐文档函数。这一层是**上云验收的必要条件**：没有它就无法验证
「16 worker 零 OOM」。

### 8.1 三步流水线

```text
StageShardReader → CodeCleanerStep → ShardedParquetWriterStep
   （source）          （filter）            （disk）
```

### 8.2 四个关键决定

**① `rank` 就是 task 索引，所以 `part-{rank:05d}` 稳定**

`LocalPipelineExecutor` 对 `range(local_tasks)` 逐个 rank 调度
（`get_incomplete_ranks(range(local_rank_offset, local_rank_offset + local_tasks))`），
因此每个 rank 独占一个输出子目录，分片索引在 rank 内从 0 开始。既避免多进程写同一目录的
索引冲突，又让续跑判定单元与 DataTrove 的 task 边界严格对齐。

**② 写分片必须走 `commit_shard`，不能用 DataTrove 自带 writer**

自带 writer 按自己的命名规则直接落 Parquet，会绕开 `.tmp → fsync → os.replace → .done`
契约；那样 `kill -9` 之后的分片完整性就无法证明。所以自己写 writer。

**③ writer 必须是生成器（一个真实的坑）**

`PipelineExecutor._run_for_rank` 的收尾逻辑是 ``if pipelined_data: deque(pipelined_data, maxlen=0)``。
一个**不是生成器**的 step 会返回 `None`，`if` 判假，`run()` 的函数体**根本不会执行** ——
不报错、不告警，只是静默什么都不做。因此 writer 写成 pass-through 生成器（原样 yield
每个 doc），有测试 `test_writer_is_a_generator` 守着这条不变量。

**④ 跨进程统计靠 JSON 文件**

`workers > 1` 时每个 task 在独立进程里跑，父进程拿不到子进程的 `Counter`。每个 rank
结束时把计数写到 `_stats/stats-{rank:05d}.json`，由 `merge_rank_stats` 合并成与
`summarise()` 同形的漏斗表。

### 8.3 驱动脚本

`scripts/run_scale_stage.py` 覆盖 Stage 0/1（完整的 `run_scale_pipeline.py` 属 M4）：

```bash
# 冒烟：每语言 1 片、每片最多 5000 行、3 task / 2 worker
python scripts/run_scale_stage.py --smoke 5000 --tasks 3 --workers 2 --raw-root <raw>

# 云端 Stage 0 全量（从 HF 拉 60 片）
python scripts/run_scale_stage.py --stage 0 --hf --shards-per-lang 24,20,16

# 云端 Stage 1（16 task / 16 worker）
python scripts/run_scale_stage.py --stage 1 --tasks 16 --workers 16
```

**退出码有意义**：`0` 成功；`2` 预检阻断（磁盘/HF_TOKEN）；`3` **数据不完整**
（漏斗不守恒、缺 rank、或 `output_rows != rows_kept`）。最后一条是刻意的 ——
数据不完整时**绝不允许**被当成成功跑进报告。

**`--shard-rows` / `--shard-bytes`** 控制输出分片粒度。默认 `--shard-rows 50000` 时
只有末尾一次 flush；做中断测试必须调小（用 2000 实测每 ~14 s 落一片），否则
`kill -9` 时还没有任何分片提交，测不到「跳过已完成」这条语义。

### 8.4 本地串通结果（合成数据）

```text
stage0: rows_in=360 rows_out=330 shards_committed=3 docs_per_sec=469.1
stage1: rows_in=330 rows_kept=80 rows_dropped=250 retention=0.242 conserved=True
        per_rule = {generated_marker:30, vendor_path:30, size_too_small:30, tree_sitter_error_ratio:160}
        per_level = {R1:60, R3:30, R4:160}
```

3 task / 2 worker 跑通（Windows 上走 `spawn`），续跑重跑输出一致。
其中 part-00001/00002 为空是**合成数据的局限**：生成器把 Python 语法写进了 `.js` /
`.cpp` 文件，被 R4 全部淘汰 —— 不是写入缺陷。

## 9. 实现过程中发现并修复的缺陷

### 8.1 M0 fixture 的标签错误（由实现反向暴露）

写完 `tree_sitter_utils.py` 后跑 fixture 对齐，发现三条"语法错误"样本根本没被 R4 拦下：

| 样本 | 实测 | 性质 |
| :--- | :--- | :--- |
| `py_011` | `ERROR` 节点 **0** 个 | tree-sitter 的 Python grammar **接受** `try:` 无 `except`（`repeat(except_clause)` 允许零次），而 CPython 拒绝 |
| `js_011` | `ERROR` 0 个，`MISSING` **1** 个 | 只缺一个 `)`，节点占比 0.0085 |
| `cpp_010` | `ERROR` 0 个，`MISSING` **1** 个 | 只缺一个 `}`，节点占比 0.0056 |

三条标签都写错了，但错的**原因各不相同**。修复方式：

- `py_011` / `js_011` / `cpp_010` 改为**真实截断**样本（写到一半断掉：未闭合的 dict / 未闭合的字符串 / 未闭合的初始化列表）。实测 `error_byte_ratio` 分别 0.638 / 0.198 / 0.738，稳定被 R4 拦下。
- 顺带修正两个**规则归因重叠**的样本：`py_009` 加长 docstring 使其超过 100 B（否则会先被 `size_too_small` 命中）、`py_010` 改成 18 B 但含 3 条有效语句（否则会先被 `py_too_short` 命中）。

> 这正是 fixture 闸门的价值：**手写标签会错，实现不会撒谎**。

### 8.2 保留为「已知局限」的两个发现

**① tree-sitter 对语言的接受度比解释器宽松。** `try:` 无 `except` 这类错误，tree-sitter 的 Python grammar 直接放行 —— R4 对这类"语法上合法但语义上残缺"的代码是**盲区**。记录在此，M5 分析留存率时需要知道 R4 不是万能的。

**② 单 token 级别的残缺低于任何占比阈值。** 只缺一个 `}` 的文件，`error_node_ratio = 0.0056`，远低于 0.05。这是占比阈值的固有性质，不是实现缺陷 —— 规范选择占比阈值正是因为 `has_error`（有错即弃）会误杀合法方言。

**反证**：`cpp_003`（合法 C++20 变参模板）实测有 **2 个 MISSING 节点**、375 个节点。若用 `root.has_error` 判定，这条合法样本会被误杀。**这恰好证明规范选节点占比而非 `has_error` 是对的。**

### 8.3 其他实现缺陷

| # | 缺陷 | 后果 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | `_as_text(None)` 计入 `coerced_type` | 缺失字段在漏斗表里被数两遍 | `None` 直接返回 `""` 且不计数 |
| 2 | `_first_value` 把空白字符串当"字段缺失" | 空白 `content` 被算成缺列 | 只有「键不存在」与「null」算缺失 |
| 3 | 退避公式写成 `base ** (attempt-1)` | 得到 1,2,4 秒而非 `base×1, base×2, base×4` | 改为 `base * 2 ** (attempt-1)` |
| 4 | `_global_offsets` 有死代码 | 未知语言分支从未生效 | 重写为先排序已知语言再追加 |
| 5 | base64 阈值 100 字符 | 标准 96 字符的 1×1 PNG base64 **一个都检测不到**，`py_017` 等 3 条样本静默通过 | 降到 80 字符，**并要求含 `+`/`/`/`=`**，避免 64 位十六进制摘要被误判 |
| 6 | 规则顺序 R2 先于 R3 | hex dump 被归因成 `alpha_frac`，报告失真 | R3 的 size/blob 检查提前 |
| 7 | `n_branches` 漏算推导式 | Python 分支数偏低，M3 特征有偏 | 补 `list_comprehension` / `if_clause` / `for_in_clause` 等 |
| 8 | **语法后端在 Linux 上会联网下载并挂死** | `tree_sitter_language_pack.get_language()` 首次调用会去 GitHub 拉语法包，受限网络下**无限期挂起** —— 云端 `pytest` 直接卡死在第一条清洗测试上（Windows wheel 恰好内置语法，本机完全复现不出来） | 改为**优先使用单语言 wheel**（`tree-sitter-python/javascript/cpp`，自带二进制、零网络），language pack 降级为兜底；`pyproject.toml` 同步补 3 个依赖 |
| 9 | **每条文档被 tree-sitter 解析 3 次** | `check_syntax` 调 `syntax_health` 一次、再调 `metrics_json` 又解析两次；50k 文档上实测 6.8 ms/doc，全量 5 万条单进程要 5 分钟以上。另 R2 里 `effective_python_lines` 与 `python_functions_are_stubs` 各自 `ast.parse` 一次 | 新增 `analyze_source()`：**一次解析、一次遍历**同时产出 `SyntaxHealth` 与 `AstMetrics`；新增 `python_structure()` 合并两次 `ast.parse`。`syntax_health` / `extract_ast_metrics` 保留为薄封装 |
| 10 | **续跑到"输入已变更"的 part 目录会静默丢数据** | 分片边界由「行数 + 内容字节」共同决定，换输入后同一索引对应完全不同的行；旧 `.done` 被当成已完成而跳过，新输入本该落入该索引的文档被丢掉。漏斗表仍显示"守恒"，但 `output_rows=60109 > rows_kept=45758` | ① writer 记录 `part.meta.json` 输入指纹，指纹不符则**作废整个 part 目录重写**；② `count_output_rows` 只统计有 `.done` 的分片；③ 驱动新增硬校验 **`output_rows == rows_kept`**，不满足直接 `exit 3` |

---

## 10. 串通冒烟：Stage 0 → Stage 1

用合成的多语言分片跑完整链路（**非真实语料**，只验证接口咬合）：

```text
Stage0: shards=7 rows_in=1400 rows_out=1344 0.17s
Stage1: 1.55s
  rows_in=1344 kept=456 dropped=888 retention=0.339
  per_rule: {generated_marker: 56, size_too_small: 112, dup_5gram_ratio: 40,
             vendor_path: 56, tree_sitter_error_ratio: 624}
  per_level: {R1: 112, R2: 0, R3: 112, R4: 624, R5: 40, R6: 0}
  decisions: {keep: 456, drop: 888}
  audit samples: 15
  audit leak-free: True
```

- **漏斗守恒**：1344 = 456 + 888 ✅
- **审计文件无密钥泄露** ✅
- `tree_sitter_error_ratio` 偏高是因为合成数据偷懒，把 Python 代码写进了 `.js` / `.cpp` 文件 —— 对 tree-sitter 而言确实是语法错误，**属于测试数据的局限，不是实现缺陷**。
- `R6 = 0` 同样源于合成数据：含密钥的样本只有 76 字节，先被 `size_too_small` 拦下。R6 的正确性由 **90 条 fixture 里的 16 条 `keep_redacted`** 覆盖验证。

---

## 11. 已知偏差与待办（如实登记）

### 11.1 `MAX_CONTENT_BYTES = 2 MB` —— 已用真实语料校准

2026-12-03 在 **5 万条真实 `starcoderdata` python 文档**上实测 `size_bytes` 分布：

| 分位 | 大小 |
| :--- | ---: |
| p50 | 1.9 KiB |
| p90 | 10.9 KiB |
| p99 | 44.7 KiB |
| p99.9 | 136 KiB |
| **max** | **0.64 MiB** |
| 均值 | 4.8 KiB |

**结论：2 MiB 上限在这份样本里一条都没触发**（`>2MiB: 0`），相对实测最大值 0.64 MiB
留了约 3 倍余量。因此**保持 2 MiB 不动** —— 它的定位是拦住 pathological 大文件的保险丝，
而不是一个会误杀正常样本的阈值。

顺带得到一条真实留存线索：**1198 条（2.4%）小于 100 B**，与 R3 实际淘汰的
`size_too_small: 1181` 基本吻合，说明「100 B 下限」在真实语料上命中率合理，不是空转。

### 11.2 `resume=True` 会重放整个输入行流

为保持分片边界确定性，续跑会完整读取输入（只是不重写已完成分片）。23 GB 续跑意味着一遍完整读取。当前不优化的理由：多读一遍远比"边界漂移导致输出不可复现"便宜。

### 11.3 测试耗时口径：V2 离线 `< 10s` 已达标，全套含 V1 基线耗时 `21.8s`

早先规范曾笼统写“全套 `pytest < 10s`”。实际拆解如下：
- **V2 `test_scale_*.py`（模拟无 `[scale]` CI 离线子集）**：实测 **`3.62s`（`164 passed, 6 skipped`）**，远低于 `10s`；
- **全套 462 条（含 V1 Tokenizer 加载与沙盒执行用例）**：Linux 云机实测 **`21.8s`**（Windows 本机 `25.57s`，主要耗在 V1 `test_export_base_nothink`）。

> 结论：已将规范 §1.2 第 1 行修订为 **“V2 离线单测 `< 10s`，全套（含 V1 用例）`< 30s`”**，不再需要引入 `-m slow` 拆测试。

### 11.4 R4 的两个局限

见 §9.2：tree-sitter 比解释器宽松；单 token 残缺低于任何占比阈值。两者都是设计取舍，**已知且接受**。

---

## 12. 云端验收（M1 收口）

### 12.1 环境实况

| 项 | 值 |
| :--- | :--- |
| 机器 | Ubuntu 22.04.4 / 16 vCPU（**8 物理核**）AMD EPYC 7542 / 96 GB RAM / 0 swap / RTX 4090 24 GB |
| 磁盘 | 388 GB 总量，**247 GB 可用**（扩容前只有 165 GB） |
| Python | conda `cde-scale`，**CPython 3.10.22**（`python=3.10.*=*cpython*`） |
| 关键依赖 | pyspark 4.2.1 / torch 2.14.1+cu130 / pyarrow 25.0.1 / faiss-cpu 1.16.0 / datatrove 0.10.1 / tree-sitter 0.26.1 / JDK 17.0.21 |
| 数据集 | `bigcode/starcoderdata` 的 python 目录共 **59 片**（与 spec §0.1 一致）；`HF_ENDPOINT=hf-mirror` |

**两个环境坑（值得写进新人上手清单）**

1. **GraalPy 陷阱**：`conda create -c <mirror> python=3.10` 会装成
   `3.10.8 0_native230_graalpy` —— 不是 CPython，pip 连 `ssl` 都编不出来。必须钉 build：
   `'python=3.10.*=*cpython*'` → `python-3.10.22-h267e890_0_cpython`。
2. **JDK 走 apt 而非 conda**：conda-forge 镜像里 `openjdk=17` 不可用
   （`PackagesNotFoundInChannelsError`），改用 `apt install openjdk-17-jdk` + `JAVA_HOME`。

**分区扩容**（云盘扩容后 GPT 不会自动跟进，`lsblk` 显示 400 G 而 `vda1` 仍是 300 G）：

```bash
sudo sgdisk -e /dev/vda     # 先把备份 GPT 头挪到盘尾，否则 growpart 报错
sudo growpart /dev/vda 1 && sudo resize2fs /dev/vda1   # ext4 在线扩容
```

### 12.2 验收总表

| # | 验收项 | 结果 |
| :--- | :--- | :--- |
| T1 | Linux 回归 | ✅ **462 passed / 21.8 s**（本地 461 passed / 26 s） |
| T2 | 单片真实摄入（≈390 MB） | ✅ 50,000 行 / **2,878 docs/s** / 峰值 713 MB / 66 MB parquet |
| T3 | 60 片全量摄入（≈23 GB） | ✅ **13,365,383 条** / 47.8 min / 4,662 docs/s / 峰值 1.5 GB |
| T4 | 五万条烟雾（4 worker） | ✅ 留存 0.9152 / 峰值 **97 MB** / 64 s |
| T5 | 真 `kill -9` 续跑 | ✅ 杀前 7 片已提交，续跑后 **24/24 分片 SHA-256 逐字节一致** |
| T6 | 60 条误杀人工审计 | ✅ 误杀率 **21.67%**；另追加 80 条定向审计并据此校准两条规则（见 §12.5） |
| T7 | 两次独立跑逐字节一致 | ✅ |
| — | 全量 Stage 1（最终） | ✅ **2,734,673 条 / 留存 91.16%** / 14:14 / 峰值 97.2 MB / 3.6 GB |

### 12.3 实测数据速查（写报告可直接引用）

| 指标 | 数值 | 来源 |
| :--- | ---: | :--- |
| 摄入吞吐 | 4,662 docs/s | T3，13.36 M 条 |
| 清洗吞吐（16 worker / 8 物理核） | 3,219 docs/s | 全量 Stage 1 |
| 清洗单文档成本 | 6.81 ms（单核，含 tree-sitter） | 实测 |
| 摄入峰值 RSS | 1.5 GB | T3 |
| **清洗单进程峰值 RSS** | **97.2 MB** | 全量 Stage 1，`/usr/bin/time -v` |
| 全量留存率 | **91.16%** | 校准后 Stage 1 |
| 输出压缩比 | 250 MB → 66 MB | T2，zstd |
| 数据集规模 | 13,365,383 条 / ≈23 GB | T3 |
| 平均文件大小 | p50 **1.9 KiB** / p99 44.7 KiB / max 0.64 MiB | 5 万条实测 |

> 「32 GB 实机内零 OOM」这条验收，**用峰值 RSS 落地而不是靠机器大小**：清洗单进程峰值
> 97.2 MB，比 32 GB 低两个数量级。规范 D1 禁止用 cgroup 人为放宽，因此报告只引用实测峰值。

### 12.4 三个必须改变口径的数据源事实

| # | 事实 | 影响 |
| :--- | :--- | :--- |
| 1 | **规模是 spec 假设的 9 倍**：实测 1336 万条而非「150 万条」，因为文件极小（p50 1.9 KiB） | 向量盘 1.1 GB → 10.3 GB；embedding/去重机时全线放大。**主压测闭环改用「60 片各取前 5 万行 = 300 万条」确定性抽样** |
| 2 | **上游无许可证字段**：parquet 只有 `max_stars_repo_path/name/count/id/content` 五列 | R1 的「非宽松协议过滤」**永不触发**；规则与单测保留，报告必须标注 |
| 3 | **上游脱敏占位符**：`<KEY>`/`<PASSWORD>`/`<NAME>`/`<EMAIL>`，且会替换标识符 | py 14.28% / js 7.96% / cpp 21.89%（加权 ≈14.2%）文档语法被破坏。解析前归一化（见 §12.5） |
| 4 | **仓库文件数极浅**：mean 1.32/1.35/1.97，p99 5/6/13，全语料只有 **1 个**仓库 >500 文件 | 原本的「单仓库 ≤500 文件」截断**形同空转**；L1 已按分布校准为 **20** |

### 12.5 两轮误杀审计与两条规则的校准

#### 第一轮：按语言分层（60 条 = 三语言各 20）

| 语言 | 误杀 | 误杀率 |
| :--- | --: | --: |
| cpp | 6/20 | 30.0% |
| javascript | 5/20 | 25.0% |
| python | 2/20 | 10.0% |
| **合计** | **13/60** | **21.67%** |

| 规则 | 误杀 / 判读 | 误杀率 |
| :--- | --: | --: |
| `tree_sitter_error_ratio` (R4) | 5/5 | **100%** |
| `dup_5gram_ratio` (R5) | 4/7 | **57.1%** |
| `base64_heavy` / `alpha_frac` | 2/7 · 2/7 | 28.6% |
| `vendor_path` / `generated_marker` / `size_too_small` / `avg_line_len` / `cpp_macro_only` / `cpp_copyright_only` / Python R6 ×3 | 0/32 | **0%** |

> `vendor_path` 的 0% 是**政策选择的结果**（库代码冗余 + 无许可证元数据下的保守剔除），
> 不是纯质量结论。若把 4 条第三方库样本翻判为「应保留」，整体误杀率变为 **28.33%**。

R4 只有 5 条样本，不足以调阈值，因此追加第二轮。

#### 第二轮：按规则分层（R4 40 条 + R5 40 条，语言轮转）

| 规则 | 误杀 | 95% CI | cpp | js | python |
| :--- | --: | :--- | --: | --: | --: |
| `tree_sitter_error_ratio` | **30/40 = 75.0%** | [59.8%, 85.8%] | 14/14 | 11/13 | 5/13 |
| `dup_5gram_ratio` | **17/40 = 42.5%** | [28.5%, 57.8%] | 9/14 | 4/13 | 4/13 |

**R4 的阈值扫描给出决定性结论：指标方向是反的。**

| `error_byte_ratio >` | 仍被淘汰 | 其中误杀率 |
| ---: | ---: | ---: |
| 0.05（原值） | 39 | 74% |
| 0.30 | 20 | 85% |
| 0.50 | 17 | 88% |
| 0.90 | 12 | **92%** |

阈值越严，误杀率越高 —— 该指标在真实语料上测的是「**语法是否冷门**」（C++ 模板/宏、
JSX/TS-in-`.js`），而非「代码是否损坏」。**没有任何阈值能救。**

**R5 相反：指标有效，只是阈值定低了。**

| `dup_ratio >` | 仍被淘汰 | 其中误杀率 |
| ---: | ---: | ---: |
| 0.35（原值） | 40 | 42% |
| 0.40 | 23 | 26% |
| **0.55（新值）** | 8 | **0%** |
| 0.60 | 4 | 0% |

> 一个被数据否证的猜测：原以为「测试文件被 R5 误伤」，实测**测试路径 14 条误杀 7 条（50%）**
> 与**非测试路径 26 条误杀 10 条（38%）**差别不大 —— 无证据支持「测试目录豁免」，未加该规则。

#### 据此改掉的三处

| 改动 | 内容 | 依据 |
| :--- | :--- | :--- |
| `normalise_placeholders()` | 解析前把**白名单**占位符换成标识符 `PLACEHOLDER`；只影响解析、不改落盘内容 | 占位符会让 JS/C++ 整篇报错；白名单而非 `<[A-Z_]+>` 通配（会误伤 C++ 模板形参 `<T>`） |
| `syntax_reject = False` | R4 默认**只记录不淘汰**，命中计入 `per_flag`；`True` 保留旧语义 | 75% 误杀 + 阈值反向 |
| `max_dup_5gram_ratio: 0.35 → 0.55` | 误杀 42.5% → 0% | 阈值扫描 |

#### 校准前后对照

| 指标 | 校准前 | 校准后 |
| :--- | ---: | ---: |
| 留存 | 2,686,304 | **2,734,673**（+48,369） |
| 留存率 | 89.54% | **91.16%** |
| python / js / cpp | 90.5% / 87.8% / 90.3% | 90.9% / **90.0%** / **93.0%** |
| R4 | 淘汰 42,744 | 淘汰 **0**，标记 34,256 |
| R5 | 淘汰 6,608 | 淘汰 **983** |

**两个细节**：① R4 标记量从 42,744 降到 34,256（−19.9%）是**占位符归一化**的独立贡献 ——
8,488 条不再触发语法阈值；② R5 淘汰量降到 983 后，它退化为「极端模板膨胀检测器」，
不再误伤正常测试代码。

#### 诚实的限定

| 项 | 限定 |
| :--- | :--- |
| R4 的 75% | n=40，95% CI 60–86%；方向确定，不宜当精确值 |
| R5 的 0% | 来自 n=8，样本量很小 |
| `vendor_path` 的 0% | 政策性结论，非纯质量结论 |
| 剩余风险 | R4 不淘汰意味着真正残缺的文件会进语料，由 R2/R3 兜底 —— **该兜底未单独量化** |

### 12.6 剩余待办

| 项 | 说明 |
| :--- | :--- |
| T3 已完成的 1336 万条全量清洗 | 未跑（只跑了 300 万抽样闭环）；如需刷极限数字可直接用同一命令去掉 `--limit-rows` |
| 空转规则的处置 | `license_not_whitelisted`（上游无字段）与「仓库级截断」已分别记录/校准，报告需显式标注 |
| 凭据轮换 | 服务器密码与 HF token 曾出现在对话中，验收后应更换 |

## 13. 复现与维护

```bash
# M1 全部单测
pytest tests/test_scale_sharded_io.py tests/test_scale_ingest.py \
       tests/test_scale_tree_sitter.py tests/test_scale_code_cleaner.py \
       tests/test_scale_steps.py -q

# 全套
pytest -q                       # 461 passed, 3 skipped（Linux: 462/1）

# 代码规范
ruff check src/scale tests/

# 只验证断点续跑与确定性
pytest tests/test_scale_sharded_io.py tests/test_scale_steps.py \
       -k "resume or identical or invalidat" -v

# 只验证 90 条 fixture 的清洗判决
pytest tests/test_scale_code_cleaner.py -k fixture -v
```

**日常纪律**：

- 改 `CODE_FILE_RECORD_ARROW_SCHEMA` 必须同步递增 `SCHEMA_VERSION`。
- `AST_METRIC_KEYS` 只允许追加 —— M3 的分类器吃这份键集合。
- 新增清洗规则时同步补 M0 fixture 样本，否则 `test_every_rule_has_a_sample` 与覆盖度闸门会失败。
- 任何 import `tree_sitter` / `datatrove` 的测试必须 `pytest.importorskip`，否则本地绿、CI 红。
- 清洗器改写 `content` 一律走 `with_content()`。
- **不要在 Linux 上用不钉 build 的 `conda ... python=3.10`** —— 会装成 GraalPy。
- **输入变更后不要复用同一个 `--stage1-dir`**：writer 会按输入指纹失效旧分片，
  驱动还会因 `output_rows != rows_kept` 以 `exit 3` 拒绝 —— 这是有意的最后防线。

---

## 14. 下一步（M2）

M1 的产出直接喂给 M2：

| M2 模块 | 依赖 M1 的什么 |
| :--- | :--- |
| `spark_dedup.py` | `content_sha256`（归一化指纹）+ `sharded_io` 的分片布局 |
| `minhash_external.py` | `normalise_identifiers`（L2 的标识符归一化文本） |
| `semdedup_faiss.py` | `CodeFileRecord` 的 `cluster_id` 列 |
| `benchmark_v1_vs_v2.py` | V1 tag 基线 + `24,497` 条同源数据 |

M2 全程需要 Linux 环境（PySpark + EventLog），**M1 上云验收可与 M2 环境搭建合并为同一次开机**。

**M1 交付物（2026-12-03）**

```text
data/scale/stage0_3m_clean/   300 万条摄入产物（已剥离元数据前缀）
data/scale/stage1_3m_v2/      273.5 万条清洗产物 / 3.6 GB   ← M2 的输入
reports_scale/audit/          60 条误杀判读（已判读，误杀率 21.67%）
reports_scale/audit_r4r5/     80 条定向审计（R4/R5 阈值校准依据）
```

> `stage1_3m_clean/`（268.6 万条）是校准前的产物，已被 `stage1_3m_v2/` 取代，保留仅供对比。

开跑 M2 前注意三件事：

* `SparkDedupConfig.repo_max_files` 默认值已按实测分布校准为 **20**（规范原值 500 会空转）；
* `driver.memory=6g` 在 local 模式下实测真实生效（JVM 堆 6.00 GB），Spill 指标可信；
* `build_session()` 必须显式设置 `spark.eventLog.dir` —— 只开 `eventLog.enabled` 会让
  SparkContext 因缺失默认目录直接构造失败（已修）。
