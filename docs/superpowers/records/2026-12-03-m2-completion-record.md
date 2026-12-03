# M2 完成记录：三级去重与性能压测（2026-12-03 收口）

> 上游产出见 [M1 完成记录](2026-12-03-m1-completion-record.md) §12；规模决策见
> [子集规模决策](../records/2026-12-03-subset-scale-decision-brief.md)；对外结论见
> [报告 02](../../../reports_scale/02_dedup_scale_and_v1_benchmark.md)。

## 1. 模块总览

| # | 模块 | 规范章节 | 状态 | 行数 | 单测 |
| :--- | :--- | :--- | :--- | ---: | ---: |
| 1 | `src/scale/spark_dedup.py` | §3.4 L1 | ✅ | 598 | 24 |
| 2 | **`src/scale/datatrove_minhash.py`** | §3.4 L2 | ✅ **生产路径** | 426 | 7 |
| 3 | `src/scale/minhash_external.py` | §3.4 L2 | ✅ **回退实现** | 652 | 34 |
| 4 | `src/scale/semdedup_faiss.py` | §3.5 3C | ✅ | 365 | 并入 #3 |
| 5 | `src/scale/benchmark_v1_vs_v2.py` | §3.4 / 报告 02 | ✅ | 646 | 并入 #1 |
| — | `scripts/run_scale_stage.py`（`--stage 2`） | 驱动 | ✅ | 832 | 1 |

```text
新增实现                       3,519 行（含回退实现 652 行）
驱动 Stage 2 增量              约 180 行
新增测试                       60 条（另有 5 条依赖 faiss/pyspark 时跳过）
```

## 2. 验收结果

| 指标 | 结果 |
| :--- | :--- |
| 测试 | 本地 **534 passed / 6 skipped**；云端 **478 passed / 1 skipped** |
| 代码规范 | `ruff check src/scale tests scripts/run_scale_stage.py` 全绿 |
| 验收 ①（L1 Shuffle/Spill） | ✅ 11.5 GiB（11,745.7 MiB）单向 shuffle、12.3 GiB（12,600.0 MiB）内存溢写、4.9 GiB（5,039.0 MiB）磁盘溢写，6 GB 堆内无 OOM |
| 验收 ②（L2 外存全量 + datasketch 对照） | ✅ 三语言 253 万条跑通；datasketch 线性曲线已测 |
| 验收 ③（L3 吞吐 + 复杂度 + V1 回归） | ✅ 24,497 上 **82.9×** 加速、保留集 Jaccard 0.9999；V1 回归 Jaccard 0.895 |

### 2.1 验收口径映射（spec §1.2 验收项 3）

| # | 验收要求 | 落地方式 | 结果 |
| :--- | :--- | :--- | :--- |
| ① | PySpark L1 实测低内存下 Shuffle Read/Write 与 Disk Spill | `driver.memory=6g` + `shuffle.partitions=200`，从 EventLog 解析四个字节数 | 见 §7.1 |
| ② | 外存 4-Stage MinHash 在 32 GB 内跑通全量，并对比单机 `datasketch` 的 OOM 临界点 | datatrove 原生四阶段（外存并查集）跑三语言全量；`benchmark_v1_vs_v2 --mode datasketch` 扫内存曲线 | 见 §7.2 / §7.5 |
| ③ | FAISS L3 在 V1 的 24,497 条上对比 O(N²) 基线的吞吐与复杂度 | `--mode faiss` 多档规模 + `--mode v1v2` 同源回归（阈值对齐 V1 的 0.90） | 见 §7.3 / §7.4 |

> 验收 ② 的"OOM 临界点"部分**结论与原计划相反**：datasketch 在本项目规模内不会 OOM，
> 改为给线性曲线与外推（§8 限制 4）。

### 2.2 三个关键决策

**① L2 用 datatrove 原生四阶段，而非自实现**

初版是自实现（`minhash_external.py`，641 行），能跑但并查集常驻内存（273 万条约 220 MB）。
改用 datatrove 的理由：它的并查集是**外存**实现（`.dups` → `.remove`），"受限内存内跑通全量"
这句话才站得住；报告也能直说 "DataTrove 4-Stage"。接入点已由源码确认：
`load_word_tokenizer()` 接受 `WordTokenizer` **实例**（注释写明 "for custom tokenizers"），
因此把 tree-sitter 归一化包一层即可，**不需要 spacy**。自实现保留作回退与交叉验证。

**② L3 用 `bge-small-en-v1.5` 真向量，而非哈希伪向量**

验收 ③ 要求"去重前后最近邻平均距离"，哈希向量的近邻距离是噪音、该指标直接失效；
且 **V1 本身就用 `BAAI/bge-small-en-v1.5`**（`src/curation/dedup.py:24` +
`configs/curation.yaml`），换模型会让"回归对比"变成"换模型对比"。

**③ 阈值与范围口径（两个数字，不可混表）**

| 模式 | 阈值 | 来源 | 范围 |
| :--- | ---: | :--- | :--- |
| `--mode v1v2` | **0.90** | 对齐 V1 的 `DedupConfig.semantic_threshold` | V1 = L1+L2+L3；V2 = 仅 L3 |
| `--mode faiss` | **0.92** | V2 主流程取值 | 两侧都只做 L3（纯聚类近似对比） |

阈值的实际取值与来源写进 JSON（`threshold` / `threshold_source`），结果里还带 `scope` 字段
声明两边范围不同 —— 报告生成时无法"不小心"混表。

**④ 模型对比实验（决定上述 ② 的依据）**

27,258 条 V1 语料，K=256，阈值 0.92，同一张 4090：

| 模型 | 维度 | docs/s | 删除量 | 删除率 | 相似度 p50 | p99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`BAAI/bge-small-en-v1.5`** | 384 | **819** | 4,411 | **16.18%** | 0.6108 | 0.7864 |
| `jinaai/jina-embeddings-v2-base-code` | 768 | 237 | 1,771 | 6.50% | 0.1538 | 0.5821 |

两模型删除集 **Jaccard 仅 0.288**（交集 1,381 / 仅 bge 3,030 / 仅 jina 390）。

**三条结论**：① 阈值 0.92 是**模型相关**的 —— bge-small 的相似度挤在 0.61 附近（英文检索模型
对代码的压缩效应），jina 展开在 0.15，同一绝对阈值含义完全不同，跨模型比删除量没有意义；
② 重合度 0.29 说明"什么算近重复"高度依赖模型，这是报告必须写明的不确定性；
③ jina-code 并没有更差，只是它的 0.92 更靠尾部 —— 要公平评估必须先按分位数校准阈值，
留到 M3 前再定。

### 2.3 GPU 环境修复（M3 的前置条件）

```text
原状：torch 2.14.1+cu130，驱动只支持 CUDA 12.8 → cuda available: False（4090 完全用不上）
试错：--index-url https://download.pytorch.org/whl/cu128 → 失败（该索引没有 triton==3.4.0）
可行：pip install torch==2.8.0 -i <PyPI 镜像>    # PyPI 的 2.8 默认即 cu128 构建
结果：torch 2.8.0+cu128 / RTX 4090 / 4096 矩阵乘 0.075 s
```

> 影响面：修好前 L3 只能用 CPU（27,258 条要十几分钟）；修好后 819 docs/s，
> 273 万条嵌入约 56 分钟。若 M3 重装环境，**必须重新确认 `torch.cuda.is_available()`**。

## 3. `spark_dedup.py` — L1 精确去重与仓库截断

**职责**：读 Stage 1 分片 → 按 `content_sha256` 全局精确去重 → 按 `(repo_name, lang)` 窗口截断
（`repo_max_files=20`）→ 落盘并生成 `.done` 契约 → 从 Spark EventLog 解析 Spill 指标。

### 3.1 低内存路径是必需的，不是优化

`dropDuplicates` / `Window` 会把**整行**（含 `content`，均值 1.7 KB）带进 shuffle 与聚合状态。
273 万条 ≈ 3.6 GB 宽行在 6 GB 堆内**必然 OOM**（实测两次都挂在 stage 4）。因此默认走
`low_memory_join`：

1. 只取决策列（`doc_id` / `content_sha256` / `repo_name` / `lang` / `size_bytes`，约 100 B/行 ≈ 270 MB）做去重与截断；
2. 得到 `doc_id` 白名单后 `inner join` 回宽表 —— 宽行只在 join 时按 200 分区摊开（约 18 MB/分区）。

朴素路径（整行 shuffle）保留为 `low_memory_join=False`，用于对照实验。

### 3.2 两个必须写进新人清单的陷阱

| 陷阱 | 症状 | 处置 |
| :--- | :--- | :--- |
| **Parquet 向量化读取器** | `OutOfMemoryError: Cannot reserve additional contiguous bytes in the vectorized reader (requested 16–19 MB)` | 默认关闭（`enableVectorizedReader=false`），批大小降到 128。4096 行 × 1.7 KB ≈ 7 MB/批，并发即爆 |
| **Spark 4.2 事件日志是 zstd 压缩二进制** | 按文本行解析 → `task_count = 0`，**把 17.6 GB 真实溢写报成"未观测到 spill"** | `_iter_event_lines()` 用 `zstandard` 流式解压（`read_across_frames=True`），并按 `Event` 字段后缀匹配 `SparkListenerTaskEnd` |

第二个陷阱尤其危险：它不会报错，只会静默给出全 0 指标，然后被写进报告。

### 3.3 输出收养

Spark 自己写 parquet 不产生我们的 `.done`。`adopt_spark_output()` 把 `part-*.parquet` 逐个
改名成 `shard_XXXXX.parquet`、算 SHA-256、最后写 `.done` —— 顺序与 `sharded_io.commit_shard`
完全一致，下游可继续用 `load_done_records` / `iter_shard_rows`。

## 4. `datatrove_minhash.py` — L2 生产路径（外存四阶段）

**为什么从自实现切回 datatrove**：datatrove 的并查集是**外存**实现（`.dups` → `.remove`），
「在受限内存内跑通全量」这句话才站得住；而且报告里能直说「DataTrove 4-Stage」而不是
「自实现同构」。

### 4.1 接入点：自定义 `WordTokenizer`

`load_word_tokenizer()` 明确支持传入 `WordTokenizer` **实例**（源码注释 "for custom tokenizers"），
因此把 M1 已有的 tree-sitter 归一化包一层即可，**不需要 spacy**：

```python
class TreeSitterWordTokenizer(WordTokenizer):
    def word_tokenize(self, text): return normalise_tokens(self.code_lang, text)
```

`dedup_minhash_datatrove()` 按语言各跑一遍完整四阶段；`lang_filter_step()` 插在
Signature 与 Filter 之前，保证只处理当前语言（详见 §6 缺陷 4）。

### 4.2 三个踩坑（都会静默出错或直接崩）

| 坑 | 症状 | 处置 |
| :--- | :--- | :--- |
| `TextNormConfig` 默认行为 | 会小写、去标点 —— **对代码是破坏性的归一化** | 七个开关全部置 `False` |
| `hash_fc="xxhash"` 与 xxhash 4.x 不兼容 | datatrove 把 `str` 传给 `xxhash.xxh64_intdigest`（只收 bytes）→ `TypeError: Strings must be encoded before hashing` | 改用其 `sha1` 分支（`HashConfig(precision=64, hash_fc="sha1")`） |
| `remove` 是 rank 内索引 | 按 doc_id 对不上 | 由 datatrove 自己的 `MinhashDedupFilter` 处理，我们只接管输出 |

`num_buckets=14 × hashes_per_bucket=8 = 112` 个哈希 —— 规范里的「b=14 个 Band」即此值。
（早期误以为 128 要整除 14 是矛盾，实际哈希数不是 128。）

### 4.3 阶段级复用要显式标注

datatrove 四个阶段都会跳过已完成的输出。合并运行时 python 分支的 `elapsed_sec` 只有 **0.02 s**
—— 那是"没干活"，不是"跑得飞快"。已加 `reused_existing` 标记（耗时 <1 s 且有条数），
并在日志里打印「复用已有中间产物（耗时不具参考价值）」。

## 5. `minhash_external.py` — L2 回退实现（保留）

自实现四阶段（`datasketch.MinHash` 只算单文档签名 + 自建外存分桶 + 并查集）。保留原因：
datatrove 适配踩坑时可以对照，也用于交叉验证"两种实现的 kept 集合是否落在一起"。

**必须知道的差异**：它的并查集**常驻内存**（`N × ~80 B`，273 万条约 220 MB），而 datatrove 是外存。
所以**不能用它来主张"外存方案"**。

## 6. 实现过程中发现并修复的缺陷

| # | 缺陷 | 影响 | 修复 |
| :--- | :--- | :--- | :--- |
| 1 | MinHash 签名列用 `int64` | `hashvalues` 是 uint64，近一半取值溢出 | 列类型改 `uint64` |
| 2 | bucket 哈希直接 `int.from_bytes` | 0..2^64-1 写 `int64` 列溢出 | 掩到 63 位（`bucket_from_digest`） |
| 3 | `num_perm % bands` 不整除时静默取整 | 14 与 128 不相容 | 抛错 + 默认改 16（后由 datatrove 的 112 取代） |
| 4 | **datatrove 四阶段没有语言过滤** | 每轮会把另外两种语言塞进当前语法的 tokenizer（必然整篇报错），且整个语料**重复输出 3 遍** | `lang_filter_step()` 插在 Signature/Filter 前 |
| 5 | `.dups` 按"文本行数"统计 | 二进制文件，统计完全错 | 改读 `.remove` 的 uint32 记录数（`size // 4`） |
| 6 | `rows_in` 统计整个混合语言目录 | 每语言都报全量条数 | 改 `kept + removed_by_cluster`（本语言口径） |
| 7 | `build_session` 只开 EventLog 不设目录 | `FileNotFoundException: /tmp/spark-events` 让 SparkContext 直接构造失败 | 总是解析并 `mkdir` 默认目录 |
| 8 | `list_input_parquet` 只扫顶层 | Stage 1 是 `part-*/shard_*.parquet`，L1 直接报"没有 parquet 分片" | 递归扫 `part-*/` + 顶层 |
| 9 | `write_stage_manifest(manifest, dir/file)` 参数反了 | Stage 2 收尾必 `TypeError` | 改成 `(stage_dir, manifest)` |
| 10 | 计划里的 `--l2-workers` 在 CLI 未定义 | 直接运行报参数错误 | 新增 `--l2-workers` / `--l2-engine` / 两个 minhash 参数 / 两个 L1 调优参数 |
| 11 | Stage 2 的 L2 仍调旧的 `dedup_minhash` | 走的是内存并查集，与"用 datatrove"的目标不符 | 切到 `dedup_minhash_datatrove`，旧实现经 `--l2-engine internal` 保留 |
| 12 | **`--mode faiss` 两侧簇数不同 + 合成数据退化** | bruteforce 用 32 簇、FAISS 用 256 簇；噪声 0.12 让簇内相似度普遍 >0.99 → 全退化成"每簇留 1 条"（kept 32 vs 256），比较毫无意义 | 两侧同阈值同数据、bruteforce 不聚类；噪声改混合分布（15% 近似副本 + 其余远） |
| 13 | `VmHWM` 单调不减 | 同进程内 V1/V2 报同一个峰值（2115 MB），分阶段内存无法归因 | 新增 `reset_peak_rss()`（写 `/proc/self/clear_refs=5`）；仍受限于"重置点=当时 RSS"，已如实写入限制 |
| 14 | `len(MinHashLSH)` | `TypeError: object of type 'MinHashLSH' has no len()`，三档扫描全报错 | 去掉该字段 |
| 15 | `dedup_cluster` 每次 `np.vstack` | 每保留一条就拷贝整个矩阵，O(k²·d) | 预分配 `buffer` + `kept_index`，降为 O(k·d) |
| 16 | L3 只返回计数 | 下游无法拿到保留 id / 簇号 | 新增 `collect_ids=True` → `kept_ids` + `cluster_of` |
| 17 | `--v1-samples` 缺省 glob 整个 `data/curated/` | 拼成 9.9 万条（raw 6 万 + python 池 2.7 万 + clean 1.2 万），规模与口径全错 | 缺省锁定 `raw_python_dirty_pool.parquet`（27,258 条） |
| 18 | V1/V2 用哈希伪向量 | 验收 ③ 的"最近邻平均距离"指标失效；且 V1 本身用 bge-small，换模型会让对比失真 | 新增 `--encoder bge`（真 `BAAI/bge-small-en-v1.5`）+ `--text-source instruction`（与 V1 口径一致） |

## 7. 实测结果（详见报告 02）

### 7.1 L1（273.5 万条，6 GB 堆）

```text
rows_in 2,734,673 → 精确重复删 83 → 仓库截断删 202,552 → rows_out 2,532,038
耗时 100.8 s（25,121 docs/s）  输出 4.7 GB（Spark 默认 snappy 压缩）/ 64 分片
shuffle read/write 各 11,745.7 MiB（11.5 GiB）；memory spilled 12,600.0 MiB（12.3 GiB）；disk spilled 5,039.0 MiB（4.9 GiB）；1,508 tasks
```

### 7.2 L2（datatrove 四阶段，112 哈希）

| 语言 | 输入 | 保留 | 移除率 | 耗时 | 签名占比 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| python | 1,057,811 | 923,588 | 12.69% | 263.6 s | 92% |
| javascript | 878,348 | 742,939 | 15.42% | 157.7 s | 90% |
| cpp | 595,879 | 577,129 | 3.15% | 248.3 s | 94% |
| 合计 | 2,532,038 | 2,243,656 | **11.39%** | — | — |

### 7.3 L3 vs O(N²)（阈值 0.92）

| 规模 | O(N²) | FAISS | 加速比 | 保留集 Jaccard |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 0.44 s | 0.15 s | 3.0× | 1.0000 |
| 8,000 | 7.40 s | 0.24 s | 31.0× | 0.9999 |
| 24,497 | 98.50 s | 1.19 s | **82.9×** | 0.9999 |

### 7.4 V1 同源回归（阈值 0.90，语料 27,258 条）

| 口径 | V1（L1+L2+L3） | V2（仅 L3，未计编码） | 保留集 Jaccard |
| :--- | ---: | ---: | ---: |
| 冷缓存（V1 含编码） | 73.6 s | 0.91 s（外部编码 ~25–33 s） | 0.8951 |
| 热缓存（纯去重对比） | 48.0 s | 1.04 s | 0.8951 |

V1 嵌入耗时 ≈ 25.6 s（冷 − 热）；V2 在调用 `run_v2_semdedup` 前已完成向量编码，故纯去重对比以热缓存 `48.0 s vs 1.04 s` 为准。

### 7.5 datasketch 单机内存曲线

| 规模 | 耗时 | 峰值 RSS | 相对上一档增量 |
| ---: | ---: | ---: | ---: |
| 50,000 | 16.7 s | 168.3 MB | +54.4 MB |
| 200,000 | 67.2 s | 333.8 MB | +164.2 MB |
| 500,000 | 169.1 s | 706.7 MB | +369.0 MB |

约 **1.4 KB/文档**，线性外推：273 万 ≈ 3.8 GB，1336 万 ≈ 18.7 GB。

## 8. 已知偏差与限制（如实登记）

| # | 限制 | 说明 |
| :--- | :--- | :--- |
| 1 | **`VmHWM` 无法在同进程内分段归因** | 已用 `clear_refs` 重置，但重置点等于当时 RSS（约 2 GB），V1/V2 的 2113/2063 MB 是进程整体水位而非各自增量 |
| 2 | **V1 基线口径与文档记录不一致** | 原文档 2,375 s 跑在本地笔记本纯 CPU 上；本次在云端 4090+EPYC 复现为 73.6 s（含编码）/ 48.0 s（纯去重），差约 32 倍。**不得用 2,375 s 做除数**，否则会得出"96 倍加速" |
| 3 | **阈值与模型强相关** | bge-small 与 jina-code 在 0.92 下删除率 16.2% vs 6.5%，删除集 Jaccard 仅 0.29。换模型必须重新标定阈值 |
| 4 | **`datasketch` 在本项目规模内不会 OOM** | 原计划"推向 OOM 临界点"不成立；改为给线性曲线 + 机制对比，或 `RLIMIT_AS=32 GiB` 受控实验（须注明人为上限） |
| 5 | **仓库截断实际影响 7.4%** | 早期按 p99 估计"<1%"是错的：头部大仓库单个体量大，累计占比高 |
| 6 | **`vendor_path` 的 0% 误杀是政策结论** | 库代码冗余 + 上游无许可证字段下的保守剔除，不是纯质量判断 |
| 7 | **`minhash_external.py` 的并查集常驻内存** | 273 万条约 220 MB；不得用它主张"外存方案" |
| 8 | **L2 的 `reused_existing`** | 复用中间产物时耗时接近 0，不得当作真实吞吐 |
| 9 | **L2 中间产物未清理** | 每语言约 962 MB 签名 + 桶文件；如需重跑可保留，长期应写入清理策略 |

## 9. 复现与维护

```bash
# L1（273.5 万条，6 GB 堆；预期 100 s 左右）
export JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64
python scripts/run_scale_stage.py --stage 2 --only l1 \
  --stage1-dir data/scale/stage1_3m_v2 --dedup-dir data/scale/dedup \
  --repo-max-files 20 --shuffle-partitions 200 --driver-memory 6g \
  --l1-output-partitions 64 --l1-parquet-batch-size 128

# L2（datatrove 四阶段，三语言）
python scripts/run_scale_stage.py --stage 2 --only l2 \
  --langs python,javascript,cpp --shards-per-lang 24,20,16 \
  --l2-engine datatrove --l2-workers 16 \
  --stage1-dir data/scale/dedup/l1 --dedup-dir data/scale/dedup

# 压测（三个模式互相独立）
python -m src.scale.benchmark_v1_vs_v2 --mode v1v2 --encoder bge --text-source instruction \
  --embedding-cache /tmp/v1emb.npz --out reports_scale/02_v1v2_cold.json
python -m src.scale.benchmark_v1_vs_v2 --mode faiss --clusters 256
python -m src.scale.benchmark_v1_vs_v2 --mode datasketch --sizes 50000,200000,500000
```

**日常纪律**

- **看到 Spill 全为 0 先怀疑日志解析**：Spark 4.x 是 zstd 二进制，`task_count = 0` 就是没读到。
- **低内存压测不能只看堆大小**：向量化读取器与宽行 shuffle 是两个独立的 OOM 源，都要关掉或绕开。
- **datatrove 阶段会静默跳过**：核对 `reused_existing`，别把 0.02 s 当成吞吐。
- **换 embedding 模型必须重标阈值**：0.92 只对 `bge-small-en-v1.5` 有意义。
- **报告里两张回归表不可合并**：`--mode v1v2`（V1 含 L1+L2）与 `--mode faiss`（纯 L3）范围不同。

## 10. 下一步（M3）

M2 的产出直接喂给 M3：

| M3 任务 | 依赖 M2 的什么 |
| :--- | :--- |
| Stage 3A Ray + GPU 嵌入 | `data/scale/dedup/l2/*` 的 224 万条洁净语料 |
| Stage 3B 质量分类器 | `ast_metrics_json`（含 `error_byte_ratio` 等语法特征）+ L3 的 `cluster_id` |
| Stage 3C L3 SemDeDup 全量 | 已就绪：`semdedup(collect_ids=True)` + GPU 嵌入（**torch 已修成 cu128，4090 可用**） |
| Stage 3D 去污 | L2 幸存语料 |

**M3 开机前必须确认**：GPU 可用（`torch 2.8.0+cu128`，`cuda available: True`）。
旧环境的 `torch 2.14.1+cu130` 与驱动 CUDA 12.8 不兼容，`--index-url .../cu128` 又缺
`triton==3.4.0`；可行路径是 `pip install torch==2.8.0 -i <PyPI 镜像>`（PyPI 的 2.8 默认即 cu128 构建）。
