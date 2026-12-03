# M2 执行计划：三级去重与性能压测

> 状态：**代码已完成，未跑真实规模**。本文档在模型对比与 GPU 修复后更新。
> 上游产出见 [M1 完成记录](2026-12-03-m1-completion-record.md) §12。

## 1. 目标与验收口径

对应 spec §1.2 验收项 3 的三条：

| # | 验收要求 | 本次如何落地 |
| :--- | :--- | :--- |
| ① | PySpark L1 实测低内存下 **Shuffle Read/Write** 与 **Disk Spill** | `driver.memory=6g` + `shuffle.partitions=200`，从 EventLog 解析四个字节数 |
| ② | 外存 4-Stage MinHash 在 **32 GB 内跑通全量**，并对比单机 `datasketch` 的 **OOM 临界点** | **用 datatrove 原生四阶段**（外存并查集）跑全量并记峰值 RSS；`benchmark_v1_vs_v2.py` 扫描 10 万/50 万/100 万的单机内存曲线 |
| ③ | FAISS L3 在 V1 的 **24,497 条**上对比 **O(N²) 基线**的吞吐与复杂度 | 用 **bge-small-en-v1.5 真向量**（与 V1 同模型）双跑 |

**输入**：`data/scale/stage1_3m_v2/` —— 2,734,673 条 / 3.6 GB（Py 109.1 万 / JS 90.0 万 / C++ 74.4 万）
**输出**：`data/scale/dedup/{l1,l2,l3}` + `stage_manifest.json` + `reports_scale/02_*.md`

## 2. 模块现状

| 模块 | 行数 | 测试 | 说明 |
| :--- | ---: | ---: | :--- |
| `spark_dedup.py` | 506 | 17 | L1 精确去重 + 仓库截断 + EventLog 解析 |
| **`datatrove_minhash.py`** | 422 | **5** | **L2 生产路径**：datatrove 原生四阶段 + tree-sitter tokenizer |
| `minhash_external.py` | 641 | 31 | L2 **回退实现**（自建并查集），保留作对照 |
| `semdedup_faiss.py` | 344 | — | L3 K-Means + 簇内去重 + O(N²) 基线 |
| `benchmark_v1_vs_v2.py` | 429 | — | datasketch 内存扫描 + 复杂度对比 + V1 回归 |
| 驱动 `--stage 2` | +130 | 1 | L1→L2→L3 编排、manifest、`--only` |

### 2.1 两个偏差已修正

| 原偏差 | 修正 | 落地中的坑（实测） |
| :--- | :--- | :--- |
| D1 自实现四阶段，并查集常驻内存 | **改用 datatrove 原生四阶段**，并查集外存（`.dups` → `.remove`） | ① `TextNormConfig` 默认小写/去标点，对代码是破坏性的 → 全部关闭；② datatrove 把 **str** 传给 `xxhash.xxh64_intdigest`，而 xxhash 4.x 只收 bytes → `TypeError`；改用其 `sha1` 分支；③ `remove` 索引是 **rank 内文档序号**，不是 doc_id |
| D2 哈希向量代替 BGE | **用 bge-small-en-v1.5 真向量** | 验收 ③ 要求「去重前后最近邻平均距离」——哈希向量该指标无意义；且 **V1 本身就用 bge-small**（`src/curation/dedup.py:24`），换模型会让 V1/V2 对比失真 |

**决定性依据**：V1 的 `SentenceTransformerEncoder` 默认模型是 `BAAI/bge-small-en-v1.5`，
`configs/curation.yaml` 也写死同一模型。因此 M2 必须用同模型，否则「回归对比」变成换模型对比。

## 3. 环境修复：GPU 从不可用变为可用

```
原状：torch 2.14.1+cu130，驱动只支持 CUDA 12.8 → cuda available: False
修法：pip install torch==2.8.0 -i <PyPI 镜像>        # PyPI 的 2.8 默认即 cu128 构建
结果：torch 2.8.0+cu128 / 4090 / 4096 matmul 0.075 s
```

> `--index-url download.pytorch.org/whl/cu128` 走不通：该索引没有 `triton==3.4.0`。

## 4. 模型对比实验（已完成）

27,258 条 V1 语料，K=256 聚类，阈值 0.92，同一台 4090：

| 模型 | 维度 | docs/s | 删除量 | 删除率 | 相似度 p50 | p99 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`BAAI/bge-small-en-v1.5`** | 384 | **819** | **4,411** | **16.18%** | 0.6108 | 0.7864 |
| `jinaai/jina-embeddings-v2-base-code` | 768 | 237 | 1,771 | 6.50% | 0.1538 | 0.5821 |

**两模型删除集重合度**：both 1,381 / only-bge 3,030 / only-jina 390 / **Jaccard 0.288**。

**三条结论**

1. **阈值 0.92 是「模型相关」的**。bge-small 的相似度分布集中在 0.61 附近（英文检索模型对代码的
   压缩效应），jina 则展开在 0.15 附近。同一个绝对阈值在两个模型上含义完全不同 —— 因此
   **不能在固定 0.92 下比较两模型的删除量**，必须先按分位数校准阈值。
2. **重合度只有 0.29** 说明 L3 的判定高度依赖模型：两个都"合理"的模型，对"什么算近重复"
   分歧巨大。这是报告里必须写明的不确定性。
3. **M2 选 bge-small**，原因不是它更好，而是：① 与 V1 同模型，回归对比才成立；② 819 docs/s
   → 273 万条约 56 分钟；③ 384 维，存储 2.1 GB。jina-code 的优势需要**按模型校准阈值**后
   才能公平评估，留到 M3 前再定。

> 顺带得到可报告的现象：**bge-small 在 0.92 下删掉 16.18%**，其中有多少与 MinHash 重合
> 尚未测 —— 这也正是 L3 价值的证据（若 L3 删除集与 L2 高度重合，L3 就是多余的）。

## 5. 执行步骤

### 步骤 1：L1 精确去重（Spark）

```bash
python scripts/run_scale_stage.py --stage 2 --only l1 \
  --stage1-dir data/scale/stage1_3m_v2 --dedup-dir data/scale/dedup \
  --repo-max-files 20 --shuffle-partitions 200 --driver-memory 6g
```

预期：20–40 分钟，减少 3–8%；6 GB 堆内**预计发生 Disk Spill**（这正是验收 ① 要的证据）。
失败回退：先 `select` 出 `doc_id/content_sha256/repo_name/lang/size_bytes` 做窗口，再 join 取回整行。

### 步骤 2：L2 datatrove 四阶段（分语言）

```bash
# 逐语言跑；datatrove 的 LocalPipelineExecutor(workers=N) 已按分片并行
python scripts/run_scale_stage.py --stage 2 --only l2 --langs python \
  --stage1-dir data/scale/stage1_3m_v2 --dedup-dir data/scale/dedup --l2-workers 16
```

预期：每语言 15–25 分钟；中间盘 签名 ≈2.8 GB + 桶 ≈1.2 GB；内存峰值远低于 32 GB。
**先用 27,258 条 V1 语料验证**：datatrove 版与我自实现版的 kept 集合应高度重合（这是交叉验证）。

### 步骤 3：datasketch OOM 扫描（独立进程）

```bash
python -m src.scale.benchmark_v1_vs_v2 --mode datasketch --sizes 10000,50000,100000,300000
```

96 GB 上若不 OOM，追加 `RLIMIT_AS=32 GiB` 受控实验，报告写明**这是人为上限**（否则违反 D1）。

### 步骤 4：L3 + V1 基线复现

```bash
# V1 基线：27,258 → 去重后应恰好 24,497（这就是 2,375s 那次运行）
python -m src.scale.benchmark_v1_vs_v2 --mode v1v2 --v1-samples data/curated/raw_python_dirty_pool.parquet
python -m src.scale.benchmark_v1_vs_v2 --mode faiss --vectors 24497 --dim 384
```

跑两遍 V1：**无缓存（含嵌入）**与**有缓存（纯去重）**，V2 同样分列 —— 否则"省了嵌入时间"会被误读成算法更快。

### 步骤 5：报告 02

结构：① L1 去重率 + Shuffle/Spill 四字节数；② L2 四阶段逐阶段耗时/临时盘/峰值 RSS +
datasketch 曲线对照；③ L3 吞吐 + O(N²) 对比 + 近邻距离变化；④ V1 vs V2 回归表；
⑤ 偏差与限制（含 §4 的阈值模型相关性）。

## 6. 风险清单

| 风险 | 概率 | 应对 |
| :--- | :---: | :--- |
| L1 在 6 GB 堆内 OOM | 中 | select + join 回退（shuffle 降 90%） |
| L2 的 bucket 阶段成为瓶颈 | 中 | datatrove 已把桶按 `num_buckets` 并行 |
| L2 去重率异常（>20%）暗示 tokenizer 过度归一化 | 中 | 抽 20 条人工核对 token 序列 |
| datasketch 在 96 GB 上不 OOM | 高 | 讲"线性 vs 平坦"曲线 + `RLIMIT_AS` 受控实验 |
| **L3 删除量高度依赖模型/阈值** | **已确认** | 报告列出 0.88/0.90/0.92/0.95 的阈值敏感性表，并注明 Jaccard 0.29 的模型分歧 |

## 7. 待确认：无

三项决策已定：datatrove 四阶段 ✅ / bge-small 真向量 ✅ / `minhash_external.py` 保留作回退 ✅ /
按分片并行（datatrove executor）✅。
