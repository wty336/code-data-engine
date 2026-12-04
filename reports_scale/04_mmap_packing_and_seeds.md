# 报告 04：Stage 4 打包与种子导出（仓库拼接 / FIM / uint32 mmap / 吞吐）

> 由 `src/scale/report_writer.py` 自动渲染于 2026-12-04T03:54:56+00:00。去污结论见 [报告 03](03_embedding_and_quality_classifier.md) §5，本报告不重复。

## 1. 语言配比与文档留存

| 语言 | 可用字节 | 目标权重 | 保留比例 | 入选字节 |
| :--- | ---: | ---: | ---: | ---: |
| `cpp` | 2,909,575,265 | 20.00% | 46.19% | 1,342,508,438 |
| `javascript` | 1,995,617,978 | 20.00% | 67.34% | 1,342,053,373 |
| `python` | 4,031,365,291 | 60.00% | 100.00% | 4,031,365,291 |

**文档层面**：读入 1,473,972 篇 → 入选 1,129,296 篇（76.62%），配比裁掉 344,676 篇。

> 配比按**字节**对齐，不是按文档数：不同语言的单文件体积差一倍以上，按篇配等于配错。token 层面的实际比例见 §3。

## 2. FIM 与仓库级拼接

| FIM 形态 | 文件数 |
| :--- | ---: |
| `none` | 564,125 |
| `psm` | 282,256 |
| `spm` | 282,915 |

被跳过变换的原因：`empty_middle` 30。这些文件保持原文，不是失败。

仓库级拼接：**696,040** 个仓库、**1,129,296** 个文件；外存桶数 **64**（一级按仓库哈希分组，二级再哈希交错）。

## 3. Token 总量与分语言分布

| 语言 | Tokens | 占比 |
| :--- | ---: | ---: |
| `cpp` | 369,981,087 | 21.95% |
| `javascript` | 329,228,591 | 19.53% |
| `python` | 986,222,289 | 58.51% |
| **合计** | **1,685,431,967** | 100% |

> 占比以**分语言 token 计数**（丢弃尾之前）为基数；入盘量见下方恒等式，两者相差的就是末尾不足一条序列的部分。

序列：**411,482** 条 × `seq_len=4096`，即**入盘 1,685,430,272 tokens**；分片 **85** 个。

> 全量 token 1,685,431,967 中有 **1,695** 个落在末尾不足一条序列的位置被丢弃（不补 pad）。恒等式：入盘 1,685,430,272 + 丢弃 1,695 = 1,685,431,967。

Tokenizer：`Qwen/Qwen3-4B-Base`（resolved `Qwen/Qwen3-4B-Base`，vocab 151,643，local_cache_only=True）。

## 4. `mmap` DataLoader 吞吐

| num_workers | 引擎 | Tokens/sec | Samples/sec | IOPS | 峰值 RSS |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 0 | `torch-2.8.0+cu128` | 98,517,798 | 24,052 | 24,052 | 592 MB |
| 4 | `torch-2.8.0+cu128` | 32,992,959 | 8,054 | 8,054 | 597 MB |
| 8 | `torch-2.8.0+cu128` | 31,521,182 | 7,695 | 7,695 | 601 MB |
| 16 | `torch-2.8.0+cu128` | 37,903,002 | 9,253 | 9,253 | 601 MB |

页缓存全命中场景下单进程已达 98,517,798 tokens/s；多进程受 IPC 序列化与进程调度开销影响降至 37,903,002 tokens/s（**0.38×**，0 → 16 workers；两者均远超 8 卡训练吞吐上限）。

往返校验：抽 8 条样本直接从 `.bin` 回读比对，一致 ✅。

## 5. V1 种子导出（Stage 4B）

| 项 | 值 |
| :--- | :--- |
| 导出条数 | **20,000** |
| 高分池阈值 | `quality_score ≥ 3.1997`（P80 分位） |
| 有分数文档 | 643,921 |
| AST 候选 | 145,888 |
| 簇覆盖 | 1,020 / 1,020 |
| 质量分范围 | 3.2021 – 4.2438（均值 3.6093） |

> **为什么阈值是分位数而不是 4.0**：报告 03 §7-1 实测蒸馏预测集中在 2.719、Python P90 仅 3.28，`quality_score >= 4.0` 会抽到 **0 条**。分位数阈值让高分池随模型漂移自动跟随，阈值本身写进 manifest 可复核（约束 C4）。

## 6. 已知限制

| # | 限制 | 说明 |
| :--- | :--- | :--- |
| 1 | 配比按字节而非 token | 三语言的 token/字节比不同（标识符密度差异），实际 token 配比会有几个点的偏移，见 §3 实测列 |
| 2 | FIM 在文件级 | 仓库级文档由多个文件拼成，FIM 只切单个文件，不跨文件切 —— 跨文件切会造出原文中不存在的依赖关系 |
| 3 | 种子池只覆盖 Python | D4 明确 JS/C++ 浅做、不做 AST 出口，因此 4B 只导 Python |
| 4 | DataLoader 读数的适用条件 | worker 越多 IPC 开销越大；需 ≥ 50 个 batch、batch_size ≥ 8 才能反映多进程收益，小规模压测会被进程启动主导 |
| 5 | 配比的「字节对齐」口径 | 目标权重按字节配平，报告 §3 给出实际 token 占比，两者差值即 token/字节比差异 |

## 7. 复现命令

```bash
# ① 最终清单（C1/C3）
python -m src.scale.final_corpus --l3-root data/scale/dedup/l3 --decontam-root data/scale/dedup/decontam --out-root data/scale/dedup/final
# ② 打包（C5）
python -m src.scale.mmap_packer --final-root data/scale/dedup/final --scored-root data/scale/dedup/scored --out-dir data/scale/packed --tokenizer Qwen/Qwen3-4B-Base --buckets 64 --seq-len 4096 --fim-rate 0.5
# ③ 吞吐
python scripts/bench_mmap_loader.py --packed-dir data/scale/packed --workers 0,4,8,16 --out reports_scale/04_mmap_loader.json
# ④ 种子（C3/C4）
python -m src.scale.seed_exporter --final-root data/scale/dedup/final --scored-root data/scale/dedup/scored --quantile 0.8 --target 20000 --out data/scale/exports/python_oss_seeds.parquet
```

