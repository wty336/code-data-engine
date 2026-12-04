# 报告 05：数据集卡片与发布（Code-Data-Engine V2 清洗语料）

> 面向数据集使用者。由 `src/scale/report_writer.py` 自动渲染于 2026-12-04T10:09:54+00:00；工程细节见 [报告 04](04_mmap_packing_and_seeds.md)。

## 1. 概述

由 `bigcode/starcoderdata` 分片子集（输入 3,000,000 篇 / 60 分片（cpp 800,000 / javascript 1,000,000 / python 1,200,000））经六级清洗、L1/L2/L3 三级去重、语义质量过滤与评测去污后的最终语料：**1,473,972 篇**。

| 语言 | L3 保留 | 去污移除 | **最终** | 未分配簇 |
| :--- | ---: | ---: | ---: | ---: |
| `cpp` | 348,202 | 1,085 | **347,117** | 0 |
| `javascript` | 483,298 | 364 | **482,934** | 0 |
| `python` | 647,165 | 3,244 | **643,921** | 0 |

## 2. Schema（每条记录 11 列）

| 列 | 类型 | 说明 |
| :--- | :--- | :--- |
| `doc_id` | `string` | `{lang}_{shard:05d}_{row:06d}`，全局唯一 |
| `lang` | `string` | `python` / `javascript` / `cpp` |
| `content` | `string` | 已脱敏、已归一化的源代码 |
| `repo_name` | `string` | 原始仓库名（空串表示无溯源） |
| `repo_path` | `string` | 仓库内相对路径 |
| `license` | `string` | 开源协议（已过白名单） |
| `size_bytes` | `int32` | UTF-8 字节数 |
| `content_sha256` | `string` | 归一化文本哈希（L1 去重依据） |
| `ast_metrics_json` | `string` | Tree-sitter 静态特征 JSON |
| `quality_score` | `float32` | OOF 蒸馏质量分（0–5，未打分为 NaN） |
| `cluster_id` | `int32` | L3 簇号（`null` = 未分配，负数 = 噪声簇） |

物理布局：Parquet + `zstd` 压缩（发布时按 `final/` 清单回填 `cluster_id` 后导出干净分片）。

## 3. 打包产物统计

| 项 | 值 |
| :--- | ---: |
| 序列数（`seq_len=4096`） | 411,482 |
| 入盘 token 数（`.bin`） | 1,685,430,272 |
| 截断前总 token 数 | 1,685,431,967（末尾丢弃 1,695） |
| 仓库级文档 | 696,040 |
| FIM 比例 | 50.00% |
| Tokenizer | `Qwen/Qwen3-4B-Base`（vocab 151,643） |
| 语言配比（目标） | cpp 20.00% / javascript 20.00% / python 60.00% |

格式：`uint32` 定长 token 流，`train_XXXXX.bin` + `train_XXXXX.idx`。

## 4. Provenance 与许可

- **上游**：`bigcode/starcoderdata`（gated，需接受条款）；本引擎只取给定分片子集（本次实际规模以 Stage 0 manifest 为准）。
- **许可**：源数据为宽松开源协议白名单过滤后的代码；发布时须逐仓库保留 `repo_name` / `license` 字段，下游使用需遵守上游协议的署名与再分发条款。
- **脱敏**：Stage 1 已对私钥、API Key、邮箱、IPv4 等 6 类 PII 做正则脱敏；报告 01 记录了各类命中数。
- **去污**：已对 EvalPlus（HumanEval+/MBPP+）、LiveCodeBench、MultiPL-E（JS/C++）做 10-gram + 语义双信号去污，命中明细见报告 03 §5。

## 5. ModelScope 发布信息（D6）

| 项 | 值 |
| :--- | :--- |
| `dataset_id` | wtyu336/code-data-engine |
| `url` | https://modelscope.cn/datasets/wtyu336/code-data-engine |
| `version` | v1.0.0 |
| `uploaded_at` | 2026-12-04T10:09:36.284611+00:00 |
| `license` | MIT |
| `size` | 1,473,972 rows / 2.39 GiB |

## 6. 使用方式

```python
from src.scale.mmap_packer import MmapTokenDataset

dataset = MmapTokenDataset("data/scale/packed")
sample = dataset[0]  # np.ndarray[uint32], 长度 = seq_len
```

## 7. 引用与限制

- 质量分是**蒸馏模型的排序信号**，不是绝对教育价值；跨语言不可直接比较绝对值。
- 本语料只覆盖 Python / JavaScript / C++ 三种语言，且 Python 做了完整 AST 级清洗，JS/C++ 为浅做（复用同一套算子、分语言阈值）。
- 发布时间早于 2024 年的代码，版本与依赖可能已过时；不构成可执行性保证。

