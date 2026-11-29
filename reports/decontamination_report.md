# Stage 1 EvalPlus (HumanEval+ / MBPP+) 双模去污报告

> 注：本去污管线刻意不触碰独立 Holdout 基准 `LiveCodeBench`，确保下游泛化评测无构造偏差。

- **input_count**: `12281`
- **benchmark_count**: `542`
- **ngram_hits**: `62`
- **semantic_only_hits**: `349`
- **total_contaminated**: `411`
- **kept_count**: `11870`

## 语义去污阈值敏感性扫描表
| 余弦阈值 | 命中条数 | 命中率 |
| ---: | ---: | ---: |
| 0.75 | 4628 | 37.68% |
| 0.80 | 2043 | 16.64% |
| 0.85 | 362 | 2.95% |
| 0.90 | 42 | 0.34% |

## Top 相似度审计表
| Sample ID | Benchmark Task | N-gram 命中 | Max Cosine | 是否拦截 |
| :--- | :--- | :---: | ---: | :---: |
| `code_alpaca_004106` | `226` | True | 0.9741 | True |
| `code_alpaca_000255` | `624` | True | 0.9311 | True |
| `magicoder_oss_002859` | `247` | True | 0.9114 | True |
| `evol_instruct_code_017463` | `HumanEval/78` | True | 0.9075 | True |
| `evol_instruct_code_016460` | `267` | True | 0.8983 | True |
| `evol_instruct_code_010662` | `145` | True | 0.8968 | True |
| `evol_instruct_code_003868` | `247` | True | 0.8771 | True |
| `evol_instruct_code_005389` | `HumanEval/90` | True | 0.8676 | True |
| `evol_instruct_code_015305` | `HumanEval/66` | True | 0.8669 | True |
| `evol_instruct_code_003171` | `624` | True | 0.8652 | True |
| `code_alpaca_011539` | `HumanEval/75` | True | 0.8603 | True |
| `evol_instruct_code_019474` | `733` | True | 0.8600 | True |
| `evol_instruct_code_005099` | `HumanEval/94` | True | 0.8505 | True |
| `evol_instruct_code_008946` | `HumanEval/87` | True | 0.8482 | True |
| `code_alpaca_000197` | `251` | True | 0.8406 | True |
