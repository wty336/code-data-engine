# Stage 1 三级渐进去重统计报告

- **input_count**: `24497`
- **l1_exact_dropped**: `0`
- **l2_minhash_dropped**: `1916`
- **l3_semantic_dropped**: `3624`
- **kept_count**: `18957`
- **diversity_before_l3**: `0.1385`
- **diversity_after_l3**: `0.1571`

## L3 语义去重阈值敏感性扫描表
| 余弦阈值 | 淘汰条数 | 淘汰率 |
| ---: | ---: | ---: |
| 0.85 | 10836 | 47.99% |
| 0.88 | 6207 | 27.49% |
| 0.90 | 3624 | 16.05% |
| 0.92 | 1643 | 7.28% |
| 0.95 | 356 | 1.58% |

## 去重命中样例

- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000055', 'dropped_id': 'code_alpaca_000192'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000197', 'dropped_id': 'code_alpaca_000202'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000188', 'dropped_id': 'code_alpaca_000267'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000055', 'dropped_id': 'code_alpaca_000358'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000333', 'dropped_id': 'code_alpaca_000385'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000055', 'dropped_id': 'code_alpaca_000427'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000055', 'dropped_id': 'code_alpaca_000570'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000222', 'dropped_id': 'code_alpaca_000646'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000526', 'dropped_id': 'code_alpaca_000650'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000390', 'dropped_id': 'code_alpaca_000654'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000261', 'dropped_id': 'code_alpaca_000714'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000312', 'dropped_id': 'code_alpaca_000722'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000055', 'dropped_id': 'code_alpaca_000793'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000566', 'dropped_id': 'code_alpaca_000814'}`
- `{'level': 'L2_structural_minhash', 'kept_id': 'code_alpaca_000640', 'dropped_id': 'code_alpaca_000817'}`
