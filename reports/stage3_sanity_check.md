# Stage 3a 入训前 Token 级 Sanity Check 体检报告

> 校验基座：`Qwen/Qwen3-4B-Base` | 模板：非思考 ChatML (`template: qwen`) | 阻断条件：无重复 BOS、Prompt Loss Mask=`-100`、`<|im_end|>` 单 Token 监督、`P99 <= 3072` 且截断率 `< 2%`。

| 实验臂 | 样本数 | 重复 BOS | Prompt Mask (`-100`) | `<|im_end|>` 监督 | P50 / P95 / P99 (tokens) | 截断数 (截断率) | 状态 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `exp1_dirty_8k` | 8000 | 0 | 100.00% | 100.00% | 453 / 905 / 1308 | 0 (0.00%) | PASS |
| `exp1_prime_dirty_2k` | 2350 | 0 | 100.00% | 100.00% | 428 / 898 / 1333 | 0 (0.00%) | PASS |
| `exp2a_clean_2k` | 2350 | 0 | 100.00% | 100.00% | 385 / 648 / 800 | 0 (0.00%) | PASS |
| `exp2b_mix_2k` | 2350 | 0 | 100.00% | 100.00% | 513 / 1552 / 2090 | 0 (0.00%) | PASS |

- **四臂统一训练预算**：`max_steps=70`、`eff_bs=16`、`cutoff_len=3072`、`packing=true` → 每臂 `70 x 16 x 3072` = **3,440,640 token**，四个臂吃进同样多的 token，数据构成是唯一变量。

| 实验臂 | packing 后每 epoch 步数 | 统一预算下的等效 epoch |
| :--- | ---: | ---: |
| `exp1_dirty_8k` | 72 | 0.97 |
| `exp1_prime_dirty_2k` | 21 | 3.33 |
| `exp2a_clean_2k` | 17 | 4.12 |
| `exp2b_mix_2k` | 30 | 2.33 |

> 推导用的 `target_epochs=3.0` 只决定“建议步数”参考值（**61**），四个臂实际都跑 `configs/experiments.yaml` 里钉住的 `unified_max_steps=70`；等效 epoch 因此各臂不同（见上表），这是等 token 预算而非等 epoch 的结果。`exp1_dirty_8k` 的 70 步 ≈ 0.97 个 epoch，等于把 8K 脏池完整过一遍，没有样本被浪费。
