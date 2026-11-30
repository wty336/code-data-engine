# Stage 3a 入训前 Token 级 Sanity Check 体检报告

> 校验基座：`Qwen/Qwen3-4B-Base` | 模板：非思考 ChatML (`template: qwen`) | 阻断条件：无重复 BOS、Prompt Loss Mask=`-100`、`<|im_end|>` 单 Token 监督、`P99 <= 3072` 且截断率 `< 2%`。

| 实验臂 | 样本数 | 重复 BOS | Prompt Mask (`-100`) | `<|im_end|>` 监督 | P50 / P95 / P99 (tokens) | 截断数 (截断率) | 状态 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `exp1_dirty_8k` | 8000 | 0 | 100.00% | 100.00% | 453 / 905 / 1308 | 0 (0.00%) | PASS |
| `exp1_prime_dirty_2k` | 2350 | 0 | 100.00% | 100.00% | 431 / 900 / 1333 | 0 (0.00%) | PASS |
| `exp2a_clean_2k` | 2350 | 0 | 100.00% | 100.00% | 386 / 652 / 806 | 0 (0.00%) | PASS |
| `exp2b_mix_2k` | 2350 | 0 | 100.00% | 100.00% | 513 / 1552 / 2090 | 0 (0.00%) | PASS |

- **同 Token 预算对齐建议统一 `max_steps`**（`Exp 1'` / `Exp 2a` / `Exp 2b`，`packing=true, cutoff_len=3072, eff_bs=16, 3 epochs`）：**`61`**
