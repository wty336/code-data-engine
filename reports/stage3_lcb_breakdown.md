# LiveCodeBench Holdout 逐臂拒判分解

> 目的：脏数据微调会把代码风格推向 stdin/文件 IO 脚本，判题沙箱会以 `DangerousCodeError` 拒判。把拒判计入答错，会把「我们拒绝执行」误读成「能力下降」。下表同时给出两种口径。

| 实验臂 | 题数 | 通过 | 含拒判 pass@1 | 拒判数 | 仅可执行 pass@1 | 响应长度中位数 |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: |
| Exp 0 (Base Anchor) | 106 | 27 | 25.47% [18.14%, 34.52%] | 5 | 26.73% [19.07%, 36.10%] | 533 |
| Exp 1 (8K Dirty, s42) | 106 | 14 | 13.21% [8.03%, 20.96%] | 49 | 24.56% [15.23%, 37.10%] | 7156 |
| Exp 1' (2K Dirty, s42) | 106 | 20 | 18.87% [12.56%, 27.35%] | 9 | 20.62% [13.76%, 29.71%] | 9831 |
| Exp 1' (2K Dirty, s123) | 106 | 22 | 20.75% [14.12%, 29.43%] | 6 | 22.00% [15.00%, 31.07%] | 15205 |
| Exp 2a (2K Clean, s42) | 106 | 23 | 21.70% [14.92%, 30.46%] | 7 | 23.23% [16.01%, 32.46%] | 12418 |
| Exp 2a (2K Clean, s123) | 106 | 22 | 20.75% [14.12%, 29.43%] | 8 | 22.45% [15.32%, 31.66%] | 12328 |
| Exp 2b (Mix, s123) | 106 | 23 | 21.70% [14.92%, 30.46%] | 12 | 24.47% [16.89%, 34.05%] | 9623 |
| Exp 2b (Mix, s42) | 106 | 27 | 25.47% [18.14%, 34.52%] | 5 | 26.73% [19.07%, 36.10%] | 7798 |
| Exp 3a (On-policy DPO) | 106 | 24 | 22.64% [15.71%, 31.48%] | 6 | 24.00% [16.69%, 33.23%] | 7420 |
| Exp 3b-filtered (GRPO) | 106 | 26 | 24.53% [17.32%, 33.51%] | 3 | 25.24% [17.85%, 34.42%] | 7419 |
| Exp 3b-random (GRPO) | 106 | 27 | 25.47% [18.14%, 34.52%] | 4 | 26.47% [18.88%, 35.77%] | 7505 |

## 各臂错误类型明细

- `exp0_base`: AssertionError=72, passed=27, TimeoutError=4, UnboundLocalError=1, DangerousCodeError=1, TypeError=1
- `exp1_dirty_8k_s42`: DangerousCodeError=47, AssertionError=33, passed=14, NameError=5, TimeoutError=2, IndexError=2, KeyError=2, TypeError=1
- `exp1_prime_dirty_2k_s42`: AssertionError=73, passed=20, DangerousCodeError=5, TimeoutError=4, IndexError=2, TypeError=1, KeyError=1
- `exp1_prime_dirty_2k_s123`: AssertionError=75, passed=22, TimeoutError=4, IndexError=2, DangerousCodeError=2, TypeError=1
- `exp2a_clean_2k_s42`: AssertionError=72, passed=23, TimeoutError=6, IndexError=4, DangerousCodeError=1
- `exp2a_clean_2k_s123`: AssertionError=74, passed=22, TimeoutError=4, DangerousCodeError=4, IndexError=2
- `exp2b_mix_2k_s123`: AssertionError=63, passed=23, DangerousCodeError=6, TimeoutError=6, IndexError=2, TypeError=2, NameError=2, NoCodeBlockError=1, KeyError=1
- `exp2b_mix_2k_s42`: AssertionError=65, passed=27, NameError=6, DangerousCodeError=3, TimeoutError=2, AttributeError=1, TypeError=1, IndexError=1
- `exp3a_onpolicy_dpo_s42`: AssertionError=66, passed=24, NameError=5, TimeoutError=3, DangerousCodeError=3, IndexError=2, AttributeError=1, TypeError=1, KeyError=1
- `exp3b_grpo_filtered_s42`: AssertionError=67, passed=26, NameError=7, DangerousCodeError=2, IndexError=2, TimeoutError=1, TypeError=1
- `exp3b_grpo_random_s42`: AssertionError=68, passed=27, NameError=3, TimeoutError=2, IndexError=2, DangerousCodeError=2, TypeError=1, KeyError=1

> 口径说明：**含拒判** 把 `DangerousCodeError` / `TimeoutError` 计为答错（保守，与 `run_report.py` 的主表一致）；**仅可执行** 把这两类从分母剔除（用于判断代码风格漂移是否主导了差异）。两者并列而不是互相替代。
