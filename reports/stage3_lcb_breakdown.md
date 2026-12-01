# LiveCodeBench Holdout 逐臂拒判分解

> 目的：脏数据微调会把代码风格推向 stdin/文件 IO 脚本，判题沙箱会以 `DangerousCodeError` 拒判。把拒判计入答错，会把「我们拒绝执行」误读成「能力下降」。下表同时给出两种口径。

| 实验臂 | 题数 | 通过 | 含拒判 pass@1 | 拒判数 | 仅可执行 pass@1 | 响应长度中位数 |
| :--- | ---: | ---: | :--- | ---: | :--- | ---: |
| Exp 0 (Base Anchor) | 106 | 27 | 25.47% [18.14%, 34.52%] | 5 | 26.73% [19.07%, 36.10%] | 533 |
| Exp 1 (8K Dirty, s42) | 106 | 14 | 13.21% [8.03%, 20.96%] | 49 | 24.56% [15.23%, 37.10%] | 7156 |

## 各臂错误类型明细

- `exp0_base`: AssertionError=72, passed=27, TimeoutError=4, UnboundLocalError=1, DangerousCodeError=1, TypeError=1
- `exp1_dirty_8k_s42`: DangerousCodeError=47, AssertionError=33, passed=14, NameError=5, TimeoutError=2, IndexError=2, KeyError=2, TypeError=1

> 口径说明：**含拒判** 把 `DangerousCodeError` / `TimeoutError` 计为答错（保守，与 `run_report.py` 的主表一致）；**仅可执行** 把这两类从分母剔除（用于判断代码风格漂移是否主导了差异）。两者并列而不是互相替代。
