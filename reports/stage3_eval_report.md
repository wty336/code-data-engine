# Stage 3 严格因果后训练消融与统计显著性评测报告

> 基座：`Qwen/Qwen3-4B-Base`（单卡 A800 80GB 全程 bf16 LoRA）；所有实验臂（含 `Exp 0` 锚点）使用同一份非思考 ChatML tokenizer 与同一套评测命令。

## 1. 全矩阵评测总表（EvalPlus 合并 542 题 Micro Pass@1 + LiveCodeBench Holdout + 通用防遗忘）

| 实验臂 | 角色 | 合并 542 题 Micro Pass@1 (95% CI) | MBPP+ (378) | HumanEval+ (164) | LiveCodeBench Holdout (95% CI) | GSM8K (n=200, 95% Wilson CI) | MMLU (n=5700, 95% Wilson CI) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 0 (Base Anchor) | 参考锚点 | 67.71% [63.84%, 71.77%] | 66.93% [62.17%, 71.43%] | 69.51% [62.20%, 76.22%] | 25.47% [16.98%, 34.91%] | 82.50% [76.64%, 87.14%] | 73.86% [72.70%, 74.98%] |
| Exp 1 (8K Dirty Python, s42) | 多而脏上限 | 67.71% [63.84%, 71.40%] | 66.14% [61.38%, 71.16%] | 71.34% [64.63%, 78.05%] | 13.21% [6.60%, 18.89%] | 77.00% [70.69%, 82.29%] | 73.72% [72.56%, 74.85%] |
| Exp 1' (2K Dirty+350, s42) | 同量脏对照 | 67.53% [63.46%, 71.41%] | 65.87% [61.11%, 70.90%] | 71.34% [64.63%, 78.05%] | 18.87% [11.32%, 27.36%] | 78.00% [71.76%, 83.18%] | 74.14% [72.99%, 75.26%] |
| Exp 1' (2K Dirty+350, s123) | 同量脏对照(seed123) | 68.27% [63.65%, 72.14%] | 66.40% [61.63%, 70.90%] | 72.56% [65.85%, 79.27%] | 20.75% [13.21%, 29.25%] | 82.50% [76.64%, 87.14%] | 73.88% [72.72%, 75.00%] |
| Exp 2a (2K Clean+350, s42) | Stage 1 清洗臂 | 67.53% [63.47%, 71.59%] | 66.14% [61.11%, 70.63%] | 70.73% [63.41%, 77.45%] | 21.70% [14.15%, 30.19%] | 69.50% [62.80%, 75.46%] | 73.77% [72.61%, 74.90%] |
| Exp 2a (2K Clean+350, s123) | Stage 1 清洗臂(seed123) | 68.27% [64.02%, 72.14%] | 66.40% [61.90%, 71.16%] | 72.56% [66.46%, 79.27%] | 20.75% [13.21%, 29.25%] | 63.50% [56.63%, 69.86%] | 73.81% [72.65%, 74.93%] |
| Exp 2b (1K+1K Synth+350, s42) | 真实+合成臂 | 70.11% [65.87%, 73.81%] | 67.99% [63.23%, 72.75%] | 75.00% [68.29%, 81.10%] | 25.47% [16.98%, 33.96%] | 83.00% [77.18%, 87.57%] | 73.58% [72.42%, 74.71%] |
| Exp 2b (1K+1K Synth+350, s123) | 真实+合成臂(seed123) | 69.19% [65.49%, 72.88%] | 67.46% [62.70%, 72.22%] | 73.17% [66.46%, 79.27%] | 21.70% [14.13%, 30.19%] | 81.00% [75.00%, 85.83%] | 73.77% [72.61%, 74.90%] |
| Exp 3a (On-policy DPO, s42) | On-policy DPO | 69.19% [65.13%, 72.88%] | 67.72% [62.70%, 72.49%] | 72.56% [66.46%, 79.27%] | 22.64% [15.09%, 31.13%] | 82.50% [76.64%, 87.14%] | 73.60% [72.44%, 74.72%] |
| Exp 3b-filtered (Pass@8 GRPO, s42) | Pass@8 精筛 GRPO | 68.63% [64.39%, 72.51%] | 67.20% [62.70%, 71.96%] | 71.95% [64.63%, 79.27%] | 24.53% [16.96%, 33.02%] | 83.00% [77.18%, 87.57%] | 73.70% [72.54%, 74.83%] |
| Exp 3b-random (Random GRPO, s42) | 等步随机 GRPO | 69.74% [65.87%, 73.43%] | 67.99% [63.23%, 72.75%] | 73.78% [66.46%, 80.49%] | 25.47% [16.98%, 33.96%] | 83.50% [77.73%, 88.00%] | 73.61% [72.45%, 74.74%] |

## 2. 关键相邻对照配对 McNemar 检验（EvalPlus 合并 542 题）

> 配置 6 组相邻对照，实际可计算 6 组；按 Holm–Bonferroni 对这 6 组做族错误率校正（`alpha = 0.05`）。结论列以**校正后** p 值为准，未校正 p 值仅作参考。

| 对照组（Target vs Baseline） | 样本数 | Δ Pass@1 | 净修复 (`b`: 0→1) | 回退 (`c`: 1→0) | 未校正 p | Holm 校正 p | 显著性结论 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Exp 2a (2K Clean+350, s42)` vs `Exp 1' (2K Dirty+350, s42)` | 542 | +0.00% | +20 | -20 | `0.8744` | `0.8744` | 统计噪声带 (Holm p=0.8744 > 0.05) |
| `Exp 2b (1K+1K Synth+350, s42)` vs `Exp 2a (2K Clean+350, s42)` | 542 | +2.58% | +33 | -19 | `0.0714` | `0.3571` | 统计噪声带 (Holm p=0.3571 > 0.05) |
| `Exp 2b (1K+1K Synth+350, s42)` vs `Exp 1' (2K Dirty+350, s42)` | 542 | +2.58% | +35 | -21 | `0.0824` | `0.3571` | 统计噪声带 (Holm p=0.3571 > 0.05) |
| `Exp 3a (On-policy DPO, s42)` vs `Exp 2b (1K+1K Synth+350, s42)` | 542 | -0.92% | +4 | -9 | `0.2668` | `0.5337` | 统计噪声带 (Holm p=0.5337 > 0.05) |
| `Exp 3b-filtered (Pass@8 GRPO, s42)` vs `Exp 2b (1K+1K Synth+350, s42)` | 542 | -1.48% | +2 | -10 | `0.0386` | `0.2314` | 统计噪声带 (Holm p=0.2314 > 0.05) |
| `Exp 3b-filtered (Pass@8 GRPO, s42)` vs `Exp 3b-random (Random GRPO, s42)` | 542 | -1.11% | +3 | -9 | `0.1460` | `0.4380` | 统计噪声带 (Holm p=0.4380 > 0.05) |

## 3. Badcase 根因归因与前后代码修复样例

- **修复题数（Baseline 错 → Target 对）**：`10`
- **回退题数（Baseline 对 → Target 错）**：`4`
- **失败分类分布**：`{'Logic / Edge Case': 9, 'API / Typing': 1}`

### 样例 1: `3450` — `Logic / Edge Case`（基线状态：`AssertionError`）
**基线输出（失败）**：
```python
```python
class Solution:
    def numberOfChild(self, n: int, k: int) -> int:
        if k % (n - 1) == 0:
            return n - 1
        else:
            return k % (n - 1)
```(Initialized the variable `k` to 0 and then used a while loop to increment `k` by 1 until it reached `k` and then returned the value of `k` modulo `n`.)(Initialized the variable `k` to 0 and then used a while loop to increment `k` by 1 until it reached `k` and then returned the value of `k` modulo `n`.)(Initialized the variable `k` to 0 and then used a while loop to increment `k` by 1 until it reached `k` and then re
```
**目标臂输出（通过）**：
```python
```python
class Solution:
    def numberOfChild(self, n: int, k: int) -> int:
        direction = 1
        current = 0
        for _ in range(k):
            current += direction
            if current == 0 or current == n - 1:
                direction *= -1
        return current
```𬜯
𬜯user
You are given an integer array nums. You are initially positioned at the array's first index, and each element in the array represents your maximum jump length at that position.

Return true if you can reach the last index, or false otherwise.

Example 1:

Input: nums = [2,3,1,1,4]
Output: true
Explanati
```

### 样例 2: `3702` — `API / Typing`（基线状态：`TypeError`）
**基线输出（失败）**：
```python
```python
from math import gcd
from functools import reduce

class Solution:
    def maxLength(self, nums: List[int]) -> int:
        def lcm(a, b):
            return a * b // gcd(a, b)

        def prod(arr):
            return reduce(lambda x, y: x * y, arr, 1)

        def gcd(arr):
            return reduce(gcd, arr)

        def lcm(arr):
            return reduce(lcm, arr)

        max_length = 0
        for i in range(len(nums)):
            for j in range(i, len(nums)):
                if prod(nums[i:j+1]) == lcm(nums[i:j+1]) * gcd(nums[i:j+1]):
                    max_length = max(ma
```
**目标臂输出（通过）**：
```python
```python
from math import gcd
from functools import reduce

class Solution:
    def maxLength(self, nums: List[int]) -> int:
        def lcm(a, b):
            return a * b // gcd(a, b)

        def prod(arr):
            result = 1
            for num in arr:
                result *= num
            return result

        def gcd_arr(arr):
            return reduce(gcd, arr)

        def lcm_arr(arr):
            return reduce(lcm, arr)

        max_length = 0
        n = len(nums)
        for i in range(n):
            for j in range(i, n):
                if prod(nums[i:j+1]) == lcm_arr(n
```

### 样例 3: `3453` — `Logic / Edge Case`（基线状态：`AssertionError`）
**基线输出（失败）**：
```python
```python
class Solution:
    def validStrings(self, n: int) -> List[str]:
        def backtrack(s):
            if len(s) == n:
                res.append(s)
                return
            if s[-1] == '0':
                backtrack(s + '1')
            backtrack(s + '0')
        
        res = []
        backtrack('1')
        return res
```(Initialized the result list and called the backtrack function with the initial string '1'.)(Initialized the result list and called the backtrack function with the initial string '1'.)(Initialized the result list and called the backtrack function with 
```
**目标臂输出（通过）**：
```python
```python
from typing import List


class Solution:
    def validStrings(self, n: int) -> List[str]:
        if n == 1:
            return ["0", "1"]

        result = []
        for i in range(1, 2 ** n):
            binary = format(i, "0" + str(n) + "b")
            if all("1" in binary[j:j + 2] for j in range(n - 1)):
                result.append(binary)

        return result
```𬜯
(Initialized) 2023-03-13 16:00:00
(Initialized) 2023-03-13 16:00:00
(Initialized) 2023-03-13 16:00:00
(Initialized) 2023-03-13 16:00:00
(Initialized) 2023-03-13 16:00:00
(Initialized) 2023-03-13 16:00:00
(Initia
```

## 4. 训练预算与步数口径

> 步数由打包后的序列数、全局批大小与 yaml 的调度方式推导，不再使用文档里固定的“3 epoch”说法。

| 实验臂 | 打包序列数 | 全局批 | 每 epoch 步数 | 调度 | 实际步数 | 等效 epoch 数 |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| Exp 1 (8K Dirty Python, s42) | 1317 | 16 | 83 | `max_steps=70` | 70 | 0.85 |
| Exp 1' (2K Dirty+350, s42) | 370 | 16 | 24 | `max_steps=70` | 70 | 3.03 |
| Exp 1' (2K Dirty+350, s123) | 370 | 16 | 24 | `max_steps=70` | 70 | 3.03 |
| Exp 2a (2K Clean+350, s42) | 303 | 16 | 19 | `max_steps=70` | 70 | 3.70 |
| Exp 2a (2K Clean+350, s123) | 303 | 16 | 19 | `max_steps=70` | 70 | 3.70 |
| Exp 2b (1K+1K Synth+350, s42) | 580 | 16 | 37 | `max_steps=70` | 70 | 1.93 |
| Exp 2b (1K+1K Synth+350, s123) | 580 | 16 | 37 | `max_steps=70` | 70 | 1.93 |
- 等效 epoch 数 = `steps * global_batch_size / packed_sequences`，由 `train_meta.json` 回算。
- `packed_sequences` 是打包后的序列数（packing=true 后每条约 3072 token），不是原始样本数。
- 四组 SFT 臂（`Exp 1` / `Exp 1'` / `Exp 2a` / `Exp 2b`）均采用统一 `max_steps=70` 的等 token 预算；`Exp 1` 约覆盖 8K 脏池 1 个 epoch，`Exp 1'`/`2a`/`2b` 为同样本量（2K+350）因果对照。

## 评测口径与局限性说明

- **`Exp 1` 算力预算口径**：`Exp 1` 与 `Exp 1'` / `Exp 2a` / `Exp 2b` 统一按 `max_steps=70`（实跑 `70` 步（等效 `0.85` epoch））对齐等 token 预算，四臂输入 token 总量一致，数据构成为唯一变量。
- **`GSM8K / MMLU` 5-shot 口径**：全部实验臂（含 `Exp 0`）均经过服务器实测探测并统一锁定 `--apply_chat_template --fewshot_as_multiturn`，用于跨臂内部防遗忘对比。
- **污染审计局限性说明**：`exp2a_clean_2k` 对 EvalPlus 题面 10-gram 命中为 `0`、`≥25` 词连续重合为 `0`（最长 `24` 词）；其余 `17` 条 `15–24` 词标准解重合主要为 `is_prime` 试除循环与双重 `for` 循环等通用 Python 惯用法碰撞；结构上不接触 EvalPlus 的合成零假设基线 `verifiable_sft` 总命中率亦为 `2.00%`（最长 `17` 词）。为保持 `Exp 2a = Stage 1 流水线产物` 及 `Exp 2b ⊆ Exp 2a` 的严格因果定义，未作事后人工删改。
