# Stage 3 全臂 EvalPlus（题面 + 标准解）只读污染审计报告

> 审计基准：`HumanEval+` (164) + `MBPP+` (378) 的 `prompt` 与 `canonical_solution`；方法：10-gram 精确匹配（只读扫描，不修改训练文件）。

| 数据集 / 实验臂 | 样本数 | 题面 10-gram 命中 | 标准解 10-gram 命中 | 合并去重总命中 | 命中率 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `exp1_dirty_8k` | 8000 | 40 | 200 | 236 | 2.95% |
| `exp1_prime_dirty_2k` | 2350 | 15 | 59 | 72 | 3.06% |
| `exp2a_clean_2k` | 2350 | 0 | 37 | 37 | 1.57% |
| `exp2b_mix_2k` | 2350 | 0 | 39 | 39 | 1.66% |
| `verifiable_rl_pool` | 1070 | 0 | 19 | 19 | 1.78% |

## `exp1_dirty_8k` 命中样例（最多展示前 10 条）

- `code_alpaca_006900` (raw_dirty_python) -> prompt=`—`, solution=`HumanEval/18`
- `evol_instruct_code_014152` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `evol_instruct_code_005783` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `evol_instruct_code_015010` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `evol_instruct_code_004877` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `evol_instruct_code_006979` (raw_dirty_python) -> prompt=`—`, solution=`733`
- `magicoder_oss_008397` (raw_dirty_python) -> prompt=`HumanEval/20`, solution=`306`
- `evol_instruct_code_014178` (raw_dirty_python) -> prompt=`HumanEval/90`, solution=`—`
- `code_alpaca_012236` (raw_dirty_python) -> prompt=`—`, solution=`721`
- `evol_instruct_code_007689` (raw_dirty_python) -> prompt=`—`, solution=`67`

## `exp1_prime_dirty_2k` 命中样例（最多展示前 10 条）

- `evol_instruct_code_000494` (raw_dirty_python) -> prompt=`—`, solution=`HumanEval/129`
- `evol_instruct_code_005783` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `code_alpaca_019282` (raw_dirty_python) -> prompt=`—`, solution=`245`
- `evol_instruct_code_005488` (raw_dirty_python) -> prompt=`—`, solution=`605`
- `magicoder_oss_012291` (raw_dirty_python) -> prompt=`HumanEval/20`, solution=`—`
- `evol_instruct_code_004356` (raw_dirty_python) -> prompt=`—`, solution=`296`
- `evol_instruct_code_012967` (raw_dirty_python) -> prompt=`—`, solution=`564`
- `magicoder_oss_008397` (raw_dirty_python) -> prompt=`HumanEval/20`, solution=`306`
- `evol_instruct_code_007737` (raw_dirty_python) -> prompt=`—`, solution=`67`
- `evol_instruct_code_005444` (raw_dirty_python) -> prompt=`—`, solution=`605`

## `exp2a_clean_2k` 命中样例（最多展示前 10 条）

- `evol_instruct_code_009269` (real_clean) -> prompt=`—`, solution=`605`
- `code_alpaca_001728` (real_clean) -> prompt=`—`, solution=`HumanEval/109`
- `evol_instruct_code_003217` (real_clean) -> prompt=`—`, solution=`605`
- `evol_instruct_code_018413` (real_clean) -> prompt=`—`, solution=`605`
- `magicoder_oss_003059` (real_clean) -> prompt=`—`, solution=`564`
- `code_alpaca_000100` (real_clean) -> prompt=`—`, solution=`296`
- `code_alpaca_009943` (real_clean) -> prompt=`—`, solution=`HumanEval/132`
- `evol_instruct_code_004672` (real_clean) -> prompt=`—`, solution=`296`
- `evol_instruct_code_012871` (real_clean) -> prompt=`—`, solution=`245`
- `evol_instruct_code_004973` (real_clean) -> prompt=`—`, solution=`605`

## `exp2b_mix_2k` 命中样例（最多展示前 10 条）

- `evol_instruct_code_009269` (real_clean) -> prompt=`—`, solution=`605`
- `synth_w2_01048` (verifiable_sft) -> prompt=`—`, solution=`306`
- `code_alpaca_013231` (real_clean) -> prompt=`—`, solution=`605`
- `synth_w2_01780` (verifiable_sft) -> prompt=`—`, solution=`9`
- `synth_02835` (verifiable_sft) -> prompt=`—`, solution=`592`
- `synth_02565` (verifiable_sft) -> prompt=`—`, solution=`HumanEval/124`
- `synth_w2_01129` (verifiable_sft) -> prompt=`—`, solution=`HumanEval/39`
- `synth_w2_01762` (verifiable_sft) -> prompt=`—`, solution=`721`
- `evol_instruct_code_018413` (real_clean) -> prompt=`—`, solution=`605`
- `code_alpaca_017429` (real_clean) -> prompt=`—`, solution=`245`

## `verifiable_rl_pool` 命中样例（最多展示前 10 条）

- `synth_w2_00306` () -> prompt=`—`, solution=`9`
- `synth_01360` () -> prompt=`—`, solution=`HumanEval/129`
- `synth_w2_01634` () -> prompt=`—`, solution=`247`
- `synth_w2_01577` () -> prompt=`—`, solution=`239`
- `synth_02416` () -> prompt=`—`, solution=`247`
- `synth_02955` () -> prompt=`—`, solution=`247`
- `synth_w2_00382` () -> prompt=`—`, solution=`247`
- `synth_w2_01955` () -> prompt=`—`, solution=`592`
- `synth_w2_01574` () -> prompt=`—`, solution=`HumanEval/129`
- `synth_w2_01453` () -> prompt=`—`, solution=`HumanEval/39`
