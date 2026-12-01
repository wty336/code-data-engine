# Stage 3 各训练集与合成池 EvalPlus（题面 + 标准解）n-gram 重合只读审计报告

> 审计基准：`humaneval_plus` (164) + `mbpp_plus` (378) 的 `prompt` 与 `canonical_solution`（`LiveCodeBench` Holdout 未纳入扫描以保持 0 触碰隔离）；最小窗口 `10`-gram，并按最长连续重合词数 `max_shared_run` 分三档区分「短模板碰撞（10–14）」与「真实题解重合（15–24 / ≥25）」（只读扫描，不修改训练文件）。

| 数据集 / 实验臂 | 样本数 | 题面命中 | 标准解命中 | 总命中 (命中率) | 10–14 词 | 15–24 词 | ≥25 词 | 最长重合 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp1_dirty_8k` | 8000 | 40 | 200 | 236 (2.95%) | 161 | 75 | 0 | 24 |
| `exp1_prime_dirty_2k` | 2350 | 15 | 59 | 72 (3.06%) | 43 | 29 | 0 | 24 |
| `exp2a_clean_2k` | 2350 | 0 | 37 | 37 (1.57%) | 20 | 17 | 0 | 24 |
| `exp2b_mix_2k` | 2350 | 0 | 39 | 39 (1.66%) | 30 | 9 | 0 | 24 |
| `general_350_clean` | 350 | 0 | 0 | 0 (0.00%) | 0 | 0 | 0 | 0 |
| `verifiable_sft` | 1000 | 0 | 20 | 20 (2.00%) | 19 | 1 | 0 | 17 |
| `verifiable_rl_pool` | 1070 | 0 | 19 | 19 (1.78%) | 18 | 1 | 0 | 16 |

## `exp1_dirty_8k` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `evol_instruct_code_004799` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_005488` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_009269` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_010906` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_017496` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_011658` (raw_dirty_python) | run=`22` | prompt=`—` | solution=`HumanEval/55` | ngram=`n 2 return 1 a b 1 1 for _ in range 3 n 1 a b b a b return b`
- `evol_instruct_code_002072` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_002414` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_003926` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_004877` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`

## `exp1_prime_dirty_2k` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `evol_instruct_code_005488` (raw_dirty_python) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_002072` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_002414` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_003926` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_005092` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_005783` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_013075` (raw_dirty_python) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `code_alpaca_004484` (raw_dirty_python) | run=`17` | prompt=`—` | solution=`239` | ngram=`in range m 1 for i in range m 1 for j in range n 1 if`
- `evol_instruct_code_009173` (raw_dirty_python) | run=`17` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n if arr i arr j`
- `evol_instruct_code_011923` (raw_dirty_python) | run=`17` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n if arr i arr j`

## `exp2a_clean_2k` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `evol_instruct_code_009269` (real_clean) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_002910` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_010301` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_013619` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_013900` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `code_alpaca_006588` (real_clean) | run=`19` | prompt=`—` | solution=`296` | ngram=`for i in range len arr for j in range i 1 len arr if arr i arr j`
- `code_alpaca_012413` (real_clean) | run=`19` | prompt=`—` | solution=`296` | ngram=`for i in range len arr for j in range i 1 len arr if arr i arr j`
- `code_alpaca_017429` (real_clean) | run=`19` | prompt=`—` | solution=`296` | ngram=`for i in range len arr for j in range i 1 len arr if arr i arr j`
- `evol_instruct_code_004672` (real_clean) | run=`19` | prompt=`—` | solution=`296` | ngram=`for i in range len arr for j in range i 1 len arr if arr i arr j`
- `evol_instruct_code_003286` (real_clean) | run=`15` | prompt=`—` | solution=`3` | ngram=`for i in range 2 int math sqrt n 1 if n i 0 return`

## `exp2b_mix_2k` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `evol_instruct_code_009269` (real_clean) | run=`24` | prompt=`—` | solution=`605` | ngram=`num if num 1 return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_002910` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `evol_instruct_code_013619` (real_clean) | run=`20` | prompt=`—` | solution=`605` | ngram=`return false for i in range 2 int math sqrt num 1 if num i 0 return false return true`
- `code_alpaca_017429` (real_clean) | run=`19` | prompt=`—` | solution=`296` | ngram=`for i in range len arr for j in range i 1 len arr if arr i arr j`
- `synth_w2_01129` (verifiable_sft) | run=`17` | prompt=`—` | solution=`HumanEval/39` | ngram=`x pow a d n if x 1 or x n 1 continue for _ in range`
- `evol_instruct_code_004042` (real_clean) | run=`15` | prompt=`—` | solution=`3` | ngram=`for i in range 2 int math sqrt n 1 if n i 0 return`
- `evol_instruct_code_008336` (real_clean) | run=`15` | prompt=`—` | solution=`3` | ngram=`for i in range 2 int math sqrt n 1 if n i 0 return`
- `evol_instruct_code_009224` (real_clean) | run=`15` | prompt=`—` | solution=`3` | ngram=`for i in range 2 int math sqrt n 1 if n i 0 return`
- `evol_instruct_code_018413` (real_clean) | run=`15` | prompt=`—` | solution=`3` | ngram=`for i in range 2 int math sqrt n 1 if n i 0 return`
- `evol_instruct_code_000147` (real_clean) | run=`14` | prompt=`—` | solution=`605` | ngram=`for i in range 2 int math sqrt num 1 if num i 0`

## `verifiable_sft` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `synth_w2_01129` (—) | run=`17` | prompt=`—` | solution=`HumanEval/39` | ngram=`x pow a d n if x 1 or x n 1 continue for _ in range`
- `synth_01095` (—) | run=`13` | prompt=`—` | solution=`247` | ngram=`dp 0 n for _ in range n for i in range n`
- `synth_w2_01695` (—) | run=`13` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n if`
- `synth_01743` (—) | run=`12` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n`
- `synth_02554` (—) | run=`12` | prompt=`—` | solution=`592` | ngram=`1 for i in range 1 n 1 for j in range`
- `synth_w2_00291` (—) | run=`12` | prompt=`—` | solution=`247` | ngram=`0 n for _ in range n for i in range n`
- `synth_w2_01746` (—) | run=`12` | prompt=`—` | solution=`247` | ngram=`0 n for _ in range n for i in range n`
- `synth_w2_01762` (—) | run=`12` | prompt=`—` | solution=`721` | ngram=`0 for _ in range n 1 for _ in range n`
- `synth_w2_00319` (—) | run=`11` | prompt=`—` | solution=`306` | ngram=`0 for _ in range n for _ in range n`
- `synth_w2_01048` (—) | run=`11` | prompt=`—` | solution=`306` | ngram=`for _ in range n for i in range n if`

## `verifiable_rl_pool` 命中样例（最多展示前 10 条，按最长连续重合词数降序）

- `synth_w2_01453` (—) | run=`16` | prompt=`—` | solution=`HumanEval/39` | ngram=`n if x 1 or x n 1 continue for _ in range r 1 x`
- `synth_02944` (—) | run=`14` | prompt=`—` | solution=`247` | ngram=`n for _ in range n for i in range n 1 1 1`
- `synth_w2_01577` (—) | run=`14` | prompt=`—` | solution=`239` | ngram=`n 1 for _ in range m 1 for i in range m 1`
- `synth_02416` (—) | run=`13` | prompt=`—` | solution=`247` | ngram=`dp 0 n for _ in range n for i in range n`
- `synth_w2_00382` (—) | run=`13` | prompt=`—` | solution=`247` | ngram=`for _ in range n for i in range n 1 1 1`
- `synth_w2_00854` (—) | run=`13` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n if`
- `synth_01326` (—) | run=`12` | prompt=`—` | solution=`247` | ngram=`dp i j max dp i 1 j dp i j 1`
- `synth_w2_00283` (—) | run=`12` | prompt=`—` | solution=`247` | ngram=`0 n for _ in range n for i in range n`
- `synth_w2_00307` (—) | run=`12` | prompt=`—` | solution=`564` | ngram=`for i in range n for j in range i 1 n`
- `synth_w2_00855` (—) | run=`12` | prompt=`—` | solution=`306` | ngram=`0 for _ in range n for _ in range n for`
