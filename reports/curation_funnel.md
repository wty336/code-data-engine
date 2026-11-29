# Stage 1 数据清洗漏斗与误杀审计报告

> 注：Step 1 粗筛后深拷贝快照出 `27258` 条纯 Python 原始脏池（`raw_python_dirty_pool.parquet`），专供 `Exp 1 / Exp 1'` 无语言混杂抽样。

| 阶段算子 | 输入条数 | 保留条数 | 淘汰条数 | 淘汰率 |
| :--- | ---: | ---: | ---: | ---: |
| `1_python_code_extraction` | 60000 | 27258 | 32742 | 54.57% |
| `2_ast_syntax_valid` | 27258 | 26071 | 1187 | 4.35% |
| `3_stub_and_refusal_filter` | 26071 | 25604 | 467 | 1.79% |
| `4_qwen_token_length_filter` | 25604 | 24894 | 710 | 2.77% |
| `5_completeness_and_repetition_filter` | 24894 | 24497 | 397 | 1.59% |
| `6_pii_and_secret_redaction` | 24497 | 24497 | 0 | 0.00% |

## 运行耗时与内存记录
| 阶段 | 耗时 (s) | Python 峰值堆内存 (MB) |
| :--- | ---: | ---: |
| `1_load_sources` | 79.233 | 696.26 |
| `2_cleaning_funnel` | 96.241 | 205.01 |
| `3_three_stage_dedup` | 2375.492 | 457.17 |
| `4_distill_classifier` | 1748.161 | 152.43 |
| `5_evalplus_decontam` | 30.189 | 55.4 |

## 淘汰样本抽样（供人工核验 20 条误杀率）

- **#1 [1_python_code_extraction]** `evol_instruct_code_013662` (evol_instruct_code): Write an SQL statement to get the top 10 most expensive movies from an inventory table, where each movie must have at least 3 copies available in stock. Additionally, exclude any movies that were rele
- **#2 [1_python_code_extraction]** `code_alpaca_005290` (code_alpaca): Calculate the sum of the squares of the given number array.  Input: [2, 3, 4]
- **#3 [1_python_code_extraction]** `code_alpaca_001224` (code_alpaca): Write a SQL query to retrieve the mean age of all customers.
- **#4 [1_python_code_extraction]** `magicoder_oss_000204` (magicoder_oss): You are tasked with implementing a function that processes a menu structure and returns a flattened list of menu items with their respective paths. The menu structure is represented as an array of obj
- **#5 [1_python_code_extraction]** `code_alpaca_012913` (code_alpaca): Write a SQL query to find the titles of movies released between the years 2000 and 2010.
- **#6 [1_python_code_extraction]** `code_alpaca_011498` (code_alpaca): Given an array of integers, find the longest subarray with total sum less than the given sum.  Input: arr = [1, -2, 2, 4, 3], sum = 3
- **#7 [1_python_code_extraction]** `code_alpaca_010474` (code_alpaca): Write a query in SQL to list the products from a given supplier.
- **#8 [1_python_code_extraction]** `code_alpaca_006610` (code_alpaca): Provide a list of all the functionality available to a React Native application.
- **#9 [1_python_code_extraction]** `evol_instruct_code_019827` (evol_instruct_code): Generate a JavaScript function that takes in an array of integers and returns an array of strings. Exclude any numbers divisible by 3 and ensure that the resulting array is sorted in ascending order. 
- **#10 [1_python_code_extraction]** `code_alpaca_004862` (code_alpaca): Develop a regular expression to detect a valid e-mail address
- **#11 [2_ast_syntax_valid]** `magicoder_oss_012646` (magicoder_oss): You are working on a software system that manages assessment authoring. In this system, there is a class `AssessmentPartFormRecord` that represents a record for an `AssessmentPartForm`. This class inh
- **#12 [2_ast_syntax_valid]** `code_alpaca_009134` (code_alpaca): Create a Ruby method to sum all numbers from 1 to the given number n.
- **#13 [2_ast_syntax_valid]** `evol_instruct_code_016525` (evol_instruct_code): Write a function to parse a string and return a set of unique words. The string may contain punctuation marks, special characters, and numbers. Additionally, the function should handle cases where the
- **#14 [2_ast_syntax_valid]** `code_alpaca_003525` (code_alpaca): Create a function that outputs the minimum and maximum ofa list of numbers.  Input: list = [1, 3, 7, -2, 4]
- **#15 [2_ast_syntax_valid]** `code_alpaca_003236` (code_alpaca): Write a function in Ruby which takes an array of numbers as input and return the smallest number in that array.  Input: numbers = [14, 25, 120, 66, 5]
- **#16 [2_ast_syntax_valid]** `code_alpaca_009964` (code_alpaca): Construct a python method to get the nth Fibonacci number.
- **#17 [2_ast_syntax_valid]** `evol_instruct_code_002648` (evol_instruct_code): Given an array of positive integers, find the length of the longest strictly increasing subsequence that is also a palindrome. A strictly increasing subsequence is a sequence of numbers where each num
- **#18 [2_ast_syntax_valid]** `evol_instruct_code_003801` (evol_instruct_code): Edit the following for loop to add a counter that tracks the number of iterations of the loop. Additionally, modify the loop to only print the prime numbers. Prime numbers are numbers that are greater
- **#19 [2_ast_syntax_valid]** `magicoder_oss_004854` (magicoder_oss): You are tasked with implementing a program that processes a list of integers based on a specific set of rules. The program should take input from the user to populate the list and then perform the fol
- **#20 [2_ast_syntax_valid]** `code_alpaca_002561` (code_alpaca): Create a class in Ruby that prints a message when instantiated.
