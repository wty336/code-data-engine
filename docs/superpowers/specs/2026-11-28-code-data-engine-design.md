# Code-Data-Engine：Python 代码语料治理、可验证合成与 EvalPlus 闭环引擎 — 架构设计规范

> **日期**：2026-11-28（Rev 3 — 已纳入纯 Python 脏池因果隔离、SFT/RL 题库物理切分、盲写解耦+锁死单测自愈、LiveCodeBench Functional 协议对齐、单卡 A800 全程 bf16 与通用防遗忘去污规范）  
> **目标岗位**：大模型数据算法 / 后训练数据 / RLVR 数据工程实习生  
> **运行约束**：本地 Windows CPU（新建独立 Python 3.10/3.11 conda 环境 `cde-data`）完成 Stage 1/2 数据治理与合成；云端单卡 **A800（80GB，Linux Python 3.10+ 独立训练环境，全程统一 bf16）** 按小时租用完成 Stage 3 闭环微调与评测；总预算控制 ≤ ¥300（预计 ¥140~215），周期 2~3 周。

---

## 1. 项目定位与成功验收标准

### 1.1 项目核心目标
构建一个独立的、可直接开源展示的端到端大模型代码数据工程系统 **`code-data-engine`**，将**预训练/中训练级别的数据治理工程（清洗漏斗、结构化 MinHash/语义三级去重、无泄漏质量分类器蒸馏、双模去污与阈值敏感性分析）**、**现代可验证数据合成引擎（Simula 分类树 + X-Coder 三元组 + AST 反作弊 + 隔离沙盒报错自愈 + CuratorKIT Fail-Closed 门控）**与**严格控制变量的下游闭环消融（SFT + On-policy DPO + Pass@k 筛题 GRPO）**完整串联，用统计严谨的实验证明数据质量工程对代码能力（`EvalPlus` + 未触碰 Holdout `LiveCodeBench`）与通用防遗忘能力的真实收益。

### 1.2 量化成功验收标准（Definition of Done）
1. **工程可靠性与 CI**：全仓库模块化分层，配 MIT `LICENSE` 与 GitHub Actions CI（`.github/workflows/ci.yml` 自动跑离线 `pytest`，全套耗时 `< 5s`）；任何长耗时 API 步骤支持 `id`/`slot_id` 级断点续传与预算熔断；数据加载支持本地缓存优先、重试与离线 Fixture 兜底。
2. **Stage 1 审计闭环**：流式扫描 ~140,000 条多源原始代码指令语料，经第 1 道语言筛选快照出 **~35,000~50,000 条纯 Python 原始脏池（`raw_python_dirty_pool.parquet`）** 专供 `Exp 1 / Exp 1'` 无语言混杂抽样；输出完整清洗漏斗表、20 条人工误杀/淘汰审计、2,000 条分层抽样教师打分蒸馏的**无 in-sample 泄漏**轻量分类器（5 折 CV Spearman/MAE/F1，真实数据合理预期 Spearman `0.45~0.65`）、对 `HumanEval+` (164) 与 `MBPP+` (378) 的 0 泄露双模去污报告及**阈值敏感性扫描表**；记录每步 Runtime/内存与硬性最低产出量断言（`≥ 4,000` 条）。
3. **Stage 2 合成闭环**：先跑 **100 槽位 Pilot** 实测真实漏斗留存率并反推全量槽位数（目标总产出 `≥ 2,200` 条，预计 `4,500~5,500` 槽位，含 `300` 条 Naive Prompt 对照组，`easy: 10% / medium: 45% / hard: 45%`）；采用**盲写解耦（Call 1 生成题面+单测，Call 2 仅看题面盲写参考解）+ 物理锁死单测自愈**彻底杜绝自洽幻觉与改卷作弊；最终满足硬产出断言（`≥ 2,000` 条）并**严格互不相交切分**为 `1,000` 条 `verifiable_sft.jsonl` + `1,200+` 条 `verifiable_rl_pool.jsonl`。
4. **Stage 3 严格因果消融闭环**：在同一基座 **`Qwen/Qwen3-4B-Base`** 上全程使用**单卡 A800 (80GB) bf16 LoRA** 并通过 Token 级 Sanity Check（显式校验 ChatML 模板注入与 `<|im_end|>` EOS Loss），以 `Exp 0` 为参考锚点，以 **`Exp 1'` (2K 脏 Python)** 为因果起点，统一 SFT 主对照体量为 **2,000 代码 + 350 固定通用指令（源自 `tulu-3`/`ultrachat_200k` 纯非代码非数学英文子集并对 `GSM8K`/`MMLU` 做 10-gram 去污）**，跑通同 `max_steps` 对齐的 **`Exp 1` / `Exp 1'` / `Exp 2a` (2K 精真实) / `Exp 2b` (1K 精真实 + 1K 合成) / `Exp 3a` (On-policy DPO) / `Exp 3b` (Pass@k GRPO vs Random GRPO，纯二元执行奖励)**；主指标汇报 `MBPP+` (378) + `HumanEval+` (164) 合并 542 题 Pass@1（带 **Bootstrap 95% CI** 与 **配对 McNemar 检验 p-value**），核心 SFT 对照跑 **2 个 seed (`42, 123`)**，并加测未被去污流程触碰的独立 Holdout **`LiveCodeBench`（2024-06 后 Functional / LeetCode Easy+Medium 全部新题，约 100~150 题）** 与通用回归（`GSM8K`/`MMLU` 固定子集）。

---

## 2. 独立仓库架构与模块边界

项目建立在独立 Git 仓库 `e:\研究生\训练数据学习\code-data-engine\`（远端 `https://github.com/wty336/code-data-engine.git`）中，采用 **Core 零重依赖内核 + Optional 框架适配层** 分层设计：

```text
code-data-engine/
├── .github/workflows/ci.yml     # GitHub Actions CI：自动安装 .[dev] 并运行全套离线 pytest
├── LICENSE                      # MIT License
├── configs/
│   ├── curation.yaml            # Stage 1 数据源、规则阈值、256-perm MinHash、敏感性扫描与产出断言
│   ├── synthesis.yaml           # Stage 2 Pilot/全量槽位、API 并发、沙盒超时、门控与产出断言
│   └── experiments.yaml         # Stage 3 对照臂配比、固定 max_steps、多 seed 与 Holdout 配置
├── src/
│   ├── common/                  # 公共层：Schema、JSONL/Parquet IO、异步断点 LLM 客户端、Token 统计、Seed/Manifest/计时
│   ├── curation/                # Stage 1：容错多源加载、AST 清洗漏斗、结构化三级去重、无泄漏分类器、双模去污、报告
│   ├── synthesis/               # Stage 2：Simula 规划、X-Coder 合成、AST 反作弊、参数化隔离沙盒与自愈、低温门控
│   ├── formatting/              # Stage 3a：对照臂配比、ChatML 转换、Qwen3-Base Token 级 Loss Mask 体检器
│   ├── evaluation/              # Stage 3b：On-policy 采样与 Pass@8 分桶、Bootstrap CI/McNemar 检验、LiveCodeBench & Badcase 归因
│   └── adapters/                # [Optional Stretch] OpenDCAI/DataFlow OperatorABC/PipelineABC 薄适配层（不阻塞主链路）
├── scripts/                     # 标准化 CLI（run_curation.py / run_synthesis.py / run_format.py / run_onpolicy.py / run_report.py）
├── train_configs/               # 云端 A800 (80GB) 一键执行的 LLaMA-Factory (bf16 SFT/DPO) 与 TRL+vLLM (bf16 GRPO) 配置
├── tests/
│   ├── fixtures/                # 25~30 条精心构造的离线 JSONL 样例（覆盖断网 smoke test）
│   └── test_*.py                # 全套离线快速单元测试（< 5s）
├── data/                        # 运行期产物（.gitignore 忽略大文件）
├── reports/                     # 自动生成的 Markdown 量化报告（提交入库，供 GitHub/简历展示）
├── docs/superpowers/
│   ├── specs/                   # 本架构设计规范
│   └── plans/                   # Milestone 1~3 分阶段实施计划
├── pyproject.toml               # 依赖分层：default(CPU核) / [dev] / [gpu] / [dataflow(可选)]
└── README.md                    # 面试官导向主页（CI Badge + 架构图 + 因果消融表 + 复现命令）
```

### 模块接口契约
* `src/common`：提供无业务状态的基础原语（`CodeSample`、`SynthesisRecord`、`read_jsonl`/`append_jsonl`/`save_parquet`、`AsyncBatchLLMRunner`、`TokenCounter`、`StageTimer`、`write_manifest`）。
* `src/curation`：输入多源语料（或离线 Fixture）→ 输出 `raw_dirty_pool.parquet`、`raw_python_dirty_pool.parquet`、`real_clean_pool.parquet`、`embeddings.npz`（按 `sample.id` 显式索引）及 4 份 Stage 1 报告。不依赖训练框架或 `open-dataflow`。
* `src/synthesis`：输入 `synthesis.yaml` + `real_clean_pool.parquet` → 先支持 `--pilot 100` 实测留存率，再采用盲写解耦 + 物理锁死单测自愈全量产出严格互不相交的 `verifiable_sft.jsonl`（1,000 条）与 `verifiable_rl_pool.jsonl`（1,200+ 条），另附 `naive_baseline.jsonl` 及 `synthesis_ablation.md`。
* `src/formatting`：输入 Stage 1/2 产物 + 通用指令集 → 生成全部对照臂训练文件并通过 `sanity_check.py` 阻断式校验。
* `src/evaluation`：输入模型/LoRA 与评测题库 → 完成 On-policy K=8 采样、DPO/GRPO 数据构造、EvalPlus/LiveCodeBench/lm-eval 结果解析、Bootstrap 95% CI + McNemar 检验与 Badcase 归因。
* `src/adapters`（**Optional Stretch，Milestone 3 之后补齐**）：在不修改任何核心代码的前提下，为 `src/synthesis` 提供 `OpenDCAI/DataFlow` 薄适配器；若时间紧张可安全裁剪而不影响主链路完整性。

---

## 3. 统一数据 Schema 与存储规范

所有中间过程文件使用 **JSONL**（流式追加写、断点续传友好），阶段归档大表使用 **Parquet**，句向量以 **`dict[str, np.ndarray]`** 内存索引并持久化为 `.npz`（带 `ids` 数组），彻底消除按列表下标对齐的隐式耦合风险。

### 3.1 Stage 1 统一语料记录（`CodeSample`）
```json
{
  "id": "evol_000123",
  "source": "evol_instruct_code",
  "instruction": "Write a Python function ...",
  "response": "Here is the solution:\n```python\ndef ...\n```",
  "extracted_code": "def ...\n",
  "prompt_tokens": 68,
  "response_tokens": 194,
  "quality_score": 4.12,
  "meta": {
    "ast_valid": true,
    "quality_score_source": "oof",
    "decontam_max_sim": 0.41
  }
}
```

### 3.2 Stage 2 合成三元组记录（`SynthesisRecord`）
```json
{
  "slot_id": "synth_00042",
  "mode": "simula_xcoder",
  "taxonomy_path": "data_parsing/regex_structured/edge_cases",
  "mix_tag": "with_collections_counter",
  "difficulty": "hard",
  "problem_statement": "Implement `parse_log_windows(lines: list[str], ...)` ...",
  "entry_point": "parse_log_windows",
  "reference_response": "To group log lines into time windows...\n```python\ndef parse_log_windows(...): ...\n```",
  "reference_solution": "def parse_log_windows(...): ...",
  "unit_tests": "assert parse_log_windows([]) == {}\n...",
  "tests_locked": true,
  "ast_audit": {"passed": true, "assert_count": 7, "reasons": []},
  "sandbox_round0": {"passed": false, "error_type": "AssertionError", "stderr": "..."},
  "sandbox_round1": {"passed": true, "error_type": null, "stderr": ""},
  "quality_gate": {
    "passed": true,
    "scores": {"clarity": 5, "test_rigor": 4, "efficiency": 5, "style": 4},
    "reason": "..."
  }
}
```

---

## 4. Stage 1：上游代码语料治理引擎（`src/curation/`）

### 4.1 容错多源原始语料聚合与纯 Python 脏池隔离（`loader.py`）
从 Hugging Face 流式拉取（支持 `HF_ENDPOINT` 镜像）并抽样扫描约 **140,000 条**真实多源语料（保证后续粗筛出足够充裕的纯 Python 脏池）：
* `sahil2801/CodeAlpaca-20k`（~20K）
* `nickrosh/Evol-Instruct-Code-80k-v1`（~60K）
* `ise-uiuc/Magicoder-OSS-Instruct-75K`（~60K）
* **容错与离线兜底机制**：① 优先复用本地缓存 `data/curated/raw_dirty_pool.parquet`（`--force-reload` 才重拉）；② HF 流式拉取自带 `tenacity` 指数退避重试，单个源不可达时给出清晰降级告警；③ 支持 `--offline-fixture tests/fixtures/offline_code_samples.jsonl` 断网全链路冒烟运行。
* **防语言混杂的因果基线抽样**：先落盘全量多语言扫描池 `raw_dirty_pool.parquet`（用于漏斗表展示语言分布），经清洗漏斗第 1 步（Python 语言粗筛）后，立即深拷贝快照出未做任何 AST/空壳/长度/重复/PII/去重/分类器清洗的纯 Python 脏池 **`raw_python_dirty_pool.parquet`**（预计 ~35,000~50,000 条），并严格从该池按 `seed=42` 固定抽样 **`exp1_raw_dirty_8k.jsonl`**（8,000 条）与 **`exp1_prime_raw_dirty_2k.jsonl`**（2,000 条，供同量对照臂 `Exp 1'`），彻底隔离“语言过滤”与“数据质量治理”两类收益。

### 4.2 代码专用启发式与 AST 清洗漏斗（`cleaning_funnel.py`）
严格遵循**分领域防误杀原则**（摒弃网页符号占比/缩进/停用词规则），按序执行 6 道算子：
1. **Python 语言筛选与代码块抽取**：抽取 Markdown `python`/`py` 代码块或合法 Python 定义，过滤 JS/C++/Java/SQL/HTML/Bash。
2. **AST 语法完整性校验**：`ast.parse()` 淘汰截断或语法损坏样本。
3. **空壳与模板废话过滤**：拦截仅含 `pass`/`...`/`NotImplementedError`/`# TODO` 的占位实现与高频 AI 拒答废话。
4. **真实 Tokenizer 长度区间过滤**：使用 `Qwen/Qwen3-4B-Base` Tokenizer，过滤 `prompt_tokens < 10` 或 `response_tokens < 20` 或总长 `> 2048`。
5. **代码完整性与重复行过滤**：过滤行级 5-gram 重复率 `> 0.35` 及有效非注释代码行 `< 3`。
6. **PII 与硬编码密钥脱敏**：正则替换邮箱、IPv4、`sk-...`/`ghp_...`/`AKIA...` 为占位符并统计命中数。
* **误杀审计机制**：每道算子随机落盘 10 条被淘汰样本至 `dropped_audit_samples.jsonl`，供人工抽检 20 条分析误杀率。

### 4.3 三级渐进去重与阈值敏感性扫描（`dedup.py`）
1. **L1 精确去重**：规范化空白与大小写后的 SHA-256 精确去重。
2. **L2 变量名无关的结构化 MinHash + LSH（256 perm）**：使用 Python 内置 `tokenize` 将代码非关键字 `NAME` 统一归一化为占位符 `ID`（保留关键字、操作符与字面量类型），再拼合指令词级 5-shingle，在 **`num_perm=256`**（估计误差 ~±0.03）、`Jaccard ≥ 0.80` 下做 LSH 模糊去重，防止仅改变量名绕过去重。
3. **L3 语义去重与 Embedding 缓存**：使用 `BAAI/bge-small-en-v1.5` 带 `tqdm` 分批编码 `instruction` 并落盘 `embeddings.npz`（重跑直接命中缓存，节省 20~40 分钟 CPU 编码时间）；使用预分配矩阵无拷贝计算余弦相似度，按 `cos ≥ 0.90` 去重，同时在报告中输出 **`cos ∈ {0.85, 0.88, 0.90, 0.92, 0.95}` 阈值敏感性扫描表**与去重前后平均近邻距离变化。
4. **防顺序错位设计**：`DedupResult.embeddings` 强制为 `dict[str, np.ndarray]`（以 `sample.id` 为键），后续分类器与去污直接按 `sample.id` 取向量。

### 4.4 无 in-sample 泄漏的轻量质量分类器蒸馏（`quality_classifier.py`）
1. **按数据源分层抽样标注**：从去重后池中按 `sample.source` **分层按比例抽样 2,000 条**（`stratified_sample_by_source`），用 `AsyncBatchLLMRunner` 调 DeepSeek-Chat 按 4 维 Rubric 输出 `0~5` 分（API ~¥2~3）。
2. **双后端 5 折 CV 与无泄漏拼接打分**：
   * 特征：`bge-small-en-v1.5` 句向量（按 `sample.id` 提取）+ AST 复杂度/注释比/Token 长度特征；训练 `LightGBM`（小样本测试回退 `Ridge`，若安装 `fasttext` 可自动同台对比）。
   * **消除 in-sample 泄漏**：在 5 折交叉验证中汇报 **Spearman 相关系数、MAE 与二分类 F1**（注明：真实 0~5 离散标签上轻量模型合理预期 Spearman 为 **`0.45 ~ 0.65`**）；对全量样本打分时，**2,000 条已标注样本严格使用 5 折 OOF 预测值（`quality_score_source="oof"`），仅对未标注样本使用全量拟合模型预测值（`quality_score_source="full_fit"`）**，两段无偏拼接后再计算分位数截断。
3. **尾部去噪截断**：切除 `score < max(2.5, quantile_30%)` 的尾部低质噪声，保留中高分样本多样性。

### 4.5 EvalPlus 双模去污与敏感性标定（`decontamination.py`）
加载 `HumanEval+` (164) 与 `MBPP+` (378) 全量题面（**刻意不加载独立 Holdout `LiveCodeBench`**）：
1. **10-gram 精确重合检测**（倒排索引）；
2. **句向量语义去污**（`cos ≥ 0.85`，直接按 `sample.id` 复用 `embeddings` 字典避免重复编码）；
3. **阈值敏感性扫描**：零额外算力在 `decontamination_report.md` 输出 **`cos ∈ {0.75, 0.80, 0.85, 0.90}` 命中数量曲线 + Top-15 最高相似度边界样例人工核查表**。
4. **硬性产出量与耗时断言**：`run_curation.py` 记录每步耗时与峰值 RSS 内存，并在结束前执行 `--min-kept` 断言（默认 `≥ 4,000` 条，提供充裕冗余以支撑 `Exp 2a` 2,000 条与 `Exp 2b` 1,000 条独立抽样）。

---

## 5. Stage 2：可验证代码合成引擎（`src/synthesis/`）

### 5.1 异步高并发客户端与成本守护（`src/common/async_llm.py`）
复用 `AsyncBatchLLMRunner`：`asyncio.Semaphore(20)` + `tenacity` 指数退避 + `slot_id` 级追加写 JSONL 断点续传 + 人民币预算熔断上限（如 ¥90）。

### 5.2 Pilot 留存率标定 + Simula 分类树与难度规划（`taxonomy_planner.py`）
* **3 大类 × 27 细分叶子节点**（经典算法数据结构 9 类 / 边界密集型文本数据解析 9 类 / Python 标准库工程 9 类），40% 槽位引入跨分支 Mix。
* **难度向中高难倾斜**：为了避免 `Qwen3-4B` 在 `Exp 3` 采样时大量题 `8/8` 全对被浪费，难度配比设为 **`easy: 10% / medium: 45% / hard: 45%`**。
* **强制两阶段执行（Pilot → Full）与 SFT/RL 严格隔离切分**：
  1. **Pilot 门禁（100 槽位，~¥2）**：跑完完整“盲写解耦双阶段生成 → AST 反作弊 → 锁死单测沙盒/自愈 → 低温门控 → 去重去污”，实测真实端到端留存率 $r$；
  2. **动态标定全量槽位数**：按目标最终产出 `≥ 2,200` 条计算所需槽位数 $N = \lceil 2200 / r \rceil$（预计 `4,500 ~ 5,500` 槽位，API 费用约 ¥55~80）；同步生成 `300` 条 Naive Prompt Baseline 对照组量化多样性与首轮通过率差距；
  3. **SFT 与 RLVR 100% 物理隔离**：最终通过门控的高纯度样本按分层随机（`seed=42`）**严格互不相交切分**为 **`1,000` 条 `verifiable_sft.jsonl`**（专供 `Exp 2b`）与 **`1,200+` 条 `verifiable_rl_pool.jsonl`**（专供 `Exp 3a/3b`，SFT 阶段完全未见过，彻底杜绝 RL 背题）。

### 5.3 盲写解耦生成、AST 反作弊、锁死单测沙盒自愈与低温门控
* **盲写解耦双阶段生成（防范自洽幻觉 + 格式对齐）**：
  * **Call 1（题面与严格单测生成）**：依据 Simula 槽位生成 `(problem_statement, entry_point, unit_tests)`，要求单测覆盖正常路径与空值/边界/极端规模；
  * **Call 2（独立盲写参考解）**：**仅向模型提供 `problem_statement` 与 `entry_point`（完全隐藏 `unit_tests`）**，要求模型按“简短思路解释 + 标准 Markdown Python 代码块”输出 `reference_response`，再从中抽取 `reference_solution`。既从机制上切断“解错+测错但自洽”的幻觉链，又使合成 SFT 样本与 Stage 1 真实数据保持一致的回答风格。
* **AST 反作弊审计（`ast_auditor.py`）**：拦截语法错、缺失 `entry_point`、空/永真断言（要求 `≥ 5` 条真正调用 `entry_point` 的不同 `assert`）、危险模块/系统调用（`os`/`subprocess`/`shutil`/`socket`/`eval`/`exec`/`open(..., 'w')`）。
* **物理锁死单测的隔离沙盒与自愈环（`sandbox_runner.py` & `self_corrector.py`）**：
  * `run_in_sandbox(code: str, timeout_sec: float = 10.0)` 独立进程 `-I` + 临时目录 + 4KB 截断（单元测试可注入 `timeout_sec=0.5` 保证全套 `< 5s`）；
  * Round 0 失败样本携完整 Traceback 回喂模型修复 1 轮（Round 1）：**代码级物理锁死 `unit_tests`（`tests_locked=True`），仅允许修复 `reference_response`/`reference_solution`，执行验证强制拼接原始 `unit_tests`**；若仍失败则直接 Fail-Closed 丢弃，彻底杜绝“自愈偷改测试凑通过”，同时量化统计首轮 vs 自愈通过率及报错分布。
* **CuratorKIT 低温门控 + 跨池去重去污 + 硬性产出断言**：`temperature=0.0` 4 维打分（含题面与断言语义一致性核查）+ Fail-Closed（任一 `<3` 或总分 `<15/20` 拒收）→ 内部去重 + 与 Stage 1 `real_clean_pool` 跨池去重 + EvalPlus 二次去污（**同样不触碰 `LiveCodeBench`**）→ 执行 `--min-kept` 断言（默认 `≥ 2,000` 条，保证足额切分 `1,000 SFT + 1,000+ RL`）。

---

## 6. Stage 3：入训体检、严格因果消融矩阵与统计严谨评测

### 6.1 统一基座、A800 全程 bf16 算力、训练预算对齐与通用指令去污
* **主力基座与精度**：`Qwen/Qwen3-4B-Base`（显式注入非思考 ChatML 模板 `template: qwen`，无 `<think>` 冲突）；Stage 3 全程在 **云端单卡 A800 (80GB)** 上使用统一 **bf16 LoRA**（彻底消除 4-bit QLoRA 量化漂移与 24GB OOM 排雷成本）。
* **训练预算对齐（统一 2,000 条主对照体量）**：
  * 所有 SFT 主对照臂（`Exp 1'`、`Exp 2a`、`Exp 2b`）统一为 **2,000 代码 + 350 通用（15%）**，在 `packing=true` 下统一**固定相同 `max_steps`（等价相同有效优化 Token 预算）**、相同 LoRA 超参（`r=32, lora_alpha=64, target_modules=all-linear, lr=1e-4, cosine, warmup_ratio=0.05, cutoff_len=2048, bf16`）；
  * 单独保留 `Exp 1`（8,000 条脏 Python，2 epochs）作为“多而脏”上限参考臂，专门检验“少而精能否反超多而脏”。
* **15% 通用防遗忘指令来源与防污染规范**：从 `allenai/tulu-3-sft-mixture`（或 `HuggingFaceH4/ultrachat_200k`）的**纯非代码、非数学英文通用对话子集**固定 `seed=42` 抽取 **350 条**，并额外对其执行针对 `GSM8K`/`MMLU` 评测子集的 **10-gram 去污**，确保通用回归评测 0 污染且所有 SFT 对照臂共用完全同一份 350 条通用指令。

### 6.2 Token 级 Sanity Check（`src/formatting/sanity_check.py`）
阻断式核验 4 项全绿：① 无重复 BOS；② `system`/`user`/`<|im_start|>assistant\n` 的 `labels` 全为 `-100`；③ Base 模型关键排雷——每条 Assistant 结尾 `<|im_end|>` 为独立特殊 Token 且 `labels != -100`；④ 全量 P99 ≤ 2048（截断率 `< 2%`）。

### 6.3 严格因果消融矩阵（锚点与因果链分离，10 个评测点）

> **因果说明**：`Exp 0`（Base Completion 协议）仅作为**基座参考锚点（Reference Anchor）**，不计入数据工程因果增量；所有数据工程收益 `Δ` 严格从同协议、同为纯 Python 的 SFT 对照臂 **`Exp 1'`** 起算。`Exp 2a`（2,000 纯真实）直接作为 `Exp 2b`（1,000 真实 + 1,000 合成）的同量同步对照，因果链精炼无冗余。

| 实验组 | 角色 | 训练数据配方（Data Recipe） | 预算对齐 | 核心验证假设 |
| :--- | :--- | :--- | :--- | :--- |
| **Exp 0** | 参考锚点 | 无（`Qwen3-4B-Base` 原生 Completion + Few-shot） | — | 确立无指令激活时的基座起点（不参与 `Δ` 夸大） |
| **Exp 1** | 多而脏基线 | Stage 1 纯 Python 原始脏池 **8,000 条** | 2 epochs | 脏 Python 大数据量上限 + 观察通用能力退化（1 seed） |
| **Exp 1'** | **同量脏对照** | Stage 1 纯 Python 原始脏池 **2,000 条** + 15% 通用（350 条） | 与 `Exp 2a/2b` **同 `max_steps`** | **干净隔离“数据质量治理”变量**（排除语言过滤干扰，跑 2 seeds） |
| **Exp 2a** | **上游清洗臂** | Stage 1 精筛真实 **2,000 条** + 15% 通用（350 条） | 与 `Exp 1'/2b` **同 `max_steps`** | 量化 Stage 1 清洗/去重/无泄漏分类器/去污的纯净收益；同时作为 `Exp 2b` 同量纯真实对照（跑 2 seeds） |
| **Exp 2b** | **真实+合成臂** | Stage 1 精筛 **1,000 条** + Stage 2 `verifiable_sft` **1,000 条** + 15% 通用（350 条） | 与 `Exp 2a` **同 `max_steps`** | 量化 Stage 2 盲写解耦可验证自愈合成的纯净边际增量（跑 2 seeds） |
| **Exp 3a** | **On-policy DPO** | 用 `Exp 2b` 在**完全未见过的 `verifiable_rl_pool`（1,200 条）** 上 `vLLM` `K=8 (T=0.8)` 采样 → 沙盒判题 → 保留 `1/8 ~ 7/8` 且正负长度差 `≤ 25%` 构造 On-policy 偏好对（实测落盘条数，目标 ≥ 600 对） | `LLaMA-Factory bf16 DPO` (`beta=0.1, lr=5e-6`) | 验证无长度/风格捷径的 On-policy 执行反馈对齐增益 |
| **Exp 3b** | **Pass@k GRPO 消融** | 在 `Exp 2b` 上使用同一未见 `verifiable_rl_pool` 对比：① **Pass@8 精筛题库（`1/8 ≤ pass ≤ 6/8`）GRPO** vs ② **等步数未筛选随机题库 GRPO** | `TRL GRPOTrainer + vLLM (bf16 LoRA)`，同 `max_steps`；**纯二元执行奖励（全通过 `1.0` + 合法代码块格式 `0.1`）+ 多进程沙盒 3s 超时强杀** | 最纯净地验证难度分布筛选消除零梯度对 RLVR 训练效率与最终指标的影响 |

### 6.4 统计严谨评测与独立 Holdout 体系（`src/evaluation/`）
1. **主评测集（EvalPlus，合并 542 题提升统计功效）**：
   * 主 Headline 汇报 **`MBPP+` (378 题)**、**`HumanEval+` (164 题)** 及 **合并 542 题 Micro Pass@1**（同时附带原版 `HumanEval`/`MBPP` 供参考）。
   * 每个实验组自动计算 **1,000 次非参数 Bootstrap 95% 置信区间**；关键相邻对照（`2a vs 1'`、`2b vs 2a`、`3a/3b vs 2b`）自动计算 **配对 McNemar 检验 p-value**；`p > 0.05` 时报告如实标注“处于统计噪声带”，绝不强行夸大结论。
2. **未被去污触碰且协议对齐的独立 Holdout（`LiveCodeBench`）**：
   * 选取 **`LiveCodeBench` 按发布时间切分的 `2024-06` 之后、Functional（LeetCode，带 `starter_code` 函数/类签名）Easy + Medium 全部新题（约 100~150 题）**；Stage 1/2 去污管线**完全不读取**该基准，报告中透明披露时间切分与平台/难度筛选规则（既保证 0 泄露时间 Holdout，又避免 4B 非思考模型在 CF/AtCoder `stdin/stdout` Hard 题上遭遇地板效应）。
   * 在 Stage 3 对核心对照臂（`Exp 1'` / `Exp 2a` / `Exp 2b` / `Exp 3a` / `Exp 3b`）汇报 `LiveCodeBench Pass@1`（带 Bootstrap 95% CI），直接验证真实泛化能力。
3. **通用防遗忘回归 + Badcase 自动归因**：
   * `lm-evaluation-harness` 固定子集（`gsm8k` 前 200 题 + `mmlu` 分层 400 题，`--seed 42`）；
   * `badcase_analyzer.py` 对比 `Exp 1'` 错而 `Exp 2b/3a/3b` 对的逐题日志，按错误根因归类并自动输出 3 个代码前后对照样例。

---

## 7. 跨平台、Runtime 可观测性与测试策略

1. **依赖分层**：`pyproject.toml` 拆分 `default`（纯 CPU 治理/合成内核）、`[dev]`（`pytest`/`ruff`）、`[gpu]`（`evalplus`/`lm-eval`/`trl`/`peft`/`accelerate`）、`[dataflow]`（可选扩展 `open-dataflow`）。
2. **Runtime 与内存预算**：Stage 1（~140K 多源扫描 → ~35K~50K 纯 Python 粗筛）纯 CPU 预计耗时 30~75 分钟（主要在 BGE 编码），脚本强制打印每步耗时、峰值内存与 `tqdm` 进度条，并通过 `embeddings.npz` 缓存保证二刷只需 `< 3` 分钟。
3. **快速离线单元测试（`< 5s`，CI 自动运行）**：
   * 沙盒超时测试注入 `timeout_sec=0.5`；
   * 使用 `tests/fixtures/offline_code_samples.jsonl`（25~30 条覆盖全规则样例）确保断网下 e2e smoke test 稳定通过；
   * 回归锁定：分类器已标样本使用 OOF 分数（无 in-sample 泄漏）、分层抽样按 `source` 比例覆盖、代码标识符归一化 MinHash 抓出改变量名抄袭、`Qwen3-4B-Base` `<|im_end|>` Loss Mask 校验。

---

## 8. 三周执行排期与预算红线

| 周次 | 环境 | 核心交付 | 预估花费 |
| :--- | :--- | :--- | :--- |
| **第 1 周** | 本地 Windows CPU (`cde-data` Py3.10) | 仓库初始化 + CI + LICENSE + `common` + Stage 1 治理引擎全测通过，扫描 ~140K 多源语料并基于纯 Python 脏池产出 `Exp 1/1'` 与 4 份含阈值敏感性和无泄漏分类器的审计报告 | DeepSeek API ~¥5 |
| **第 2 周** | 本地 Windows CPU (`cde-data` Py3.10) | Stage 2 合成引擎：先跑 100 槽位 Pilot 标定留存率，再以“盲写解耦 + 物理锁死单测自愈”跑全量 4,500~5,500 槽位 + 300 Baseline + 跨池去污 + 硬断言（≥2,000）并物理切分 `1,000 SFT` + `1,200+ RL`；完成 Stage 3 通用集去污、配比与 `Qwen3-4B-Base` Token 体检 | DeepSeek API ~¥55~80 |
| **第 3 周** | 云端单卡 **A800 (80GB)**（~12~18h，全程 bf16） | 一键拉库上云，跑通 10 评测点因果矩阵（`Exp 0` 锚点 + `Exp 1/1'/2a/2b` 含核心双 seed + `Exp 3a DPO` + `Exp 3b` 纯二元奖励 GRPO 对比）+ `EvalPlus`(CI+McNemar) + `LiveCodeBench` Functional Holdout + 通用回归 + 最终 README | A800 云卡时 ~¥80~130 |
| **Optional (第 4 周)** | 本地 `cde-data` | 补齐 `src/adapters/dataflow_ops.py` 薄适配层接入 `OpenDCAI/DataFlow`（不影响主链路交付） | ¥0 |
| **合计** | — | 完整开源仓库（带绿标 CI）+ 6 份量化报告 + 统计严谨消融总表 + Holdout 泛化证明 | **~¥140~215（远低于 ¥300 上限）** |
