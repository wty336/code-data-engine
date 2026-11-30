# Stage 2: 可验证代码合成引擎（Simula + 盲写解耦 + 锁死单测自愈 + CuratorKIT 门控）实施计划

> **Status:** ✅ COMPLETED (2026-11-30) — Task 0 ~ Task 8 及 Wave 2 正交扩容（`v2` 27 新叶子 × 18 场景）与双波次全局去重合并器（`wave_merger.py`）已全部按 TDD 实现并通过 `ruff` + 36 项离线 `pytest`。全量运行完成 Wave 1 (`3,200` 槽位 → `1,042` 条) + Naive (`300` 槽位 → `21` 条) + Wave 2 (`2,000` 槽位 → `1,028` 条，端到端留存率 `51.40%`，自愈后通过率 `98.20%`)，跨波次撞车 `0` 条，合并去污净入库 **`2,070` 条**并物理互不相交切分为 `verifiable_sft.jsonl` (`1,000` 条) 与 `verifiable_rl_pool.jsonl` (`1,070` 条)，正式消融报告已落盘 [reports/synthesis_ablation.md](../../../reports/synthesis_ablation.md)。
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建端到端可验证 Python 代码合成引擎 `src/synthesis/` 与 `scripts/run_synthesis.py`，支持 **100 槽位 Pilot 留存率标定 → 全量动态扩容**，串联 Simula 3×27 分类树（40% 跨分支 Mix，`10/45/45` 难度倾斜）、**盲写解耦双阶段生成**（Call 1 题面+单测，Call 2 隐藏单测盲写带解释参考解）、AST 反作弊审计、**物理锁死单测的隔离沙盒与 Round 1 自愈环**、CuratorKIT 低温 Fail-Closed 门控、跨 Stage 1 池去重 + EvalPlus 二次去污（严格不触碰 `LiveCodeBench`），并按分层随机将高纯度产出**100% 物理互不相交切分**为 `verifiable_sft.jsonl`（1,000 条）与 `verifiable_rl_pool.jsonl`（1,200+ 条），同步生成 `naive_baseline.jsonl`（300 条）与量化对比报告 `reports/synthesis_ablation.md`。

**Architecture:** 延续 Stage 1 的 Core 零重依赖内核分层架构，直接复用 `src/common/schemas.py`（`SynthesisRecord`）、`src/common/async_llm.py`（先升级为跨批次全局累计 RMB 预算账本）、`src/common/io.py`（JSONL/Parquet/NPZ 缓存）以及 `src/curation/` 的去重与 EvalPlus 去污原语（跨池去重严格只对齐 `real_clean_pool.parquet` 中的 `11,870` 个 ID）。所有离线单元测试与端到端冒烟测试使用 Mock LLM + 参数化短超时真实本地沙盒（`timeout_sec=0.5`），确保全套 `pytest` 在 `< 5s` 内通过 CI。

**Tech Stack:** Python 3.10 (conda `cde-data`), `pydantic`, `pyyaml`, `numpy`, `ast`, `subprocess` (`python -I`), `concurrent.futures`, `sentence-transformers`, `openai`, `tenacity`, `tqdm`, `pytest`, `pytest-asyncio`, `ruff`.

---

## 文件结构总览（Milestone 2）

```text
code-data-engine/
├── configs/
│   └── synthesis.yaml                       # Stage 2 Pilot/全量配置、LiteLLM/dfmodel、难度配比、超时、门控与 SFT/RL 切分参数
├── src/
│   ├── common/
│   │   └── async_llm.py                     # 升级：支持跨 run_batch 批次共享累计 Token/RMB 预算账本
│   └── synthesis/
│       ├── __init__.py
│       ├── taxonomy_planner.py              # 3×27 Simula 分类树、40% 跨分支 Mix、10/45/45 难度规划、Naive 槽位与 Pilot 槽位反推公式
│       ├── generator.py                     # 盲写解耦双阶段生成 Prompt（禁 pytest/try-except/中间变量）与 AST 顶层 assert 剥离
│       ├── ast_auditor.py                   # AST 反作弊审计（语法、entry_point、≥5条直接调用断言、拦截永真/pytest/危险模块）
│       ├── sandbox_runner.py                # 参数化独立进程 -I 隔离沙盒（临时目录、4KB 截断、并发批量执行、错误类型解析）
│       ├── self_corrector.py                # 物理锁死 unit_tests 的 Round 1 Traceback 自愈环（剥离顶层伪造 assert 并强制拼接原始单测）
│       ├── quality_gate.py                  # CuratorKIT temperature=0.0 四维打分 + Fail-Closed 门控（单维 <3 或总分 <15 拒收）
│       ├── postprocess.py                   # 仅对齐 real_clean_pool IDs 的跨池去重 + EvalPlus 二次去污 + 同口径多样性 + SFT/RL 互不相交切分
│       └── report_writer.py                 # 自动生成 reports/synthesis_ablation.md（Simula vs Naive 同口径多样性/重复率/净留存率对比）
├── scripts/
│   └── run_synthesis.py                     # Stage 2 CLI（--pilot 100 / --num-slots / --work-dir / --report-dir / --min-kept 硬断言）
└── tests/
    ├── test_async_llm.py                    # 新增跨批次累计预算熔断回归测试
    ├── test_taxonomy_planner.py
    ├── test_generator.py
    ├── test_ast_auditor.py
    ├── test_sandbox_runner.py
    ├── test_self_corrector.py
    ├── test_quality_gate.py
    ├── test_synthesis_postprocess.py
    └── test_synthesis_e2e_smoke.py
```

---

### Task 0: `AsyncBatchLLMRunner` 升级跨批次累计 RMB 预算账本（`src/common/async_llm.py`）

**Files:**
- Modify: `src/common/async_llm.py`
- Modify: `tests/test_async_llm.py`

- [x] **Step 1: 在 `tests/test_async_llm.py` 末尾追加跨批次累计预算熔断失败测试**

```python
@pytest.mark.asyncio
async def test_async_runner_cumulative_budget_across_batches(tmp_path: Path) -> None:
    backend = FlakyMockBackend()
    # Each call costs (100+50)/1e6 * 10000 = 1.5 RMB; cap 2.0 RMB allows batch 1 (1.5) but trips on batch 2 (3.0)
    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=1,
        max_budget_rmb=2.0,
        input_rmb_per_1m=10000.0,
        output_rmb_per_1m=10000.0,
    )
    stats1 = await runner.run_batch(
        items=[{"id": "b1_1", "user_prompt": "p1"}],
        output_path=tmp_path / "b1.jsonl",
        system_prompt="sys",
        id_key="id",
    )
    assert stats1["cumulative_rmb"] == pytest.approx(1.5)

    with pytest.raises(BudgetExceededError):
        await runner.run_batch(
            items=[{"id": "b2_1", "user_prompt": "p2"}],
            output_path=tmp_path / "b2.jsonl",
            system_prompt="sys",
            id_key="id",
        )
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_async_llm.py -v`
Expected: FAIL (`KeyError: 'cumulative_rmb'` / `BudgetExceededError` not raised on second batch).

- [x] **Step 3: 更新 `src/common/async_llm.py` 增加实例级累计账本**

在 `AsyncBatchLLMRunner.__init__` 中初始化：
```python
        self.cumulative_prompt_tokens = 0
        self.cumulative_completion_tokens = 0
        self._budget_tripped = False
```
在 `run_batch` 中：
1. 入口检查：`if self._budget_tripped: raise BudgetExceededError(...)`；
2. 每完成一条成功响应时，同时累加 `self.cumulative_prompt_tokens += res.prompt_tokens` 与 `self.cumulative_completion_tokens += res.completion_tokens`；
3. 按 `self.estimate_rmb(self.cumulative_prompt_tokens, self.cumulative_completion_tokens) > self.max_budget_rmb` 触发 `self._budget_tripped = True`；
4. 返回字典保留 `"estimated_rmb"`（当前批次估算）并新增 `"cumulative_rmb": round(cumulative_rmb, 4)`。

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_async_llm.py -v
```
Expected: `4 passed`, ruff 0 errors.
Commit:
```powershell
git add src/common/async_llm.py tests/test_async_llm.py
git commit -m "feat(common): track cumulative RMB spend across run_batch calls for Stage 2 budget guard"
```

---

### Task 1: Stage 2 配置与 Simula 分类树规划器（`configs/synthesis.yaml`, `src/synthesis/taxonomy_planner.py`）

**Files:**
- Create: `configs/synthesis.yaml`
- Create: `src/synthesis/__init__.py`
- Create: `src/synthesis/taxonomy_planner.py`
- Test: `tests/test_taxonomy_planner.py`

- [x] **Step 1: 创建 `configs/synthesis.yaml` 与 `src/synthesis/__init__.py`**

`configs/synthesis.yaml`:
```yaml
seed: 42
work_dir: "data/synthesized"
report_dir: "reports"
stage1_clean_pool: "data/curated/real_clean_pool.parquet"
stage1_embeddings_cache: "data/curated/embeddings.npz"
embedding_model: "BAAI/bge-small-en-v1.5"

llm:
  api_base_url: "https://litellm.infox-med.com"
  api_model: "dfmodel"
  concurrency: 20
  max_budget_rmb: 120.0
  generation_temperature: 0.7
  repair_temperature: 0.2
  gate_temperature: 0.0

planning:
  pilot_slots: 100
  target_final_samples: 2200
  min_kept_after_synthesis: 2000
  sft_split_size: 1000
  naive_baseline_slots: 300
  cross_branch_mix_ratio: 0.40
  difficulty_weights:
    easy: 0.10
    medium: 0.45
    hard: 0.45

ast_audit:
  min_assert_count: 5

sandbox:
  timeout_sec: 10.0
  max_output_bytes: 4096
  max_workers: 8

quality_gate:
  min_dim_score: 3
  min_total_score: 15

postprocess:
  internal_semantic_threshold: 0.90
  cross_pool_semantic_threshold: 0.90
  decontam_ngram_n: 10
  decontam_semantic_threshold: 0.85
```

`src/synthesis/__init__.py`:
```python
"""Stage 2 verifiable code synthesis modules."""
```

- [x] **Step 2: 编写失败测试 `tests/test_taxonomy_planner.py`**

```python
from __future__ import annotations

from collections import Counter

from src.synthesis.taxonomy_planner import (
    TAXONOMY_TREE,
    compute_recommended_slots,
    plan_naive_slots,
    plan_simula_slots,
)


def test_taxonomy_tree_has_3_domains_and_27_leaves() -> None:
    assert len(TAXONOMY_TREE) == 3
    leaves = [leaf for sub in TAXONOMY_TREE.values() for leaf in sub]
    assert len(leaves) == 27
    assert len(set(leaves)) == 27


def test_simula_planner_mix_ratio_difficulty_and_reproducibility() -> None:
    slots_a = plan_simula_slots(num_slots=200, mix_ratio=0.40, seed=42)
    slots_b = plan_simula_slots(num_slots=200, mix_ratio=0.40, seed=42)
    assert slots_a == slots_b
    assert len(slots_a) == 200
    assert len({s.slot_id for s in slots_a}) == 200

    mix_rate = sum(1 for s in slots_a if s.mix_tag is not None) / len(slots_a)
    assert 0.30 <= mix_rate <= 0.50

    diff_counts = Counter(s.difficulty for s in slots_a)
    assert 10 <= diff_counts["easy"] <= 35
    assert diff_counts["medium"] >= 70
    assert diff_counts["hard"] >= 70

    # All 27 leaves must be covered when num_slots >= 27
    covered_paths = {s.taxonomy_path for s in slots_a}
    assert len(covered_paths) == 27


def test_naive_slots_and_pilot_slot_calibration() -> None:
    naive = plan_naive_slots(num_slots=20, seed=42)
    assert len(naive) == 20
    assert all(s.mode == "naive_baseline" and s.mix_tag is None for s in naive)

    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.50) == 4400
    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.44) == 5000
    assert compute_recommended_slots(target_final=2200, pilot_retention_rate=0.0) == 2200 * 10
```

- [x] **Step 3: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_taxonomy_planner.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.synthesis.taxonomy_planner'`.

- [x] **Step 4: 实现 `src/synthesis/taxonomy_planner.py`**

```python
from __future__ import annotations

import math
import random
from dataclasses import dataclass

TAXONOMY_TREE: dict[str, list[str]] = {
    "algorithms_data_structures": [
        "algorithms_data_structures/sliding_window_two_pointers",
        "algorithms_data_structures/binary_search_monotonic",
        "algorithms_data_structures/dynamic_programming_1d_2d",
        "algorithms_data_structures/graph_bfs_dfs_topo",
        "algorithms_data_structures/shortest_path_union_find",
        "algorithms_data_structures/heap_priority_scheduling",
        "algorithms_data_structures/interval_sweep_line",
        "algorithms_data_structures/tree_trie_recursion",
        "algorithms_data_structures/backtracking_combinatorics",
    ],
    "text_data_parsing": [
        "text_data_parsing/regex_structured_extraction",
        "text_data_parsing/log_window_aggregation",
        "text_data_parsing/csv_tsv_quoting_edge_cases",
        "text_data_parsing/ini_toml_config_parser",
        "text_data_parsing/markdown_template_rendering",
        "text_data_parsing/nested_bracket_expression_eval",
        "text_data_parsing/semver_url_uri_normalization",
        "text_data_parsing/diff_patch_line_alignment",
        "text_data_parsing/unicode_whitespace_sanitization",
    ],
    "python_stdlib_engineering": [
        "python_stdlib_engineering/collections_counter_deque_cache",
        "python_stdlib_engineering/itertools_streaming_batching",
        "python_stdlib_engineering/datetime_timezone_calendar",
        "python_stdlib_engineering/functools_memoization_dispatch",
        "python_stdlib_engineering/json_schema_nested_transform",
        "python_stdlib_engineering/decimal_fractions_financial_math",
        "python_stdlib_engineering/bisect_sorted_index_maintenance",
        "python_stdlib_engineering/state_machine_protocol_codec",
        "python_stdlib_engineering/rate_limiter_token_bucket",
    ],
}

CROSS_BRANCH_MIX_TAGS: list[str] = [
    "with_collections_counter",
    "with_heapq_tie_breaking",
    "with_bisect_incremental_lookup",
    "with_strict_input_validation",
    "with_streaming_iterator_support",
    "with_deterministic_canonical_sorting",
    "with_nested_edge_case_empty_inputs",
    "with_datetime_window_bucketing",
    "with_regex_precompiled_matching",
    "with_decimal_exact_precision",
    "with_cycle_or_duplicate_detection",
    "with_custom_dataclass_or_typed_output",
]


@dataclass(frozen=True)
class SynthesisSlot:
    slot_id: str
    mode: str
    taxonomy_path: str
    mix_tag: str | None
    difficulty: str


def all_taxonomy_leaves() -> list[str]:
    return [leaf for sub in TAXONOMY_TREE.values() for leaf in sub]


def plan_simula_slots(
    num_slots: int,
    mix_ratio: float = 0.40,
    difficulty_weights: dict[str, float] | None = None,
    seed: int = 42,
    id_prefix: str = "synth",
) -> list[SynthesisSlot]:
    if num_slots <= 0:
        return []
    weights = difficulty_weights or {"easy": 0.10, "medium": 0.45, "hard": 0.45}
    diff_labels = list(weights.keys())
    diff_probs = [float(weights[k]) for k in diff_labels]

    rng = random.Random(seed)
    leaves = all_taxonomy_leaves()

    # Round-robin leaf assignment guarantees balanced coverage across all 27 leaves
    assigned_leaves = [leaves[i % len(leaves)] for i in range(num_slots)]
    rng.shuffle(assigned_leaves)

    slots: list[SynthesisSlot] = []
    for idx, leaf in enumerate(assigned_leaves):
        use_mix = rng.random() < mix_ratio
        mix_tag = rng.choice(CROSS_BRANCH_MIX_TAGS) if use_mix else None
        difficulty = rng.choices(diff_labels, weights=diff_probs, k=1)[0]
        slots.append(
            SynthesisSlot(
                slot_id=f"{id_prefix}_{idx:05d}",
                mode="simula_xcoder",
                taxonomy_path=leaf,
                mix_tag=mix_tag,
                difficulty=difficulty,
            )
        )
    return slots


def plan_naive_slots(
    num_slots: int,
    difficulty_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> list[SynthesisSlot]:
    if num_slots <= 0:
        return []
    weights = difficulty_weights or {"easy": 0.10, "medium": 0.45, "hard": 0.45}
    diff_labels = list(weights.keys())
    diff_probs = [float(weights[k]) for k in diff_labels]
    rng = random.Random(seed + 1000)

    return [
        SynthesisSlot(
            slot_id=f"naive_{idx:05d}",
            mode="naive_baseline",
            taxonomy_path="generic_python",
            mix_tag=None,
            difficulty=rng.choices(diff_labels, weights=diff_probs, k=1)[0],
        )
        for idx in range(num_slots)
    ]


def compute_recommended_slots(target_final: int, pilot_retention_rate: float, safety_cap_multiplier: int = 10) -> int:
    if pilot_retention_rate <= 0.0:
        return target_final * safety_cap_multiplier
    return min(math.ceil(target_final / pilot_retention_rate), target_final * safety_cap_multiplier)
```

- [x] **Step 5: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_taxonomy_planner.py -v
```
Expected: `3 passed`, ruff 0 errors.
Commit:
```powershell
git add configs/synthesis.yaml src/synthesis/__init__.py src/synthesis/taxonomy_planner.py tests/test_taxonomy_planner.py
git commit -m "feat(synthesis): add Simula 3x27 taxonomy planner, naive baseline slots, and Pilot calibration config"
```

---

### Task 2: 盲写解耦双阶段生成器与解析器（`src/synthesis/generator.py`）

**Files:**
- Create: `src/synthesis/generator.py`
- Test: `tests/test_generator.py`

> **防自洽幻觉核心契约**：
> - **Call 1（`build_problem_test_prompt`）**：根据 `SynthesisSlot` 生成 JSON `{"problem_statement": ..., "entry_point": ..., "unit_tests": ...}`；
> - **Call 2（`build_blind_solution_prompt`）**：**严格只接收 `problem_statement` 与 `entry_point`，绝不包含 `unit_tests`**！要求模型输出“简短思路解释 + 标准 Markdown Python 代码块”（`reference_response`），并抽取纯代码作为 `reference_solution`。

- [x] **Step 1: 编写失败测试 `tests/test_generator.py`**

```python
from __future__ import annotations

from src.synthesis.generator import (
    build_blind_solution_prompt,
    build_problem_test_prompt,
    parse_blind_solution_response,
    parse_problem_and_tests,
)
from src.synthesis.taxonomy_planner import SynthesisSlot


def test_problem_prompt_and_blind_solution_prompt_hide_unit_tests() -> None:
    slot = SynthesisSlot(
        slot_id="synth_00001",
        mode="simula_xcoder",
        taxonomy_path="text_data_parsing/log_window_aggregation",
        mix_tag="with_collections_counter",
        difficulty="hard",
    )
    p1 = build_problem_test_prompt(slot)
    assert "log_window_aggregation" in p1
    assert "with_collections_counter" in p1
    assert "hard" in p1

    raw_call1 = (
        '```json\n'
        '{"problem_statement": "Implement `count_windows(lines: list[str]) -> dict[str, int]` to count log levels.", '
        '"entry_point": "count_windows", '
        '"unit_tests": "assert count_windows([]) == {}\\nassert count_windows([\'INFO ok\']) == {\'INFO\': 1}"}\n'
        '```'
    )
    parsed = parse_problem_and_tests(raw_call1)
    assert parsed is not None
    assert parsed["entry_point"] == "count_windows"
    assert "assert count_windows([])" in parsed["unit_tests"]

    p2 = build_blind_solution_prompt(parsed["problem_statement"], parsed["entry_point"])
    assert "count_windows" in p2
    assert "assert count_windows" not in p2


def test_parse_blind_solution_extracts_code_and_preserves_explanation() -> None:
    raw_call2 = (
        "Use `collections.Counter` to aggregate log levels in linear time.\n\n"
        "```python\n"
        "from collections import Counter\n\n"
        "def count_windows(lines: list[str]) -> dict[str, int]:\n"
        "    return dict(Counter(line.split()[0] for line in lines if line.strip()))\n"
        "```"
    )
    res = parse_blind_solution_response(raw_call2)
    assert res is not None
    assert "Counter" in res["reference_response"]
    assert res["reference_solution"].startswith("from collections import Counter")
    assert "```" not in res["reference_solution"]


def test_parsers_return_none_on_malformed_output() -> None:
    assert parse_problem_and_tests("not json at all") is None
    assert parse_problem_and_tests('{"problem_statement": "x"}') is None
    assert parse_blind_solution_response("Here is an explanation without any code.") is None


def test_strip_only_toplevel_asserts_and_prompts_forbid_pytest() -> None:
    from src.synthesis.generator import PROBLEM_TEST_SYSTEM_PROMPT, strip_trailing_asserts

    assert "pytest" in PROBLEM_TEST_SYSTEM_PROMPT.lower()
    assert "try/except" in PROBLEM_TEST_SYSTEM_PROMPT.lower()

    code = (
        "def safe_div(a: int, b: int) -> float:\n"
        "    assert b != 0, 'divisor must be nonzero'\n"
        "    return a / b\n\n"
        "assert safe_div(4, 2) == 2.0\n"
        "assert (\n"
        "    safe_div(9, 3) == 3.0\n"
        ")\n"
    )
    cleaned = strip_trailing_asserts(code)
    assert "assert b != 0" in cleaned
    assert "safe_div(4, 2)" not in cleaned
    assert "safe_div(9, 3)" not in cleaned
    compile(cleaned, "<test>", "exec")
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_generator.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/generator.py`**

```python
from __future__ import annotations

import ast
import json
import re
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.taxonomy_planner import SynthesisSlot

PROBLEM_TEST_SYSTEM_PROMPT = (
    "You are an expert Python algorithmic and software engineering problem author for verifiable LLM training. "
    "Design a self-contained, deterministic Python function specification and a thorough unit test suite. "
    "The problem MUST be solvable using only Python 3.10 standard library (no network, no filesystem writes, no randomness). "
    "For input validation tasks, specify deterministic return values (e.g. None, False, empty collection, or error tuple) instead of raising exceptions. "
    "In unit_tests, write ONLY standalone top-level `assert <entry_point>(...) ...` statements: "
    "do NOT use pytest, unittest, try/except blocks, or helper intermediate variables. "
    "Return ONLY valid JSON with exact keys: "
    '{"problem_statement": "<clear specification with exact signature, input/output types, edge cases>", '
    '"entry_point": "<valid_python_function_name>", '
    '"unit_tests": "<at least 6 standalone Python assert statements calling entry_point directly on normal, boundary, empty, and tricky cases>"}.'
)

BLIND_SOLUTION_SYSTEM_PROMPT = (
    "You are a senior Python engineer writing clean, efficient, self-contained reference solutions. "
    "Implement the exact requested function using only Python 3.10 standard library. "
    "Respond with a concise 1-3 sentence approach explanation followed by a single ```python ... ``` code block. "
    "Do NOT include example prints, main blocks, or top-level self-test assert statements inside the code block."
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def build_problem_test_prompt(slot: SynthesisSlot) -> str:
    if slot.mode == "naive_baseline":
        return (
            f"Create one original {slot.difficulty}-difficulty Python programming problem with a clear function signature "
            "and at least 6 standalone deterministic `assert <entry_point>(...)` unit tests (no pytest, no try/except, no helper variables). "
            "Output ONLY the required JSON object."
        )
    mix_clause = f"\n- Cross-branch engineering twist: `{slot.mix_tag}`" if slot.mix_tag else ""
    return (
        f"Synthesize one original, self-contained Python coding task:\n"
        f"- Taxonomy topic: `{slot.taxonomy_path}`{mix_clause}\n"
        f"- Target difficulty: `{slot.difficulty}`\n"
        f"- Requirements:\n"
        f"  1. Specify the exact function name (`entry_point`), typed parameters, return type, and deterministic edge-case return contract.\n"
        f"  2. Write 6 to 10 standalone `assert <entry_point>(...) ...` statements in `unit_tests` (no pytest, no try/except, no intermediate variables, no I/O).\n"
        f"  3. Ensure every expected output in `unit_tests` is 100% mathematically verified against `problem_statement`.\n"
        f"Output ONLY the required JSON object."
    )


def build_blind_solution_prompt(problem_statement: str, entry_point: str) -> str:
    """Build Call 2 prompt strictly without unit_tests to eliminate consistent hallucination."""
    return (
        f"Solve the following Python problem by implementing `{entry_point}`.\n\n"
        f"Problem:\n{problem_statement}\n\n"
        f"Provide a brief explanation followed by one ```python``` code block defining `{entry_point}`."
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    candidates: list[str] = []
    fenced = JSON_FENCE_RE.findall(raw_text)
    candidates.extend(fenced)
    m = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_problem_and_tests(raw_text: str | None) -> dict[str, str] | None:
    if not raw_text:
        return None
    obj = _extract_json_object(raw_text)
    if obj is None:
        return None
    stmt = str(obj.get("problem_statement") or "").strip()
    ep = str(obj.get("entry_point") or "").strip()
    tests = str(obj.get("unit_tests") or "").strip()
    if not stmt or not ep or not tests or not IDENT_RE.match(ep):
        return None
    return {"problem_statement": stmt, "entry_point": ep, "unit_tests": tests}


def strip_trailing_asserts(code: str) -> str:
    """Remove ONLY top-level assert statements while preserving indented asserts inside function bodies."""
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        kept = [ln for ln in lines if not re.match(r"^assert\b", ln)]
        return "\n".join(kept).strip()

    drop_line_nos: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Assert):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            drop_line_nos.update(range(node.lineno, end_ln + 1))

    kept = [ln for idx, ln in enumerate(lines, start=1) if idx not in drop_line_nos]
    return "\n".join(kept).strip()


def parse_blind_solution_response(raw_text: str | None) -> dict[str, str] | None:
    if not raw_text or not raw_text.strip():
        return None
    code = extract_python_code(raw_text)
    if not code:
        return None
    cleaned_code = strip_trailing_asserts(code)
    if not cleaned_code:
        return None
    return {"reference_response": raw_text.strip(), "reference_solution": cleaned_code}
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_generator.py -v
```
Expected: `4 passed`, ruff 0 errors.
Commit:
```powershell
git add src/synthesis/generator.py tests/test_generator.py
git commit -m "feat(synthesis): add blind-decoupled two-stage prompt builder and strict parsers"
```

---

### Task 3: AST 反作弊审计器（`src/synthesis/ast_auditor.py`）

**Files:**
- Create: `src/synthesis/ast_auditor.py`
- Test: `tests/test_ast_auditor.py`

- [x] **Step 1: 编写失败测试 `tests/test_ast_auditor.py`**

```python
from __future__ import annotations

from src.synthesis.ast_auditor import audit_synthesis_code


def test_ast_auditor_passes_valid_solution_and_tests() -> None:
    sol = "def add(a: int, b: int) -> int:\n    return a + b\n"
    tests = "\n".join(
        [
            "assert add(1, 2) == 3",
            "assert add(0, 0) == 0",
            "assert add(-1, 1) == 0",
            "assert add(-5, -3) == -8",
            "assert add(100, 200) == 300",
        ]
    )
    res = audit_synthesis_code(sol, tests, entry_point="add", min_asserts=5)
    assert res["passed"] is True
    assert res["assert_count"] == 5
    assert res["reasons"] == []


def test_ast_auditor_blocks_tautology_duplicates_missing_ep_and_dangerous_calls() -> None:
    sol_bad_import = "import os\ndef f(x):\n    os.system('echo hi')\n    return x\n"
    tests_ok = "\n".join(f"assert f({i}) == {i}" for i in range(5))
    r1 = audit_synthesis_code(sol_bad_import, tests_ok, entry_point="f", min_asserts=5)
    assert r1["passed"] is False
    assert any("dangerous" in r for r in r1["reasons"])

    sol_ok = "def f(x):\n    return x\n"
    tests_tautology = "assert True\nassert 1 == 1\nassert f(1) == 1\nassert f(1) == 1\nassert f(2) == 2\n"
    r2 = audit_synthesis_code(sol_ok, tests_tautology, entry_point="f", min_asserts=5)
    assert r2["passed"] is False
    assert r2["assert_count"] == 2

    sol_open_write = "def f(x):\n    open('a.txt', 'w').write('x')\n    return x\n"
    r3 = audit_synthesis_code(sol_open_write, tests_ok, entry_point="f", min_asserts=5)
    assert r3["passed"] is False
    assert any("open" in r or "dangerous" in r for r in r3["reasons"])

    r4 = audit_synthesis_code("def wrong_name(x): return x", tests_ok, entry_point="f", min_asserts=5)
    assert r4["passed"] is False
    assert any("entry_point" in r for r in r4["reasons"])

    r5 = audit_synthesis_code(sol_ok, "import pytest\n" + tests_ok, entry_point="f", min_asserts=5)
    assert r5["passed"] is False
    assert any("pytest" in r for r in r5["reasons"])
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_ast_auditor.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/ast_auditor.py`**

```python
from __future__ import annotations

import ast
from typing import Any

FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "ctypes",
        "multiprocessing",
        "signal",
        "pathlib",
        "tempfile",
        "sys",
        "pytest",
        "unittest",
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "input", "breakpoint"})


def _find_dangerous_patterns(tree: ast.AST) -> list[str]:
    reasons: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_MODULES:
                reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    reasons.append(f"dangerous_call:{node.func.id}")
                elif node.func.id == "open":
                    reasons.append("dangerous_call:open")
    return sorted(set(reasons))


def _calls_entry_point(expr: ast.AST, entry_point: str) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == entry_point:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == entry_point:
                return True
    return False


def _is_tautological_assert(test_expr: ast.AST) -> bool:
    if isinstance(test_expr, ast.Constant):
        return True
    if isinstance(test_expr, ast.Compare) and len(test_expr.comparators) == 1:
        return ast.unparse(test_expr.left) == ast.unparse(test_expr.comparators[0])
    return False


def audit_synthesis_code(
    solution_code: str,
    unit_tests: str,
    entry_point: str,
    min_asserts: int = 5,
) -> dict[str, Any]:
    reasons: list[str] = []
    try:
        sol_tree = ast.parse(solution_code)
    except SyntaxError as exc:
        return {"passed": False, "assert_count": 0, "reasons": [f"solution_syntax_error:{exc.msg}"]}

    try:
        test_tree = ast.parse(unit_tests)
    except SyntaxError as exc:
        return {"passed": False, "assert_count": 0, "reasons": [f"tests_syntax_error:{exc.msg}"]}

    defined_names = {
        n.name
        for n in ast.walk(sol_tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    if entry_point not in defined_names:
        reasons.append(f"missing_entry_point:{entry_point}")

    reasons.extend(_find_dangerous_patterns(sol_tree))
    reasons.extend(_find_dangerous_patterns(test_tree))

    unique_valid_asserts: set[str] = set()
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Assert):
            if _is_tautological_assert(node.test):
                continue
            if not _calls_entry_point(node.test, entry_point):
                continue
            unique_valid_asserts.add(ast.unparse(node.test))

    assert_count = len(unique_valid_asserts)
    if assert_count < min_asserts:
        reasons.append(f"insufficient_valid_asserts:{assert_count}<{min_asserts}")

    dedup_reasons = sorted(set(reasons))
    return {"passed": len(dedup_reasons) == 0, "assert_count": assert_count, "reasons": dedup_reasons}
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_ast_auditor.py -v
```
Expected: `2 passed`, ruff 0 errors.
Commit:
```powershell
git add src/synthesis/ast_auditor.py tests/test_ast_auditor.py
git commit -m "feat(synthesis): add AST anti-cheat auditor for entry_point, assert rigor, and dangerous calls"
```

---

### Task 4: 参数化独立进程隔离沙盒（`src/synthesis/sandbox_runner.py`）

**Files:**
- Create: `src/synthesis/sandbox_runner.py`
- Test: `tests/test_sandbox_runner.py`

- [x] **Step 1: 编写失败测试 `tests/test_sandbox_runner.py`（使用 `timeout_sec=0.5` 确保 `< 5s`）**

```python
from __future__ import annotations

from src.synthesis.sandbox_runner import run_batch_in_sandbox, run_in_sandbox


def test_sandbox_passes_valid_code_and_captures_assertion_error() -> None:
    ok = run_in_sandbox("def f(x):\n    return x * 2\nassert f(3) == 6\n", timeout_sec=2.0)
    assert ok.passed is True
    assert ok.error_type is None

    fail = run_in_sandbox("def f(x):\n    return x + 1\nassert f(3) == 6\n", timeout_sec=2.0)
    assert fail.passed is False
    assert fail.error_type == "AssertionError"
    assert "AssertionError" in fail.stderr


def test_sandbox_kills_infinite_loop_and_truncates_output() -> None:
    timeout_res = run_in_sandbox("while True:\n    pass\n", timeout_sec=0.5)
    assert timeout_res.passed is False
    assert timeout_res.error_type == "TimeoutError"

    noisy = run_in_sandbox("raise RuntimeError('x' * 10000)\n", timeout_sec=2.0, max_output_bytes=512)
    assert noisy.passed is False
    assert noisy.error_type == "RuntimeError"
    assert len(noisy.stderr.encode("utf-8")) <= 600


def test_sandbox_batch_runner_preserves_order() -> None:
    jobs = [
        ("id_1", "assert 1 + 1 == 2"),
        ("id_2", "assert 1 + 1 == 3"),
    ]
    results = run_batch_in_sandbox(jobs, timeout_sec=2.0, max_workers=2)
    assert results["id_1"].passed is True
    assert results["id_2"].passed is False
    assert results["id_2"].error_type == "AssertionError"
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_sandbox_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/sandbox_runner.py`**

```python
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXC_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))(?::.*)?$")


@dataclass
class SandboxOutcome:
    passed: bool
    error_type: str | None
    stderr: str

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "error_type": self.error_type, "stderr": self.stderr}


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore") + "...[truncated]"


def parse_error_type(stderr: str) -> str:
    for line in reversed(stderr.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        m = EXC_LINE_RE.match(stripped)
        if m:
            return m.group(1)
    return "RuntimeError"


def run_in_sandbox(code: str, timeout_sec: float = 10.0, max_output_bytes: int = 4096) -> SandboxOutcome:
    """Execute Python code in an isolated (-I) subprocess inside a temporary working directory."""
    safe_env = {"PYTHONIOENCODING": "utf-8"}
    for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH"):
        if key in os.environ:
            safe_env[key] = os.environ[key]

    with tempfile.TemporaryDirectory(prefix="cde_sandbox_") as tmp_dir:
        script_path = Path(tmp_dir) / "main.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                cwd=tmp_dir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxOutcome(passed=False, error_type="TimeoutError", stderr=f"Execution timed out after {timeout_sec}s")

    if proc.returncode == 0:
        return SandboxOutcome(passed=True, error_type=None, stderr="")

    stderr_text = _truncate_utf8((proc.stderr or proc.stdout or "").strip(), max_output_bytes)
    return SandboxOutcome(passed=False, error_type=parse_error_type(stderr_text), stderr=stderr_text)


def run_batch_in_sandbox(
    jobs: list[tuple[str, str]],
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    max_workers: int = 8,
) -> dict[str, SandboxOutcome]:
    if not jobs:
        return {}
    results: dict[str, SandboxOutcome] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        futures = {slot_id: pool.submit(run_in_sandbox, code, timeout_sec, max_output_bytes) for slot_id, code in jobs}
        for slot_id, fut in futures.items():
            results[slot_id] = fut.result()
    return results
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_sandbox_runner.py -v
```
Expected: `3 passed` (`< 2s`), ruff 0 errors.
Commit:
```powershell
git add src/synthesis/sandbox_runner.py tests/test_sandbox_runner.py
git commit -m "feat(synthesis): add parameterized isolated -I subprocess sandbox runner"
```

---

### Task 5: 物理锁死单测的 Round 1 Traceback 自愈环（`src/synthesis/self_corrector.py`）

**Files:**
- Create: `src/synthesis/self_corrector.py`
- Test: `tests/test_self_corrector.py`

> **防改卷作弊核心契约**：Round 1 自愈时，哪怕模型输出里自作主张附带了被改松的 `assert` 语句，`apply_locked_test_repair` 也会通过 `strip_trailing_asserts` 将其剥离，并**代码级强制拼接原始 `record.unit_tests`** 执行复检；若仍失败则直接 Fail-Closed 拒收。

- [x] **Step 1: 编写失败测试 `tests/test_self_corrector.py`**

```python
from __future__ import annotations

from src.common.schemas import SynthesisRecord
from src.synthesis.self_corrector import (
    apply_locked_test_repair,
    build_repair_prompt,
    run_round0_sandbox,
)


def _sample_record(solution: str, tests: str) -> SynthesisRecord:
    return SynthesisRecord(
        slot_id="synth_00001",
        taxonomy_path="algorithms_data_structures/binary_search_monotonic",
        difficulty="medium",
        problem_statement="Implement `double_val(x: int) -> int` returning `2 * x`.",
        entry_point="double_val",
        reference_response=f"Multiply by 2.\n```python\n{solution}\n```",
        reference_solution=solution,
        unit_tests=tests,
        tests_locked=True,
    )


def test_self_corrector_heals_buggy_solution_and_locks_original_tests() -> None:
    orig_tests = "\n".join(
        [
            "assert double_val(0) == 0",
            "assert double_val(1) == 2",
            "assert double_val(3) == 6",
            "assert double_val(-4) == -8",
            "assert double_val(10) == 20",
        ]
    )
    buggy = _sample_record("def double_val(x: int) -> int:\n    return x + 1\n", orig_tests)
    run_round0_sandbox([buggy], timeout_sec=2.0, max_workers=1)
    assert buggy.sandbox_round0["passed"] is False
    assert buggy.sandbox_round0["error_type"] == "AssertionError"

    prompt = build_repair_prompt(buggy)
    assert "AssertionError" in prompt
    assert "Do NOT modify" in prompt

    # Adversarial model tries to smuggle weakened asserts inside its repair response
    cheating_repair = (
        "Fixed implementation:\n```python\n"
        "def double_val(x: int) -> int:\n    return x + 1\n"
        "assert double_val(1) == 2\n```"
    )
    res_cheat = apply_locked_test_repair(buggy.model_copy(deep=True), cheating_repair, timeout_sec=2.0, min_asserts=5)
    assert res_cheat.unit_tests == orig_tests
    assert res_cheat.tests_locked is True
    assert res_cheat.sandbox_round1["passed"] is False

    # Honest fix passes against the locked original tests
    good_repair = "Fixed bug by multiplying by 2.\n```python\ndef double_val(x: int) -> int:\n    return x * 2\n```"
    res_fixed = apply_locked_test_repair(buggy.model_copy(deep=True), good_repair, timeout_sec=2.0, min_asserts=5)
    assert res_fixed.unit_tests == orig_tests
    assert res_fixed.sandbox_round1["passed"] is True
    assert "return x * 2" in res_fixed.reference_solution
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_self_corrector.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/self_corrector.py`**

```python
from __future__ import annotations

from collections import Counter
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.ast_auditor import audit_synthesis_code
from src.synthesis.generator import parse_blind_solution_response
from src.synthesis.sandbox_runner import run_batch_in_sandbox, run_in_sandbox

REPAIR_SYSTEM_PROMPT = (
    "You are debugging a Python reference solution against a LOCKED unit test suite. "
    "Analyze the traceback carefully, fix the bug in the solution function ONLY, and explain the fix in 1-2 sentences "
    "followed by a single ```python ... ``` code block. "
    "Do NOT modify, weaken, or include unit tests in your code block; the original tests are locked and re-run verbatim."
)


def compose_test_script(solution_code: str, unit_tests: str) -> str:
    return f"{solution_code.strip()}\n\n{unit_tests.strip()}\n"


def run_round0_sandbox(
    records: list[SynthesisRecord],
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    max_workers: int = 8,
) -> dict[str, Any]:
    jobs = [(r.slot_id, compose_test_script(r.reference_solution, r.unit_tests)) for r in records]
    outcomes = run_batch_in_sandbox(jobs, timeout_sec=timeout_sec, max_output_bytes=max_output_bytes, max_workers=max_workers)
    err_counter: Counter[str] = Counter()
    passed = 0
    for r in records:
        out = outcomes[r.slot_id]
        r.tests_locked = True
        r.sandbox_round0 = out.to_dict()
        if out.passed:
            passed += 1
        elif out.error_type:
            err_counter[out.error_type] += 1
    return {"total": len(records), "passed": passed, "failed": len(records) - passed, "error_types": dict(err_counter)}


def build_repair_prompt(record: SynthesisRecord) -> str:
    err_type = record.sandbox_round0.get("error_type", "RuntimeError")
    stderr = record.sandbox_round0.get("stderr", "")
    return (
        f"Your previous implementation of `{record.entry_point}` failed the locked unit tests.\n\n"
        f"Problem:\n{record.problem_statement}\n\n"
        f"Previous Solution:\n```python\n{record.reference_solution}\n```\n\n"
        f"Failure ({err_type}):\n```text\n{stderr}\n```\n\n"
        f"Do NOT modify the tests. Return a concise explanation and the corrected ```python``` implementation of `{record.entry_point}`."
    )


def apply_locked_test_repair(
    record: SynthesisRecord,
    raw_repair_output: str | None,
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    min_asserts: int = 5,
) -> SynthesisRecord:
    """Re-verify repaired solution strictly against the immutable original record.unit_tests."""
    locked_tests = record.unit_tests
    record.tests_locked = True

    parsed = parse_blind_solution_response(raw_repair_output)
    if parsed is None:
        record.sandbox_round1 = {"passed": False, "error_type": "RepairParseError", "stderr": "Failed to extract Python code block"}
        return record

    new_solution = parsed["reference_solution"]
    re_audit = audit_synthesis_code(new_solution, locked_tests, entry_point=record.entry_point, min_asserts=min_asserts)
    if not re_audit["passed"]:
        record.sandbox_round1 = {
            "passed": False,
            "error_type": "RepairAuditFailed",
            "stderr": "; ".join(re_audit["reasons"]),
        }
        return record

    outcome = run_in_sandbox(compose_test_script(new_solution, locked_tests), timeout_sec=timeout_sec, max_output_bytes=max_output_bytes)
    record.sandbox_round1 = outcome.to_dict()
    if outcome.passed:
        record.reference_response = parsed["reference_response"]
        record.reference_solution = new_solution
        record.unit_tests = locked_tests
    return record
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_self_corrector.py -v
```
Expected: `1 passed`, ruff 0 errors.
Commit:
```powershell
git add src/synthesis/self_corrector.py tests/test_self_corrector.py
git commit -m "feat(synthesis): add locked-test Round 1 traceback self-correction loop"
```

---

### Task 6: CuratorKIT 低温 Fail-Closed 质量门控（`src/synthesis/quality_gate.py`）

**Files:**
- Create: `src/synthesis/quality_gate.py`
- Test: `tests/test_quality_gate.py`

- [x] **Step 1: 编写失败测试 `tests/test_quality_gate.py`（锁定 Fail-Closed 行为）**

```python
from __future__ import annotations

from src.common.schemas import SynthesisRecord
from src.synthesis.quality_gate import (
    GateConfig,
    build_quality_gate_prompt,
    evaluate_quality_gate_output,
)


def test_quality_gate_prompt_and_fail_closed_rules() -> None:
    rec = SynthesisRecord(
        slot_id="synth_00001",
        problem_statement="Implement `gcd(a, b)`.",
        entry_point="gcd",
        reference_solution="def gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)",
        unit_tests="assert gcd(6, 9) == 3",
    )
    prompt = build_quality_gate_prompt(rec)
    assert "gcd" in prompt and "assert gcd(6, 9) == 3" in prompt

    cfg = GateConfig(min_dim_score=3, min_total_score=15)

    # Pass: all >= 3 and sum = 17 >= 15
    ok = evaluate_quality_gate_output(
        '{"clarity": 4, "test_rigor": 4, "efficiency": 5, "style": 4, "reason": "Clear spec and rigorous assertions."}',
        cfg,
    )
    assert ok["passed"] is True
    assert ok["total_score"] == 17

    # Reject: total >= 15 (5+5+5+2=17) but one dimension < 3
    low_dim = evaluate_quality_gate_output(
        '{"clarity": 5, "test_rigor": 2, "efficiency": 5, "style": 5, "reason": "Tests do not match spec."}',
        cfg,
    )
    assert low_dim["passed"] is False

    # Reject: all >= 3 (3+3+4+4=14) but total < 15
    low_sum = evaluate_quality_gate_output(
        '{"clarity": 3, "test_rigor": 3, "efficiency": 4, "style": 4, "reason": "Mediocre overall."}',
        cfg,
    )
    assert low_sum["passed"] is False

    # Fail-Closed: malformed JSON or missing keys MUST be rejected
    assert evaluate_quality_gate_output("not valid json", cfg)["passed"] is False
    assert evaluate_quality_gate_output('{"clarity": 5, "style": 5}', cfg)["passed"] is False
    assert evaluate_quality_gate_output(None, cfg)["passed"] is False
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_quality_gate.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/quality_gate.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.generator import _extract_json_object

GATE_DIMENSIONS = ("clarity", "test_rigor", "efficiency", "style")

QUALITY_GATE_SYSTEM_PROMPT = (
    "You are a strict Fail-Closed CuratorKIT code synthesis auditor. "
    "Evaluate the Python problem, reference solution, and unit tests on 4 integer dimensions (1 to 5 each):\n"
    "1. clarity: Is the problem statement unambiguous and self-contained?\n"
    "2. test_rigor: Are the unit tests mathematically consistent with the problem statement and covering real edge cases (no hacked/trivial tests)?\n"
    "3. efficiency: Is the reference solution algorithmically sound without obvious performance flaws?\n"
    "4. style: Is the code idiomatic, clean, and well-structured?\n"
    'Respond ONLY with JSON: {"clarity": <1-5>, "test_rigor": <1-5>, "efficiency": <1-5>, "style": <1-5>, "reason": "<brief 1 sentence>"}.'
)


@dataclass
class GateConfig:
    min_dim_score: int = 3
    min_total_score: int = 15


def build_quality_gate_prompt(record: SynthesisRecord) -> str:
    return (
        f"Problem Statement:\n{record.problem_statement[:1800]}\n\n"
        f"Entry Point: `{record.entry_point}`\n\n"
        f"Reference Solution:\n```python\n{record.reference_solution[:2400]}\n```\n\n"
        f"Unit Tests:\n```python\n{record.unit_tests[:1800]}\n```\n\n"
        "Audit all 4 dimensions strictly and return JSON only."
    )


def evaluate_quality_gate_output(raw_text: str | None, config: GateConfig) -> dict[str, Any]:
    """Fail-Closed parser & decision gate: any parse failure, missing key, or out-of-range score rejects the sample."""
    obj = _extract_json_object(raw_text or "")
    if obj is None:
        return {"passed": False, "scores": {}, "total_score": 0, "reason": "fail_closed:json_parse_error"}

    scores: dict[str, int] = {}
    for dim in GATE_DIMENSIONS:
        if dim not in obj:
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:missing_{dim}"}
        try:
            val = int(obj[dim])
        except (TypeError, ValueError):
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:invalid_{dim}"}
        if not (1 <= val <= 5):
            return {"passed": False, "scores": {}, "total_score": 0, "reason": f"fail_closed:out_of_range_{dim}"}
        scores[dim] = val

    total = sum(scores.values())
    passed = all(v >= config.min_dim_score for v in scores.values()) and total >= config.min_total_score
    return {
        "passed": passed,
        "scores": scores,
        "total_score": total,
        "reason": str(obj.get("reason") or "").strip(),
    }
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_quality_gate.py -v
```
Expected: `1 passed`, ruff 0 errors.
Commit:
```powershell
git add src/synthesis/quality_gate.py tests/test_quality_gate.py
git commit -m "feat(synthesis): add CuratorKIT temperature-0 Fail-Closed 4D quality gate"
```

---

### Task 7: 跨池去重、EvalPlus 二次去污与 SFT/RL 物理互不相交切分（`src/synthesis/postprocess.py`）

**Files:**
- Create: `src/synthesis/postprocess.py`
- Test: `tests/test_synthesis_postprocess.py`

> **关键不变量**：
> 1. 合成池先内部语义去重（`cos >= 0.90`）；
> 2. 再仅与 Stage 1 **`real_clean_pool.parquet` 中的 11,870 个 ID** 对应的向量做跨池语义去重（`cos >= 0.90`，过滤掉 Stage 1 已淘汰样本，避免误杀合法合成题）；
> 3. 再复用 `src/curation/decontamination.py` 对 `HumanEval+` (164) + `MBPP+` (378) 做二次双模去污（**严格不触碰 `LiveCodeBench`**）；
> 4. 同时提供同口径对比工具 `compute_matched_pre_dedup_diversity`（门控后、去重前按相同样本数 `N` 对齐抽样），供 Simula 与 Naive Baseline 公平比较；
> 5. 最后按 `difficulty` 分层抽样切分为 `verifiable_sft`（1,000 条）与 `verifiable_rl_pool`（剩余全部），代码级硬断言 **`set(sft_ids).isdisjoint(set(rl_ids))`**。

- [x] **Step 1: 编写失败测试 `tests/test_synthesis_postprocess.py`**

```python
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common.io import save_embeddings_npz, save_parquet
from src.common.schemas import SynthesisRecord
from src.curation.decontamination import BenchmarkProblem
from src.synthesis.postprocess import (
    PostprocessConfig,
    compute_matched_pre_dedup_diversity,
    load_stage1_clean_embeddings,
    run_synthesis_postprocess,
    split_disjoint_sft_rl,
)


class ExactSynthEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            v = np.zeros(12, dtype=np.float32)
            tl = t.lower()
            if "two numbers closer" in tl:
                v[0] = 1.0
            elif "stage1 overlap" in tl:
                v[1] = 1.0
            elif "internal dup" in tl:
                v[2] = 1.0
            elif tl.startswith("unique_task_"):
                k = int(tl.split("_")[-1])
                v[3 + k] = 1.0
            else:
                v[11] = 1.0
            vecs.append(v)
        return np.asarray(vecs, dtype=np.float32)


def _rec(slot_id: str, stmt: str, difficulty: str = "medium") -> SynthesisRecord:
    return SynthesisRecord(
        slot_id=slot_id,
        difficulty=difficulty,
        problem_statement=stmt,
        entry_point="solve",
        reference_response="Explain.\n```python\ndef solve(x): return x\n```",
        reference_solution="def solve(x): return x",
        unit_tests="assert solve(1) == 1",
    )


def test_postprocess_dedups_internally_cross_pool_decontams_and_splits_disjoint(tmp_path: Path) -> None:
    benchmarks = [
        BenchmarkProblem(
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            entry_point="has_close_elements",
            prompt="Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]

    records = [
        _rec("r_dup_a", "internal dup problem variant A", "medium"),
        _rec("r_dup_b", "internal dup problem variant B", "medium"),
        _rec("r_cross", "stage1 overlap task description", "hard"),
        _rec("r_leak", "Check if in given list of numbers, are any two numbers closer to each other than given threshold.", "hard"),
    ]
    for i in range(6):
        records.append(_rec(f"r_clean_{i}", f"unique_task_{i}", "easy" if i == 0 else ("medium" if i < 4 else "hard")))

    stage1_embs_12 = {"s1_001": np.asarray([0.0, 1.0] + [0.0] * 10, dtype=np.float32)}
    cfg = PostprocessConfig(sft_split_size=3, seed=42)
    res = run_synthesis_postprocess(
        records=records,
        stage1_embeddings=stage1_embs_12,
        benchmarks=benchmarks,
        encoder=ExactSynthEncoder(),
        config=cfg,
        embedding_cache_path=tmp_path / "synth_embs.npz",
    )
    assert res.stats["internal_dedup_dropped"] == 1
    assert res.stats["cross_pool_dropped"] == 1
    assert res.stats["decontam_dropped"] == 1
    assert len(res.kept) == 7  # r_dup_a + 6 unique

    sft_ids = {r.slot_id for r in res.sft_records}
    rl_ids = {r.slot_id for r in res.rl_records}
    assert len(sft_ids) == 3
    assert len(rl_ids) == 4
    assert sft_ids.isdisjoint(rl_ids)


def test_split_disjoint_sft_rl_stratifies_by_difficulty() -> None:
    pool = (
        [_rec(f"e_{i}", f"e{i}", "easy") for i in range(10)]
        + [_rec(f"m_{i}", f"m{i}", "medium") for i in range(45)]
        + [_rec(f"h_{i}", f"h{i}", "hard") for i in range(45)]
    )
    sft, rl = split_disjoint_sft_rl(pool, sft_size=40, seed=42)
    assert len(sft) == 40 and len(rl) == 60
    assert {r.slot_id for r in sft}.isdisjoint({r.slot_id for r in rl})
    assert sum(1 for r in sft if r.difficulty == "easy") >= 3
    assert sum(1 for r in sft if r.difficulty == "hard") >= 15


def test_load_stage1_clean_embeddings_filters_dropped_ids_and_matched_diversity(tmp_path: Path) -> None:
    clean_pq = tmp_path / "real_clean_pool.parquet"
    emb_npz = tmp_path / "embeddings.npz"
    save_parquet(clean_pq, [{"id": "clean_1", "source": "a", "instruction": "q", "response": "r"}])
    save_embeddings_npz(
        emb_npz,
        {
            "clean_1": np.asarray([1.0, 0.0], dtype=np.float32),
            "dropped_1": np.asarray([0.0, 1.0], dtype=np.float32),
        },
    )
    filtered = load_stage1_clean_embeddings(clean_pq, emb_npz)
    assert set(filtered.keys()) == {"clean_1"}

    sim_vecs = np.eye(6, dtype=np.float32)
    naive_vecs = np.vstack([np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)] * 3)
    matched_n, sim_div, naive_div = compute_matched_pre_dedup_diversity(sim_vecs, naive_vecs, seed=42)
    assert matched_n == 3
    assert sim_div > naive_div
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_synthesis_postprocess.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/postprocess.py`**

```python
from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.common.io import load_embeddings_npz, read_parquet, save_embeddings_npz
from src.common.schemas import CodeSample, SynthesisRecord
from src.curation.decontamination import (
    BenchmarkProblem,
    DecontamConfig,
    run_dual_decontamination,
)
from src.curation.dedup import TextEncoder, mean_nearest_neighbor_distance


@dataclass
class PostprocessConfig:
    internal_semantic_threshold: float = 0.90
    cross_pool_semantic_threshold: float = 0.90
    decontam_ngram_n: int = 10
    decontam_semantic_threshold: float = 0.85
    sft_split_size: int = 1000
    seed: int = 42


@dataclass
class PostprocessResult:
    kept: list[SynthesisRecord]
    sft_records: list[SynthesisRecord]
    rl_records: list[SynthesisRecord]
    embeddings: dict[str, np.ndarray]
    stats: dict[str, Any]


def encode_synthesis_records_with_cache(
    records: list[SynthesisRecord],
    encoder: TextEncoder,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    cached = load_embeddings_npz(cache_path) if cache_path else {}
    missing = [r for r in records if r.slot_id not in cached]
    if missing:
        vecs = encoder.encode([r.problem_statement for r in missing])
        vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8, None)
        for r, v in zip(missing, vecs):
            cached[r.slot_id] = v.astype(np.float32)
        if cache_path:
            save_embeddings_npz(cache_path, cached)
    return {r.slot_id: cached[r.slot_id] for r in records}


def load_stage1_clean_embeddings(clean_pool_path: Path, emb_cache_path: Path) -> dict[str, np.ndarray]:
    """Load Stage 1 embeddings filtered strictly to IDs present in real_clean_pool.parquet."""
    if not clean_pool_path.exists() or not emb_cache_path.exists():
        return {}
    clean_ids = {str(r["id"]) for r in read_parquet(clean_pool_path) if "id" in r}
    all_embs = load_embeddings_npz(emb_cache_path)
    return {sid: vec for sid, vec in all_embs.items() if sid in clean_ids}


def compute_matched_pre_dedup_diversity(
    simula_vecs: np.ndarray,
    naive_vecs: np.ndarray,
    seed: int = 42,
) -> tuple[int, float, float]:
    """Compare pre-dedup semantic diversity at matched sample count N = min(len(simula), len(naive))."""
    n = min(len(simula_vecs), len(naive_vecs))
    if n < 2:
        return n, 0.0, 0.0
    rng = np.random.default_rng(seed)
    sim_sub = simula_vecs[rng.choice(len(simula_vecs), size=n, replace=False)] if len(simula_vecs) > n else simula_vecs
    naive_sub = naive_vecs[rng.choice(len(naive_vecs), size=n, replace=False)] if len(naive_vecs) > n else naive_vecs
    return n, round(mean_nearest_neighbor_distance(sim_sub), 4), round(mean_nearest_neighbor_distance(naive_sub), 4)


def split_disjoint_sft_rl(
    records: list[SynthesisRecord],
    sft_size: int,
    seed: int = 42,
) -> tuple[list[SynthesisRecord], list[SynthesisRecord]]:
    """Stratified disjoint split by difficulty so verifiable_sft and verifiable_rl_pool share zero problems."""
    if not records or sft_size <= 0:
        return [], list(records)
    if sft_size >= len(records):
        return list(records), []

    rng = random.Random(seed)
    by_diff: dict[str, list[SynthesisRecord]] = defaultdict(list)
    for r in records:
        by_diff[r.difficulty].append(r)

    total = len(records)
    sft: list[SynthesisRecord] = []
    remaining: list[SynthesisRecord] = []
    for diff in sorted(by_diff.keys()):
        group = list(by_diff[diff])
        rng.shuffle(group)
        quota = max(1, round(sft_size * (len(group) / total)))
        quota = min(quota, len(group))
        sft.extend(group[:quota])
        remaining.extend(group[quota:])

    if len(sft) > sft_size:
        rng.shuffle(sft)
        overflow = sft[sft_size:]
        sft = sft[:sft_size]
        remaining.extend(overflow)
    elif len(sft) < sft_size:
        rng.shuffle(remaining)
        need = sft_size - len(sft)
        sft.extend(remaining[:need])
        remaining = remaining[need:]

    sft_ids = {r.slot_id for r in sft}
    rl_ids = {r.slot_id for r in remaining}
    if not sft_ids.isdisjoint(rl_ids):
        raise RuntimeError("Disjoint SFT/RL split invariant violated")
    return sft, remaining


def run_synthesis_postprocess(
    records: list[SynthesisRecord],
    stage1_embeddings: dict[str, np.ndarray],
    benchmarks: list[BenchmarkProblem],
    encoder: TextEncoder,
    config: PostprocessConfig,
    embedding_cache_path: Path | None = None,
) -> PostprocessResult:
    if not records:
        return PostprocessResult(
            kept=[],
            sft_records=[],
            rl_records=[],
            embeddings={},
            stats={
                "input_count": 0,
                "internal_dedup_dropped": 0,
                "cross_pool_dropped": 0,
                "decontam_dropped": 0,
                "kept_count": 0,
                "sft_count": 0,
                "rl_count": 0,
                "diversity_after_postprocess": 0.0,
            },
        )

    emb_map = encode_synthesis_records_with_cache(records, encoder=encoder, cache_path=embedding_cache_path)
    vecs = np.vstack([emb_map[r.slot_id] for r in records]).astype(np.float32)

    # 1. Internal semantic dedup
    kept_idx: list[int] = []
    kept_mat = np.empty_like(vecs)
    n_kept = 0
    for idx in range(len(records)):
        v = vecs[idx]
        if n_kept > 0 and float(np.max(kept_mat[:n_kept] @ v)) >= config.internal_semantic_threshold:
            continue
        kept_idx.append(idx)
        kept_mat[n_kept] = v
        n_kept += 1
    internal_kept = [records[i] for i in kept_idx]
    internal_dropped = len(records) - len(internal_kept)

    # 2. Cross-pool semantic dedup against Stage 1 real_clean_pool embeddings
    cross_kept: list[SynthesisRecord] = []
    if stage1_embeddings and internal_kept:
        s1_mat = np.vstack(list(stage1_embeddings.values())).astype(np.float32)
        s1_mat = s1_mat / np.clip(np.linalg.norm(s1_mat, axis=1, keepdims=True), 1e-8, None)
        synth_mat = np.vstack([emb_map[r.slot_id] for r in internal_kept]).astype(np.float32)
        # Batched dot product to keep peak memory small
        batch = 512
        for start in range(0, len(internal_kept), batch):
            sub = synth_mat[start : start + batch]
            max_sims = np.max(sub @ s1_mat.T, axis=1)
            for offset, sim in enumerate(max_sims):
                if float(sim) < config.cross_pool_semantic_threshold:
                    cross_kept.append(internal_kept[start + offset])
    else:
        cross_kept = list(internal_kept)
    cross_dropped = len(internal_kept) - len(cross_kept)

    # 3. EvalPlus dual-mode decontamination (LiveCodeBench intentionally untouched)
    proxy_samples = [
        CodeSample(
            id=r.slot_id,
            source=r.mode,
            instruction=r.problem_statement,
            response=r.reference_response or r.reference_solution,
            extracted_code=r.reference_solution,
        )
        for r in cross_kept
    ]
    decontam_res = run_dual_decontamination(
        samples=proxy_samples,
        benchmarks=benchmarks,
        config=DecontamConfig(ngram_n=config.decontam_ngram_n, semantic_threshold=config.decontam_semantic_threshold),
        encoder=encoder,
        sample_embeddings={r.slot_id: emb_map[r.slot_id] for r in cross_kept},
    )
    kept_id_set = {s.id for s in decontam_res.kept}
    final_kept = [r for r in cross_kept if r.slot_id in kept_id_set]
    decontam_dropped = len(cross_kept) - len(final_kept)

    final_embs = {r.slot_id: emb_map[r.slot_id] for r in final_kept}
    final_div = mean_nearest_neighbor_distance(np.vstack([final_embs[r.slot_id] for r in final_kept])) if len(final_kept) >= 2 else 0.0

    # 4. Strict disjoint stratified split into verifiable_sft and verifiable_rl_pool
    sft_records, rl_records = split_disjoint_sft_rl(final_kept, sft_size=config.sft_split_size, seed=config.seed)

    stats = {
        "input_count": len(records),
        "internal_dedup_dropped": internal_dropped,
        "cross_pool_dropped": cross_dropped,
        "decontam_dropped": decontam_dropped,
        "decontam_ngram_hits": decontam_res.stats["ngram_hits"],
        "decontam_semantic_hits": decontam_res.stats["semantic_only_hits"],
        "kept_count": len(final_kept),
        "sft_count": len(sft_records),
        "rl_count": len(rl_records),
        "diversity_after_postprocess": round(final_div, 4),
    }
    return PostprocessResult(kept=final_kept, sft_records=sft_records, rl_records=rl_records, embeddings=final_embs, stats=stats)
```

- [x] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_synthesis_postprocess.py -v
```
Expected: `2 passed`, ruff 0 errors.
Commit:
```powershell
git add src/synthesis/postprocess.py tests/test_synthesis_postprocess.py
git commit -m "feat(synthesis): add cross-pool dedup, EvalPlus decontam, and disjoint SFT/RL stratified splitter"
```

---

### Task 8: 消融报告生成器、Stage 2 全链路 CLI 与断网端到端冒烟测试（`src/synthesis/report_writer.py`, `scripts/run_synthesis.py`）

**Files:**
- Create: `src/synthesis/report_writer.py`
- Create: `scripts/run_synthesis.py`
- Test: `tests/test_synthesis_e2e_smoke.py`

- [x] **Step 1: 编写断网端到端冒烟测试 `tests/test_synthesis_e2e_smoke.py`（Mock LLM + 真实本地 `-I` 沙盒执行 + 报告校验）**

```python
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.common.async_llm import LLMResponse
from src.curation.decontamination import BenchmarkProblem
from src.synthesis.report_writer import write_synthesis_ablation_report
from scripts.run_synthesis import SynthesisPipelineDeps, run_synthesis_pipeline


class ScriptedMockSynthesisBackend:
    """Deterministic mock backend covering Call 1 (problem+tests), Call 2 (blind solution), Round 1 repair, and CuratorKIT gate."""

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        if "problem author" in system_prompt:
            idx = int(item_id.split("_")[-1])
            fn = f"solve_{idx}"
            payload = {
                "problem_statement": f"Implement `{fn}(x: int) -> int` returning `x + {idx + 1}` for unique topic #{idx}.",
                "entry_point": fn,
                "unit_tests": "\n".join(f"assert {fn}({k}) == {k + idx + 1}" for k in range(6)),
            }
            return LLMResponse(text=json.dumps(payload), prompt_tokens=80, completion_tokens=60)

        if "senior Python engineer" in system_prompt:
            idx = int(item_id.split("_")[-1])
            fn = f"solve_{idx}"
            # Deliberately make odd-indexed slots fail Round 0 to exercise locked-test Round 1 self-correction
            delta = idx if idx % 2 == 1 else idx + 1
            text = f"Return x plus offset.\n```python\ndef {fn}(x: int) -> int:\n    return x + {delta}\n```"
            return LLMResponse(text=text, prompt_tokens=60, completion_tokens=40)

        if "debugging a Python reference solution" in system_prompt:
            idx = int(item_id.split("_")[-1])
            fn = f"solve_{idx}"
            text = f"Fixed off-by-one bug.\n```python\ndef {fn}(x: int) -> int:\n    return x + {idx + 1}\n```"
            return LLMResponse(text=text, prompt_tokens=90, completion_tokens=45)

        # CuratorKIT gate
        return LLMResponse(
            text='{"clarity": 5, "test_rigor": 4, "efficiency": 5, "style": 4, "reason": "Clean and verified."}',
            prompt_tokens=90,
            completion_tokens=30,
        )


class UniqueOrthogonalEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            vecs.append(rng.normal(size=16).astype(np.float32))
        return np.asarray(vecs, dtype=np.float32)


@pytest.mark.asyncio
async def test_stage2_e2e_pilot_pipeline_with_real_sandbox(tmp_path: Path) -> None:
    cfg = {
        "seed": 42,
        "work_dir": str(tmp_path / "work"),
        "report_dir": str(tmp_path / "reports"),
        "stage1_clean_pool": str(tmp_path / "missing_s1.parquet"),
        "stage1_embeddings_cache": str(tmp_path / "missing_s1.npz"),
        "embedding_model": "mock",
        "llm": {
            "api_base_url": "https://mock",
            "api_model": "mock",
            "concurrency": 4,
            "max_budget_rmb": 10.0,
            "generation_temperature": 0.7,
            "repair_temperature": 0.2,
            "gate_temperature": 0.0,
        },
        "planning": {
            "pilot_slots": 6,
            "target_final_samples": 2200,
            "min_kept_after_synthesis": 4,
            "sft_split_size": 3,
            "naive_baseline_slots": 2,
            "cross_branch_mix_ratio": 0.40,
            "difficulty_weights": {"easy": 0.10, "medium": 0.45, "hard": 0.45},
        },
        "ast_audit": {"min_assert_count": 5},
        "sandbox": {"timeout_sec": 2.0, "max_output_bytes": 4096, "max_workers": 2},
        "quality_gate": {"min_dim_score": 3, "min_total_score": 15},
        "postprocess": {
            "internal_semantic_threshold": 0.90,
            "cross_pool_semantic_threshold": 0.90,
            "decontam_ngram_n": 10,
            "decontam_semantic_threshold": 0.85,
        },
    }
    deps = SynthesisPipelineDeps(
        backend=ScriptedMockSynthesisBackend(),
        encoder=UniqueOrthogonalEncoder(),
        benchmarks=[BenchmarkProblem("HumanEval/0", "humaneval_plus", "has_close_elements", "Check close elements in list.")],
        stage1_embeddings={},
    )
    summary = await run_synthesis_pipeline(cfg=cfg, pilot_slots=6, num_slots_override=None, naive_slots_override=2, min_kept_override=None, deps=deps)
    assert summary["simula_round0_passed"] == 3
    assert summary["simula_round1_healed"] == 3
    assert summary["final_kept"] == 6
    assert summary["sft_count"] == 3
    assert summary["rl_count"] == 3
    assert summary["matched_diversity_n"] == 2
    assert (tmp_path / "work" / "verifiable_sft.jsonl").exists()
    assert (tmp_path / "work" / "verifiable_rl_pool.jsonl").exists()
    assert (tmp_path / "work" / "naive_baseline.jsonl").exists()
    report_text = (tmp_path / "reports" / "synthesis_ablation.md").read_text(encoding="utf-8")
    assert "Pilot 留存率标定" in report_text
    assert "自愈收益" in report_text
    assert "同口径语义多样性" in report_text
    assert "内部语义去重淘汰" in report_text
    assert write_synthesis_ablation_report is not None
```

- [x] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_synthesis_e2e_smoke.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/synthesis/report_writer.py` 与 `scripts/run_synthesis.py`**

`src/synthesis/report_writer.py`:
```python
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from src.common.schemas import SynthesisRecord
from src.synthesis.postprocess import PostprocessResult
from src.synthesis.taxonomy_planner import compute_recommended_slots


def _funnel_counts(records: list[SynthesisRecord]) -> dict[str, Any]:
    total = len(records)
    parsed = sum(1 for r in records if r.problem_statement and r.reference_solution and r.unit_tests)
    ast_ok = sum(1 for r in records if r.ast_audit.get("passed"))
    r0_ok = sum(1 for r in records if r.sandbox_round0.get("passed"))
    r1_healed = sum(1 for r in records if (not r.sandbox_round0.get("passed")) and r.sandbox_round1.get("passed"))
    exec_ok = r0_ok + r1_healed
    gate_ok = sum(1 for r in records if r.quality_gate.get("passed"))
    err_counter = Counter(
        r.sandbox_round0.get("error_type")
        for r in records
        if r.ast_audit.get("passed") and (not r.sandbox_round0.get("passed")) and r.sandbox_round0.get("error_type")
    )
    return {
        "total_slots": total,
        "parsed_ok": parsed,
        "ast_ok": ast_ok,
        "round0_passed": r0_ok,
        "round1_healed": r1_healed,
        "exec_passed": exec_ok,
        "gate_passed": gate_ok,
        "round0_pass_rate": (r0_ok / ast_ok) if ast_ok else 0.0,
        "post_heal_pass_rate": (exec_ok / ast_ok) if ast_ok else 0.0,
        "round0_errors": dict(err_counter),
    }


def write_synthesis_ablation_report(
    report_path: Path,
    simula_all: list[SynthesisRecord],
    simula_post: PostprocessResult,
    naive_all: list[SynthesisRecord],
    naive_post: PostprocessResult,
    matched_n: int,
    simula_matched_pre_div: float,
    naive_matched_pre_div: float,
    pilot_mode: bool,
    target_final_samples: int,
    llm_usage: dict[str, Any] | None = None,
    runtime_records: dict[str, dict[str, Any]] | None = None,
) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    s_stat = _funnel_counts(simula_all)
    n_stat = _funnel_counts(naive_all)
    s_ret = (len(simula_post.kept) / s_stat["total_slots"]) if s_stat["total_slots"] else 0.0
    n_ret = (len(naive_post.kept) / n_stat["total_slots"]) if n_stat["total_slots"] else 0.0
    s_dup_rate = (simula_post.stats["internal_dedup_dropped"] / simula_post.stats["input_count"]) if simula_post.stats["input_count"] else 0.0
    n_dup_rate = (naive_post.stats["internal_dedup_dropped"] / naive_post.stats["input_count"]) if naive_post.stats["input_count"] else 0.0
    rec_slots = compute_recommended_slots(target_final_samples, s_ret)

    lines = [
        "# Stage 2 可验证代码合成消融与审计报告\n",
        f"> 模式：`{'Pilot 标定模式' if pilot_mode else '全量合成模式'}` | 机制：盲写解耦双阶段生成 + 物理锁死单测自愈 (`tests_locked=True`) + CuratorKIT Fail-Closed 门控。\n",
        "## 1. 端到端合成漏斗与 Simula vs Naive 同口径消融\n",
        "| 指标 | Simula + 盲写解耦 | Naive Prompt Baseline |",
        "| :--- | ---: | ---: |",
        f"| 总槽位数 | {s_stat['total_slots']} | {n_stat['total_slots']} |",
        f"| 双阶段解析成功 | {s_stat['parsed_ok']} | {n_stat['parsed_ok']} |",
        f"| AST 反作弊审计通过 | {s_stat['ast_ok']} | {n_stat['ast_ok']} |",
        f"| 沙盒 Round 0 首轮通过 | {s_stat['round0_passed']} ({s_stat['round0_pass_rate']:.2%}) | {n_stat['round0_passed']} ({n_stat['round0_pass_rate']:.2%}) |",
        f"| 锁死单测 Round 1 自愈修复 | +{s_stat['round1_healed']} | +{n_stat['round1_healed']} |",
        f"| 自愈后总执行通过 | {s_stat['exec_passed']} ({s_stat['post_heal_pass_rate']:.2%}) | {n_stat['exec_passed']} ({n_stat['post_heal_pass_rate']:.2%}) |",
        f"| CuratorKIT 低温门控通过 | {s_stat['gate_passed']} | {n_stat['gate_passed']} |",
        f"| 内部语义去重淘汰 (`cos >= 0.90`) | {simula_post.stats['internal_dedup_dropped']} ({s_dup_rate:.2%}) | {naive_post.stats['internal_dedup_dropped']} ({n_dup_rate:.2%}) |",
        f"| 跨池去重 + EvalPlus 去污淘汰 | {simula_post.stats['cross_pool_dropped'] + simula_post.stats['decontam_dropped']} | {naive_post.stats['cross_pool_dropped'] + naive_post.stats['decontam_dropped']} |",
        f"| 最终净入库数（端到端净留存率） | {len(simula_post.kept)} ({s_ret:.2%}) | {len(naive_post.kept)} ({n_ret:.2%}) |",
        f"| 同口径语义多样性（门控后去重前，匹配 `N={matched_n}`） | `{simula_matched_pre_div:.4f}` | `{naive_matched_pre_div:.4f}` |",
        f"| 后处理最终多样性（去重去污后） | `{simula_post.stats['diversity_after_postprocess']:.4f}` | `{naive_post.stats['diversity_after_postprocess']:.4f}` |",
        "",
        "### Pilot 留存率标定与全量槽位反推",
        f"- **最终入库高纯度样本数**：`{len(simula_post.kept)}` / `{s_stat['total_slots']}`（端到端真实留存率 `r = {s_ret:.2%}`）",
        f"- **目标产出 `{target_final_samples}` 条建议全量槽位数**：`N = ceil({target_final_samples} / r) = {rec_slots}`",
        "",
        "## 2. 报错栈自愈收益与 Round 0 失败类型分布\n",
        f"- 首轮通过率 → 自愈后通过率：**`{s_stat['round0_pass_rate']:.2%}` → `{s_stat['post_heal_pass_rate']:.2%}`**（净增 `+{s_stat['post_heal_pass_rate'] - s_stat['round0_pass_rate']:.2%}`）",
        f"- Round 0 报错分布：`{s_stat['round0_errors']}`",
        "",
        "## 3. 跨池去重、EvalPlus 二次去污与 SFT/RL 物理切分\n",
    ]
    for k, v in simula_post.stats.items():
        lines.append(f"- **{k}**: `{v}`")

    diff_sft = Counter(r.difficulty for r in simula_post.sft_records)
    diff_rl = Counter(r.difficulty for r in simula_post.rl_records)
    lines.extend(
        [
            f"- **SFT 池难度分布 (`verifiable_sft.jsonl`)**: `{dict(diff_sft)}`",
            f"- **RL 池难度分布 (`verifiable_rl_pool.jsonl`)**: `{dict(diff_rl)}`",
            "- **SFT / RL 题目交集检查**: `0`（严格互不相交）",
        ]
    )

    if llm_usage:
        lines.append("\n## 4. API Token 消耗与预算统计\n")
        for stage_k, stat in llm_usage.items():
            lines.append(f"- **{stage_k}**: `{stat}`")

    if runtime_records:
        lines.append("\n## 5. 运行耗时与内存记录\n| 阶段 | 耗时 (s) | Python 峰值堆内存 (MB) |\n| :--- | ---: | ---: |")
        for k, v in runtime_records.items():
            lines.append(f"| `{k}` | {v['elapsed_sec']} | {v['peak_python_mb']} |")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
```

`scripts/run_synthesis.py`:
```python
from __future__ import annotations

import argparse
import asyncio
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.common.async_llm import AsyncBatchLLMRunner, LLMBackend, OpenAICompatibleBackend
from src.common.io import read_jsonl, write_jsonl
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.schemas import SynthesisRecord
from src.curation.decontamination import BenchmarkProblem, load_evalplus_benchmarks
from src.curation.dedup import SentenceTransformerEncoder, TextEncoder
from src.synthesis.ast_auditor import audit_synthesis_code
from src.synthesis.generator import (
    BLIND_SOLUTION_SYSTEM_PROMPT,
    PROBLEM_TEST_SYSTEM_PROMPT,
    build_blind_solution_prompt,
    build_problem_test_prompt,
    parse_blind_solution_response,
    parse_problem_and_tests,
)
from src.synthesis.postprocess import (
    PostprocessConfig,
    compute_matched_pre_dedup_diversity,
    encode_synthesis_records_with_cache,
    load_stage1_clean_embeddings,
    run_synthesis_postprocess,
)
from src.synthesis.quality_gate import (
    QUALITY_GATE_SYSTEM_PROMPT,
    GateConfig,
    build_quality_gate_prompt,
    evaluate_quality_gate_output,
)
from src.synthesis.report_writer import write_synthesis_ablation_report
from src.synthesis.self_corrector import (
    REPAIR_SYSTEM_PROMPT,
    apply_locked_test_repair,
    build_repair_prompt,
    run_round0_sandbox,
)
from src.synthesis.taxonomy_planner import SynthesisSlot, plan_naive_slots, plan_simula_slots


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


@dataclass
class SynthesisPipelineDeps:
    backend: LLMBackend
    encoder: TextEncoder
    benchmarks: list[BenchmarkProblem]
    stage1_embeddings: dict[str, np.ndarray]


async def _run_slot_group(
    slots: list[SynthesisSlot],
    group_name: str,
    work_dir: Path,
    cfg: dict[str, Any],
    runner: AsyncBatchLLMRunner,
    show_progress: bool = True,
) -> tuple[list[SynthesisRecord], dict[str, Any]]:
    llm_cfg = cfg["llm"]
    sb_cfg = cfg["sandbox"]
    min_asserts = int(cfg["ast_audit"]["min_assert_count"])
    gate_cfg = GateConfig(**cfg["quality_gate"])
    usage: dict[str, Any] = {}

    # Call 1: Problem statement + unit tests
    c1_out = work_dir / f"{group_name}_call1_problem_tests.jsonl"
    c1_items = [{"slot_id": s.slot_id, "user_prompt": build_problem_test_prompt(s)} for s in slots]
    usage[f"{group_name}_call1"] = await runner.run_batch(
        c1_items,
        output_path=c1_out,
        system_prompt=PROBLEM_TEST_SYSTEM_PROMPT,
        id_key="slot_id",
        temperature=float(llm_cfg["generation_temperature"]),
        show_progress=show_progress,
    )
    c1_map = {str(r["slot_id"]): parse_problem_and_tests(r.get("raw_output")) for r in read_jsonl(c1_out) if r.get("error") is None}

    records: list[SynthesisRecord] = []
    c2_items: list[dict[str, str]] = []
    for s in slots:
        rec = SynthesisRecord(
            slot_id=s.slot_id,
            mode=s.mode,
            taxonomy_path=s.taxonomy_path,
            mix_tag=s.mix_tag,
            difficulty=s.difficulty,
            tests_locked=True,
        )
        parsed = c1_map.get(s.slot_id)
        if parsed:
            rec.problem_statement = parsed["problem_statement"]
            rec.entry_point = parsed["entry_point"]
            rec.unit_tests = parsed["unit_tests"]
            c2_items.append({"slot_id": s.slot_id, "user_prompt": build_blind_solution_prompt(rec.problem_statement, rec.entry_point)})
        records.append(rec)

    # Call 2: Blind reference solution (strictly without unit_tests)
    c2_out = work_dir / f"{group_name}_call2_blind_solutions.jsonl"
    usage[f"{group_name}_call2"] = await runner.run_batch(
        c2_items,
        output_path=c2_out,
        system_prompt=BLIND_SOLUTION_SYSTEM_PROMPT,
        id_key="slot_id",
        temperature=float(llm_cfg["generation_temperature"]),
        show_progress=show_progress,
    )
    c2_map = {str(r["slot_id"]): parse_blind_solution_response(r.get("raw_output")) for r in read_jsonl(c2_out) if r.get("error") is None}

    ast_passed: list[SynthesisRecord] = []
    for rec in records:
        sol_parsed = c2_map.get(rec.slot_id)
        if not (rec.problem_statement and sol_parsed):
            rec.ast_audit = {"passed": False, "assert_count": 0, "reasons": ["parse_failed"]}
            continue
        rec.reference_response = sol_parsed["reference_response"]
        rec.reference_solution = sol_parsed["reference_solution"]
        rec.ast_audit = audit_synthesis_code(rec.reference_solution, rec.unit_tests, rec.entry_point, min_asserts=min_asserts)
        if rec.ast_audit["passed"]:
            ast_passed.append(rec)

    # Round 0 sandbox execution
    run_round0_sandbox(
        ast_passed,
        timeout_sec=float(sb_cfg["timeout_sec"]),
        max_output_bytes=int(sb_cfg["max_output_bytes"]),
        max_workers=int(sb_cfg["max_workers"]),
    )

    # Round 1 locked-test self-correction for Round 0 failures
    failed_r0 = [r for r in ast_passed if not r.sandbox_round0.get("passed")]
    if failed_r0:
        rep_out = work_dir / f"{group_name}_round1_repairs.jsonl"
        rep_items = [{"slot_id": r.slot_id, "user_prompt": build_repair_prompt(r)} for r in failed_r0]
        usage[f"{group_name}_repair"] = await runner.run_batch(
            rep_items,
            output_path=rep_out,
            system_prompt=REPAIR_SYSTEM_PROMPT,
            id_key="slot_id",
            temperature=float(llm_cfg["repair_temperature"]),
            show_progress=show_progress,
        )
        rep_map = {str(r["slot_id"]): r.get("raw_output") for r in read_jsonl(rep_out) if r.get("error") is None}
        for rec in failed_r0:
            apply_locked_test_repair(
                rec,
                rep_map.get(rec.slot_id),
                timeout_sec=float(sb_cfg["timeout_sec"]),
                max_output_bytes=int(sb_cfg["max_output_bytes"]),
                min_asserts=min_asserts,
            )

    # CuratorKIT temperature=0.0 Fail-Closed quality gate for execution-verified records
    exec_passed = [r for r in ast_passed if r.sandbox_round0.get("passed") or r.sandbox_round1.get("passed")]
    if exec_passed:
        gate_out = work_dir / f"{group_name}_quality_gate.jsonl"
        gate_items = [{"slot_id": r.slot_id, "user_prompt": build_quality_gate_prompt(r)} for r in exec_passed]
        usage[f"{group_name}_gate"] = await runner.run_batch(
            gate_items,
            output_path=gate_out,
            system_prompt=QUALITY_GATE_SYSTEM_PROMPT,
            id_key="slot_id",
            temperature=float(llm_cfg["gate_temperature"]),
            show_progress=show_progress,
        )
        gate_map = {str(r["slot_id"]): r.get("raw_output") for r in read_jsonl(gate_out) if r.get("error") is None}
        for rec in exec_passed:
            rec.quality_gate = evaluate_quality_gate_output(gate_map.get(rec.slot_id), gate_cfg)

    return records, usage


async def run_synthesis_pipeline(
    cfg: dict[str, Any],
    pilot_slots: int | None,
    num_slots_override: int | None,
    naive_slots_override: int | None,
    min_kept_override: int | None,
    deps: SynthesisPipelineDeps | None = None,
) -> dict[str, Any]:
    seed = int(cfg["seed"])
    set_seed(seed)
    work_dir = Path(cfg["work_dir"])
    report_dir = Path(cfg["report_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    timer = StageTimer()

    plan_cfg = cfg["planning"]
    pilot_mode = pilot_slots is not None
    n_simula = int(pilot_slots) if pilot_mode else int(num_slots_override or plan_cfg["pilot_slots"])
    n_naive = int(naive_slots_override) if naive_slots_override is not None else (min(20, n_simula) if pilot_mode else int(plan_cfg["naive_baseline_slots"]))

    llm_cfg = cfg["llm"]
    if deps is None:
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("Please set LLM_API_KEY, DEEPSEEK_API_KEY, or OPENAI_API_KEY.")
        api_base_url = os.getenv("LLM_API_BASE_URL") or os.getenv("OPENAI_BASE_URL") or llm_cfg["api_base_url"]
        api_model = os.getenv("LLM_API_MODEL") or llm_cfg["api_model"]
        backend: LLMBackend = OpenAICompatibleBackend(api_key=api_key, base_url=api_base_url, model=api_model)
        encoder: TextEncoder = SentenceTransformerEncoder(cfg["embedding_model"])
        benchmarks = load_evalplus_benchmarks()
        stage1_embeddings = load_stage1_clean_embeddings(
            clean_pool_path=Path(cfg["stage1_clean_pool"]),
            emb_cache_path=Path(cfg["stage1_embeddings_cache"]),
        )
        show_progress = True
    else:
        backend = deps.backend
        encoder = deps.encoder
        benchmarks = deps.benchmarks
        stage1_embeddings = deps.stage1_embeddings
        show_progress = False

    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=int(llm_cfg["concurrency"]),
        max_budget_rmb=float(llm_cfg["max_budget_rmb"]),
    )

    simula_slots = plan_simula_slots(
        num_slots=n_simula,
        mix_ratio=float(plan_cfg["cross_branch_mix_ratio"]),
        difficulty_weights=plan_cfg["difficulty_weights"],
        seed=seed,
    )
    naive_slots = plan_naive_slots(num_slots=n_naive, difficulty_weights=plan_cfg["difficulty_weights"], seed=seed)

    print(f"[Stage 2 - 1/3] Running Simula blind-decoupled synthesis ({n_simula} slots, pilot={pilot_mode}) ...", flush=True)
    with timer.track("1_simula_synthesis"):
        simula_all, simula_usage = await _run_slot_group(simula_slots, "simula", work_dir, cfg, runner, show_progress=show_progress)

    print(f"[Stage 2 - 2/3] Running Naive Prompt baseline ({n_naive} slots) ...", flush=True)
    with timer.track("2_naive_baseline"):
        naive_all, naive_usage = await _run_slot_group(naive_slots, "naive", work_dir, cfg, runner, show_progress=show_progress)

    simula_gated = [r for r in simula_all if r.quality_gate.get("passed")]
    naive_gated = [r for r in naive_all if r.quality_gate.get("passed")]

    print(f"[Stage 2 - 3/3] Postprocessing ({len(simula_gated)} gated -> dedup, cross-pool, EvalPlus decontam, SFT/RL split) ...", flush=True)
    with timer.track("3_postprocess_and_split"):
        pp_cfg = PostprocessConfig(
            internal_semantic_threshold=float(cfg["postprocess"]["internal_semantic_threshold"]),
            cross_pool_semantic_threshold=float(cfg["postprocess"]["cross_pool_semantic_threshold"]),
            decontam_ngram_n=int(cfg["postprocess"]["decontam_ngram_n"]),
            decontam_semantic_threshold=float(cfg["postprocess"]["decontam_semantic_threshold"]),
            sft_split_size=min(int(plan_cfg["sft_split_size"]), max(1, len(simula_gated) // 2)) if pilot_mode else int(plan_cfg["sft_split_size"]),
            seed=seed,
        )
        simula_emb_cache = work_dir / "synthesis_embeddings.npz"
        naive_emb_cache = work_dir / "naive_embeddings.npz"
        simula_pre_embs = encode_synthesis_records_with_cache(simula_gated, encoder=encoder, cache_path=simula_emb_cache) if simula_gated else {}
        naive_pre_embs = encode_synthesis_records_with_cache(naive_gated, encoder=encoder, cache_path=naive_emb_cache) if naive_gated else {}
        matched_n, simula_matched_pre_div, naive_matched_pre_div = compute_matched_pre_dedup_diversity(
            np.vstack([simula_pre_embs[r.slot_id] for r in simula_gated]) if simula_gated else np.zeros((0, 0), dtype=np.float32),
            np.vstack([naive_pre_embs[r.slot_id] for r in naive_gated]) if naive_gated else np.zeros((0, 0), dtype=np.float32),
            seed=seed,
        )

        post_res = run_synthesis_postprocess(
            records=simula_gated,
            stage1_embeddings=stage1_embeddings,
            benchmarks=benchmarks,
            encoder=encoder,
            config=pp_cfg,
            embedding_cache_path=simula_emb_cache,
        )
        naive_pp_cfg = PostprocessConfig(
            internal_semantic_threshold=pp_cfg.internal_semantic_threshold,
            cross_pool_semantic_threshold=pp_cfg.cross_pool_semantic_threshold,
            decontam_ngram_n=pp_cfg.decontam_ngram_n,
            decontam_semantic_threshold=pp_cfg.decontam_semantic_threshold,
            sft_split_size=0,
            seed=seed,
        )
        naive_post = run_synthesis_postprocess(
            records=naive_gated,
            stage1_embeddings=stage1_embeddings,
            benchmarks=benchmarks,
            encoder=encoder,
            config=naive_pp_cfg,
            embedding_cache_path=naive_emb_cache,
        )

    min_kept = min_kept_override if min_kept_override is not None else int(plan_cfg["min_kept_after_synthesis"])
    if (not pilot_mode) and len(post_res.kept) < min_kept:
        raise RuntimeError(f"Synthesis output volume assertion failed: kept {len(post_res.kept)} < min_kept {min_kept}")

    sft_path = work_dir / "verifiable_sft.jsonl"
    rl_path = work_dir / "verifiable_rl_pool.jsonl"
    naive_path = work_dir / "naive_baseline.jsonl"
    all_path = work_dir / "simula_all_records.jsonl"
    write_jsonl(sft_path, [r.model_dump() for r in post_res.sft_records])
    write_jsonl(rl_path, [r.model_dump() for r in post_res.rl_records])
    write_jsonl(naive_path, [r.model_dump() for r in naive_post.kept])
    write_jsonl(all_path, [r.model_dump() for r in simula_all])

    all_usage = {**simula_usage, **naive_usage}
    report_path = write_synthesis_ablation_report(
        report_path=report_dir / "synthesis_ablation.md",
        simula_all=simula_all,
        simula_post=post_res,
        naive_all=naive_all,
        naive_post=naive_post,
        matched_n=matched_n,
        simula_matched_pre_div=simula_matched_pre_div,
        naive_matched_pre_div=naive_matched_pre_div,
        pilot_mode=pilot_mode,
        target_final_samples=int(plan_cfg["target_final_samples"]),
        llm_usage=all_usage,
        runtime_records=timer.records,
    )
    write_manifest(
        work_dir / "stage2_manifest.json",
        stage="stage2_synthesis_pilot" if pilot_mode else "stage2_synthesis_full",
        config=cfg,
        outputs={
            "verifiable_sft": sft_path,
            "verifiable_rl_pool": rl_path,
            "naive_baseline": naive_path,
            "synthesis_ablation": report_path,
        },
        metrics={
            "postprocess": post_res.stats,
            "naive_postprocess": naive_post.stats,
            "matched_diversity": {"n": matched_n, "simula_pre_dedup": simula_matched_pre_div, "naive_pre_dedup": naive_matched_pre_div},
            "llm_usage": all_usage,
            "runtime": timer.records,
        },
    )
    summary = {
        "pilot_mode": pilot_mode,
        "simula_slots": len(simula_all),
        "simula_round0_passed": sum(1 for r in simula_all if r.sandbox_round0.get("passed")),
        "simula_round1_healed": sum(1 for r in simula_all if (not r.sandbox_round0.get("passed")) and r.sandbox_round1.get("passed")),
        "simula_gated": len(simula_gated),
        "final_kept": len(post_res.kept),
        "sft_count": len(post_res.sft_records),
        "rl_count": len(post_res.rl_records),
        "matched_diversity_n": matched_n,
        "report_path": str(report_path),
    }
    print(f"Done! Stage 2 summary: {summary}", flush=True)
    return summary


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Run Stage 2 Verifiable Code Synthesis Engine")
    parser.add_argument("--config", type=Path, default=Path("configs/synthesis.yaml"))
    parser.add_argument("--pilot", type=int, default=None, help="Run Pilot retention calibration with N slots (e.g. --pilot 100)")
    parser.add_argument("--num-slots", type=int, default=None, help="Full-run Simula slot count calibrated from Pilot")
    parser.add_argument("--naive-slots", type=int, default=None, help="Override Naive baseline slot count")
    parser.add_argument("--work-dir", type=Path, default=None, help="Override work_dir from config")
    parser.add_argument("--report-dir", type=Path, default=None, help="Override report_dir from config")
    parser.add_argument("--min-kept", type=int, default=None, help="Override hard minimum output assertion")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.work_dir is not None:
        cfg["work_dir"] = str(args.work_dir)
    if args.report_dir is not None:
        cfg["report_dir"] = str(args.report_dir)

    if args.pilot is None and args.num_slots is None:
        raise SystemExit("Please specify either --pilot <N> (recommended first) or --num-slots <N>.")

    asyncio.run(
        run_synthesis_pipeline(
            cfg=cfg,
            pilot_slots=args.pilot,
            num_slots_override=args.num_slots,
            naive_slots_override=args.naive_slots,
            min_kept_override=args.min_kept,
        )
    )


if __name__ == "__main__":
    main()
```

- [x] **Step 4: 运行全套测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest -v --durations=10
E:\Anaconda\envs\cde-data\python.exe scripts/run_synthesis.py --help
```
Expected: 全套 Stage 1 + Stage 2 单元测试与端到端冒烟测试全部通过（`< 5s` 级别执行），`ruff` 0 errors。
Commit:
```powershell
git add src/synthesis/report_writer.py scripts/run_synthesis.py tests/test_synthesis_e2e_smoke.py
git commit -m "feat(synthesis): add ablation report writer, Pilot/full CLI, and offline e2e sandbox smoke test"
```

---

## 自检核对清单（Spec Coverage & Consistency）

1. **Spec 5.1（异步并发与成本守护）**：由 Task 0 + `src/common/async_llm.py` 跨批次累计账本覆盖（`concurrency=20`、`slot_id` 级断点续传、全流程共享 RMB 预算熔断）。
2. **Spec 5.2（Pilot 标定 + Simula 3×27 + 40% Mix + 10/45/45 + SFT/RL 物理切分）**：由 Task 1（`taxonomy_planner.py`）、Task 7（`split_disjoint_sft_rl`）、Task 8（`--pilot 100` 与 `compute_recommended_slots`）完整覆盖。
3. **Spec 5.3（盲写解耦 + AST 反作弊 + 锁死单测沙盒自愈 + CuratorKIT 低温 Fail-Closed + 跨池去重 + EvalPlus 二次去污）**：由 Task 2~7 完整覆盖，并配有仅剥离顶层 `assert`、禁 `pytest`/`try-except`、仅对齐 `real_clean_pool` IDs 跨池去重、Simula vs Naive 同口径多样性/重复率对比、零交集切分回归单测。
4. **Stage 2 实施完成后建议执行路径**：先跑 `python scripts/run_synthesis.py --pilot 100 --work-dir data/synth_pilot --report-dir reports_pilot`，根据实测端到端留存率 $r$ 与 `dfmodel` 实际 Token 消耗动态确定全量 `--num-slots` 后再跑全量。
