# Stage 1: 代码语料治理引擎（Repository Scaffold + Common + Curation）实施计划

> **Status:** ✅ COMPLETED (2026-11-29) — Task 1 ~ Task 9 已全部按 TDD 实现并通过 `ruff` + 13 项离线 `pytest`，同时已完成 60,000 条真实三源全量运行（`27,258` 条纯 Python 脏池、`11,870` 条去污精筛池、`2,000/2,000` 教师 OOF CV Spearman=`0.4054`，4 份正式报告已提交入库 `3515fcb`）。  
> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 搭建独立 Git 仓库 `code-data-engine`（关联 `https://github.com/wty336/code-data-engine.git`，含 MIT `LICENSE` 与 GitHub Actions CI），实现公共工程原语（Schema、JSONL/Parquet IO、异步高并发断点续传 LLM 客户端、Token 统计、阶段计时/内存监控）以及完整的 Stage 1 上游代码语料治理引擎（容错多源加载 ~140K 扫描 + 离线 Fixture 兜底、Step 1 粗筛深拷贝快照纯 Python 原始脏池 `raw_python_dirty_pool.parquet` 供 `Exp 1 / Exp 1'` 无语言混杂抽样、代码专用 AST 清洗漏斗、变量名无关 256-perm MinHash + 缓存化语义三级去重、分层抽样与无 in-sample 泄漏的质量分类器蒸馏、EvalPlus 双模去污与阈值敏感性扫描、硬性产出量断言及 4 份量化审计报告）。

**Architecture:** 采用 Core 零重依赖内核分层架构。本计划（Milestone 1 / 第 1 周）交付纯 CPU 内核 `src/common/` 与 `src/curation/`，句向量统一按 `sample.id` 建立 `dict[str, np.ndarray]` 索引并持久化为 `embeddings.npz` 缓存（彻底消除顺序耦合与重复编码耗时），所有离线测试 `< 5s` 通过 CI。Stage 2（Pilot 标定 + 盲写解耦与物理锁死单测自愈合成 + SFT/RL 互不相交切分）与 Stage 3（单卡 A800 全程 bf16 严格因果消融 + Bootstrap CI/McNemar + LiveCodeBench Functional Holdout + 纯二元执行奖励 GRPO）作为 Milestone 2/3 衔接；`OpenDCAI/DataFlow` 适配层作为 Optional 扩展放在 Milestone 3 之后不卡主链路。

**Tech Stack:** Python 3.10/3.11 (conda `cde-data`), `pydantic`, `pyyaml`, `pandas`, `pyarrow`, `numpy`, `datasets`, `transformers`, `datasketch`, `sentence-transformers`, `scikit-learn`, `lightgbm`, `scipy`, `openai`, `tenacity`, `tqdm`, `pytest`, `pytest-asyncio`.

---

## 文件结构总览（Milestone 1）

```text
code-data-engine/
├── .github/workflows/ci.yml             # GitHub Actions 离线 pytest CI
├── .gitignore
├── LICENSE                              # MIT License
├── pyproject.toml                       # 依赖分层：default(CPU核) / [dev] / [gpu] / [dataflow]
├── README.md                            # 项目主页骨架（含 CI Badge）
├── configs/
│   └── curation.yaml                    # Stage 1 全量参数（256-perm、敏感性阈值、最低产出断言等）
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── __init__.py
│   │   ├── schemas.py                   # CodeSample / SynthesisRecord
│   │   ├── io.py                        # 流式 JSONL、断点 ID 索引、Parquet、embeddings.npz 按 ID 缓存
│   │   ├── token_utils.py               # Qwen3-4B-Base Tokenizer 封装与离线回退
│   │   ├── repro.py                     # Seed、SHA-256、StageTimer(耗时+内存) 与 Manifest
│   │   └── async_llm.py                 # 异步并发、Semaphore、tenacity 退避、断点续传、预算熔断
│   └── curation/
│       ├── __init__.py
│       ├── loader.py                    # 缓存优先 + 重试多源加载 + 离线 Fixture + Exp1/Exp1' 脏基线切分
│       ├── cleaning_funnel.py           # 6 道代码专用防误杀算子 + 淘汰抽样审计池
│       ├── dedup.py                     # L1 SHA-256 + L2 变量名归一化 256-perm MinHash + L3 缓存化语义去重与敏感性表
│       ├── decontamination.py           # HumanEval+ / MBPP+ 10-gram + 语义双模去污与阈值敏感性表
│       ├── quality_classifier.py        # 分层抽样 + 无 in-sample 泄漏(OOF拼接) LightGBM/Ridge 5 折 CV
│       └── report_writer.py             # 自动生成 4 份含阈值敏感性与耗时日志的 Stage 1 报告
├── scripts/
│   └── run_curation.py                  # Stage 1 CLI（支持 --offline-fixture / --offline-mock / --min-kept 硬断言）
└── tests/
    ├── fixtures/
    │   └── offline_code_samples.jsonl   # 28 条精心构造的离线断网测试语料（覆盖好样本/坏样本/重复/泄露）
    ├── test_common.py
    ├── test_async_llm.py
    ├── test_loader.py
    ├── test_cleaning_funnel.py
    ├── test_dedup.py
    ├── test_decontamination.py
    ├── test_quality_classifier.py
    └── test_curation_e2e_smoke.py
```

---

### Task 1: 仓库脚手架、GitHub CI、MIT LICENSE、分层依赖与离线 Fixture

**Files:**
- Create: `.gitignore`
- Create: `LICENSE`
- Create: `.github/workflows/ci.yml`
- Create: `pyproject.toml`
- Create: `configs/curation.yaml`
- Create: `README.md`
- Create: `src/__init__.py`, `src/common/__init__.py`, `src/curation/__init__.py`
- Create: `tests/fixtures/offline_code_samples.jsonl`

- [x] **Step 1: 创建 `.gitignore`, `LICENSE`, `.github/workflows/ci.yml`, `pyproject.toml`**

`.gitignore`:
```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
*.egg-info/
dist/
build/
.env
data/raw/
data/curated/*.parquet
data/curated/*.jsonl
data/curated/*.npz
data/synthesized/*.jsonl
data/formatted/*.jsonl
checkpoints/
outputs/
*.log
```

`LICENSE`: 标准 MIT License（年份 2026，作者 `wty336`）。

`.github/workflows/ci.yml`:
```yaml
name: CI

on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - name: Install core and dev dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -e ".[dev]"
      - name: Run offline unit and smoke tests
        run: pytest -v --durations=10
```

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "code-data-engine"
version = "0.1.0"
description = "End-to-end Python code corpus curation, verifiable synthesis, and EvalPlus/LiveCodeBench closed-loop post-training engine."
readme = "README.md"
license = {text = "MIT"}
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.7,<3.0",
    "pyyaml>=6.0",
    "pandas>=2.1",
    "pyarrow>=15.0",
    "numpy>=1.26",
    "datasets>=2.19",
    "transformers>=4.51",
    "datasketch>=1.6.5",
    "sentence-transformers>=3.0",
    "scikit-learn>=1.4",
    "lightgbm>=4.3",
    "scipy>=1.12",
    "openai>=1.40",
    "tenacity>=8.3",
    "tqdm>=4.66",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "ruff>=0.6",
]
dataflow = [
    "open-dataflow>=0.1.0",
]
gpu = [
    "evalplus>=0.3.1",
    "lm-eval>=0.4.7",
    "trl>=0.15.0",
    "peft>=0.14.0",
    "accelerate>=1.3.0",
]

[tool.setuptools.packages.find]
where = ["."]
include = ["src*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
asyncio_mode = "auto"
```

- [x] **Step 2: 创建 `configs/curation.yaml`（含 256-perm MinHash、敏感性扫描阈值、Exp 1/1' 脏基线与硬产出断言）**

```yaml
seed: 42
tokenizer_name: "Qwen/Qwen3-4B-Base"
embedding_model: "BAAI/bge-small-en-v1.5"
work_dir: "data/curated"
report_dir: "reports"
min_kept_after_curation: 4000

sources:
  - name: "code_alpaca"
    hf_path: "sahil2801/CodeAlpaca-20k"
    split: "train"
    sample_size: 20000
    instruction_col: "instruction"
    input_col: "input"
    output_col: "output"
  - name: "evol_instruct_code"
    hf_path: "nickrosh/Evol-Instruct-Code-80k-v1"
    split: "train"
    sample_size: 60000
    instruction_col: "instruction"
    input_col: null
    output_col: "output"
  - name: "magicoder_oss"
    hf_path: "ise-uiuc/Magicoder-OSS-Instruct-75K"
    split: "train"
    sample_size: 60000
    instruction_col: "problem"
    input_col: null
    output_col: "solution"

# Sampled strictly from raw_python_dirty_pool (after Step 1 Python language filter, before AST/dedup/classifier/PII)
exp1_raw_baseline_size: 8000
exp1_prime_raw_baseline_size: 2000

cleaning:
  min_prompt_tokens: 10
  min_response_tokens: 20
  max_total_tokens: 2048
  min_effective_code_lines: 3
  max_line_5gram_dup_ratio: 0.35
  audit_samples_per_rule: 10

dedup:
  minhash_num_perm: 256
  minhash_shingle_k: 5
  minhash_threshold: 0.80
  semantic_threshold: 0.90
  sensitivity_thresholds: [0.85, 0.88, 0.90, 0.92, 0.95]

classifier:
  teacher_sample_size: 2000
  api_base_url: "https://api.deepseek.com/v1"
  api_model: "deepseek-chat"
  concurrency: 20
  max_budget_rmb: 10.0
  min_predicted_score: 2.5
  drop_bottom_quantile: 0.30
  cv_folds: 5

decontamination:
  ngram_n: 10
  semantic_threshold: 0.85
  sensitivity_thresholds: [0.75, 0.80, 0.85, 0.90]
  top_k_audit: 15
```

- [x] **Step 3: 创建包初始化文件、初始 `README.md`、离线 Fixture 并初始化 conda 环境与 Git**

在 `tests/fixtures/offline_code_samples.jsonl` 中写入 28 条精心构造的离线样例（覆盖 3 个来源、`code_alpaca`/`evol_instruct_code`/`magicoder_oss`，包含合法多样 Python——确保不少于 10 条满足默认 Token 长度阈值且涵盖有效代码行 3~4 行与 ≥5 行的梯度样本以支撑 `--offline-mock` 全流程 5 折 CV、混合 `bash`+无标签 Python 块、JS 样本、语法错误、空壳 `pass`、AI 拒答、PII 密钥、变量重命名重复代码、语义近重复以及 1 条故意模拟 HumanEval/0 泄露的样本）。

运行初始化命令：
```powershell
cd e:\研究生\训练数据学习\code-data-engine
conda create -n cde-data python=3.10 -y
conda run -n cde-data pip install -e ".[dev]"
git init -b main
git remote add origin https://github.com/wty336/code-data-engine.git
git add .gitignore LICENSE .github/ pyproject.toml configs/curation.yaml README.md src/ tests/fixtures/ docs/
git commit -m "chore: initialize code-data-engine repo with CI, MIT license, and revised design spec"
```
Expected: `conda run -n cde-data pytest --version` 输出 pytest 8.x，`git log -1` 显示首次提交。

---

### Task 2: `src/common/` 公共工程原语（Schema、IO + 按 ID 的 Embedding 缓存、Token 统计、计时/Manifest）

**Files:**
- Create: `src/common/schemas.py`
- Create: `src/common/io.py`
- Create: `src/common/token_utils.py`
- Create: `src/common/repro.py`
- Test: `tests/test_common.py`

- [x] **Step 1: 编写失败测试 `tests/test_common.py`**

```python
from __future__ import annotations

from pathlib import Path
import numpy as np
from src.common.schemas import CodeSample
from src.common.io import (
    append_jsonl,
    load_completed_ids,
    load_embeddings_npz,
    read_jsonl,
    read_parquet,
    save_embeddings_npz,
    save_parquet,
)
from src.common.token_utils import TokenCounter
from src.common.repro import StageTimer, sha256_file, write_manifest


def test_jsonl_parquet_and_embedding_cache_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "samples.jsonl"
    s1 = CodeSample(id="a1", source="code_alpaca", instruction="sum two ints", response="def f(a,b): return a+b")
    s2 = CodeSample(id="a2", source="evol_instruct_code", instruction="reverse str", response="def g(s): return s[::-1]")
    append_jsonl(p, s1.model_dump())
    append_jsonl(p, s2.model_dump())
    append_jsonl(p, {"id": "a_err", "error": "timeout", "raw_output": None})
    assert load_completed_ids(p, key="id") == {"a1", "a2"}
    assert load_completed_ids(p, key="id", skip_errors=False) == {"a1", "a2", "a_err"}
    assert len(read_jsonl(p)) == 3

    pq = tmp_path / "pool.parquet"
    save_parquet(pq, [s1.model_dump(), s2.model_dump()])
    loaded = read_parquet(pq)
    assert [r["id"] for r in loaded] == ["a1", "a2"]

    emb_path = tmp_path / "embeddings.npz"
    embs = {"a1": np.asarray([1.0, 0.0], dtype=np.float32), "a2": np.asarray([0.0, 1.0], dtype=np.float32)}
    save_embeddings_npz(emb_path, embs)
    loaded_embs = load_embeddings_npz(emb_path)
    assert set(loaded_embs.keys()) == {"a1", "a2"}
    assert np.allclose(loaded_embs["a1"], embs["a1"])


def test_token_counter_timer_and_manifest(tmp_path: Path) -> None:
    counter = TokenCounter(tokenizer_name=None)
    assert counter.count("def add(a, b):\n    return a + b") > 0

    timer = StageTimer()
    with timer.track("step_a"):
        _ = sum(range(1000))
    assert "step_a" in timer.records
    assert timer.records["step_a"]["elapsed_sec"] >= 0.0

    data_file = tmp_path / "a.txt"
    data_file.write_text("hello", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    write_manifest(manifest_path, stage="test", config={"seed": 42}, outputs={"a": data_file}, metrics={"runtime": timer.records})
    assert manifest_path.exists()
    assert len(sha256_file(data_file)) == 64
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_common.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `schemas.py`, `io.py`, `token_utils.py`, `repro.py`**

`src/common/schemas.py`:
```python
from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class CodeSample(BaseModel):
    id: str
    source: str
    instruction: str
    response: str
    extracted_code: str = ""
    prompt_tokens: int = 0
    response_tokens: int = 0
    quality_score: float | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


class SynthesisRecord(BaseModel):
    slot_id: str
    mode: str = "simula_xcoder"
    taxonomy_path: str = ""
    mix_tag: str | None = None
    difficulty: str = "medium"
    problem_statement: str = ""
    entry_point: str = ""
    reference_response: str = ""
    reference_solution: str = ""
    unit_tests: str = ""
    tests_locked: bool = True
    ast_audit: dict[str, Any] = Field(default_factory=dict)
    sandbox_round0: dict[str, Any] = Field(default_factory=dict)
    sandbox_round1: dict[str, Any] = Field(default_factory=dict)
    quality_gate: dict[str, Any] = Field(default_factory=dict)
```

`src/common/io.py`:
```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable
import numpy as np
import pandas as pd


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_completed_ids(path: Path, key: str = "id", skip_errors: bool = True) -> set[str]:
    ids: set[str] = set()
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if key in obj:
                    if skip_errors and obj.get("error") is not None:
                        continue
                    ids.add(str(obj[key]))
            except json.JSONDecodeError:
                continue
    return ids


def save_parquet(path: Path, records: list[dict[str, Any]]) -> None:
    ensure_parent(path)
    df = pd.DataFrame(records)
    if "meta" in df.columns:
        df["meta"] = df["meta"].apply(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else (x or "{}"))
    df.to_parquet(path, index=False)


def read_parquet(path: Path) -> list[dict[str, Any]]:
    df = pd.read_parquet(path)
    rows = df.to_dict(orient="records")
    for r in rows:
        if isinstance(r.get("meta"), str):
            try:
                r["meta"] = json.loads(r["meta"])
            except json.JSONDecodeError:
                r["meta"] = {}
    return rows


def save_embeddings_npz(path: Path, embeddings: dict[str, np.ndarray]) -> None:
    ensure_parent(path)
    ids = np.asarray(list(embeddings.keys()), dtype=object)
    mat = np.vstack([embeddings[k] for k in embeddings.keys()]).astype(np.float32) if embeddings else np.zeros((0, 0), dtype=np.float32)
    np.savez_compressed(path, ids=ids, vectors=mat)


def load_embeddings_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=True)
    ids = data["ids"]
    vecs = data["vectors"]
    return {str(ids[i]): np.asarray(vecs[i], dtype=np.float32) for i in range(len(ids))}
```

`src/common/token_utils.py`:
```python
from __future__ import annotations

import re
from typing import Any


class TokenCounter:
    """Count tokens using Hugging Face AutoTokenizer (Qwen/Qwen3-4B-Base) with regex fallback for offline unit tests."""

    def __init__(self, tokenizer_name: str | None = "Qwen/Qwen3-4B-Base") -> None:
        self.tokenizer_name = tokenizer_name
        self._tokenizer: Any = None
        if tokenizer_name:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=False)

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False))
        return len(re.findall(r"\w+|[^\w\s]", text))
```

`src/common/repro.py`:
```python
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import time
import tracemalloc
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


class StageTimer:
    """Tracks per-stage wall-clock runtime and Python peak heap memory."""

    def __init__(self) -> None:
        self.records: dict[str, dict[str, float]] = {}

    @contextmanager
    def track(self, name: str) -> Iterator[None]:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            self.records[name] = {
                "elapsed_sec": round(elapsed, 3),
                "peak_python_mb": round(peak_bytes / (1024 * 1024), 2),
            }


def write_manifest(path: Path, stage: str, config: dict[str, Any], outputs: dict[str, Path], metrics: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": stage,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "config": config,
        "outputs": {k: {"path": str(v), "sha256": sha256_file(v) if v.exists() else None} for k, v in outputs.items()},
        "metrics": metrics or {},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_common.py -v`
Expected: `2 passed`.
Commit:
```powershell
git add src/common/ tests/test_common.py
git commit -m "feat(common): add schemas, JSONL/Parquet/NPZ IO, token counter, stage timer, and manifest"
```

---

### Task 3: 异步高并发断点续传 LLM 客户端（`src/common/async_llm.py`）

**Files:**
- Create: `src/common/async_llm.py`
- Test: `tests/test_async_llm.py`

- [x] **Step 1: 编写失败测试 `tests/test_async_llm.py`**

```python
from __future__ import annotations

from pathlib import Path
import pytest
from src.common.async_llm import AsyncBatchLLMRunner, BudgetExceededError, LLMResponse


class FlakyMockBackend:
    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        self.calls[item_id] = self.calls.get(item_id, 0) + 1
        if item_id == "item_2" and self.calls[item_id] == 1:
            raise RuntimeError("429 Too Many Requests")
        return LLMResponse(text=f'{{"id": "{item_id}", "score": 4}}', prompt_tokens=100, completion_tokens=50)


@pytest.mark.asyncio
async def test_async_runner_retries_and_resumes(tmp_path: Path) -> None:
    out_file = tmp_path / "out.jsonl"
    backend = FlakyMockBackend()
    runner = AsyncBatchLLMRunner(backend=backend, concurrency=2, max_budget_rmb=10.0)
    items = [
        {"id": "item_1", "user_prompt": "p1"},
        {"id": "item_2", "user_prompt": "p2"},
    ]
    stats1 = await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats1["processed"] == 2
    assert backend.calls["item_2"] == 2

    items2 = items + [{"id": "item_3", "user_prompt": "p3"}]
    stats2 = await runner.run_batch(items=items2, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats2["skipped"] == 2
    assert stats2["processed"] == 1


@pytest.mark.asyncio
async def test_async_runner_budget_guard(tmp_path: Path) -> None:
    out_file = tmp_path / "budget.jsonl"
    backend = FlakyMockBackend()
    runner = AsyncBatchLLMRunner(
        backend=backend,
        concurrency=1,
        max_budget_rmb=0.001,
        input_rmb_per_1m=10000.0,
        output_rmb_per_1m=10000.0,
    )
    items = [{"id": f"i{i}", "user_prompt": "p"} for i in range(5)]
    with pytest.raises(BudgetExceededError):
        await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")


class RecoveringBackend:
    def __init__(self, fail_item: str) -> None:
        self.fail_item = fail_item
        self.should_fail = True

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        if self.should_fail and item_id == self.fail_item:
            raise RuntimeError("persistent network failure")
        return LLMResponse(text=f'{{"id": "{item_id}", "score": 5}}', prompt_tokens=20, completion_tokens=10)


@pytest.mark.asyncio
async def test_async_runner_retries_previous_failed_records_on_resume(tmp_path: Path) -> None:
    out_file = tmp_path / "resume_err.jsonl"
    backend = RecoveringBackend(fail_item="item_bad")
    runner = AsyncBatchLLMRunner(backend=backend, concurrency=2, max_budget_rmb=10.0, max_retries=2)
    items = [
        {"id": "item_ok", "user_prompt": "p1"},
        {"id": "item_bad", "user_prompt": "p2"},
    ]
    stats1 = await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats1["processed"] == 1 and stats1["failed"] == 1

    # Network recovers: item_ok is skipped, while previously failed item_bad is automatically retried
    backend.should_fail = False
    stats2 = await runner.run_batch(items=items, output_path=out_file, system_prompt="sys", id_key="id")
    assert stats2["skipped"] == 1
    assert stats2["processed"] == 1
    assert stats2["failed"] == 0
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_async_llm.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/common/async_llm.py`**

```python
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from openai import AsyncOpenAI
from tenacity import AsyncRetrying, retry_if_exception_type, stop_after_attempt, wait_exponential
from src.common.io import append_jsonl, load_completed_ids


class BudgetExceededError(RuntimeError):
    """Raised when estimated RMB spend exceeds configured soft budget cap."""


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int


class LLMBackend(Protocol):
    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse: ...


class OpenAICompatibleBackend:
    def __init__(self, api_key: str, base_url: str, model: str, timeout: float = 60.0) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self._model = model

    async def complete(self, item_id: str, system_prompt: str, user_prompt: str, temperature: float) -> LLMResponse:
        resp = await self._client.chat.completions.create(
            model=self._model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        msg = resp.choices[0].message.content or ""
        usage = resp.usage
        return LLMResponse(
            text=msg,
            prompt_tokens=int(usage.prompt_tokens) if usage else 0,
            completion_tokens=int(usage.completion_tokens) if usage else 0,
        )


class AsyncBatchLLMRunner:
    def __init__(
        self,
        backend: LLMBackend,
        concurrency: int = 20,
        max_budget_rmb: float = 50.0,
        input_rmb_per_1m: float = 2.0,
        output_rmb_per_1m: float = 8.0,
        max_retries: int = 5,
    ) -> None:
        self.backend = backend
        self.concurrency = concurrency
        self.max_budget_rmb = max_budget_rmb
        self.input_rmb_per_1m = input_rmb_per_1m
        self.output_rmb_per_1m = output_rmb_per_1m
        self.max_retries = max_retries

    def estimate_rmb(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens / 1_000_000.0) * self.input_rmb_per_1m + (
            completion_tokens / 1_000_000.0
        ) * self.output_rmb_per_1m

    async def run_batch(
        self,
        items: list[dict[str, Any]],
        output_path: Path,
        system_prompt: str,
        id_key: str = "id",
        prompt_key: str = "user_prompt",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        done_ids = load_completed_ids(output_path, key=id_key)
        pending = [it for it in items if str(it[id_key]) not in done_ids]
        sem = asyncio.Semaphore(self.concurrency)
        write_lock = asyncio.Lock()

        total_prompt = 0
        total_completion = 0
        processed = 0
        failed = 0
        budget_tripped = False

        async def _worker(item: dict[str, Any]) -> None:
            nonlocal total_prompt, total_completion, processed, failed, budget_tripped
            item_id = str(item[id_key])
            async with sem:
                if budget_tripped:
                    return
                try:
                    async for attempt in AsyncRetrying(
                        stop=stop_after_attempt(self.max_retries),
                        wait=wait_exponential(multiplier=0.05, min=0.05, max=2.0),
                        retry=retry_if_exception_type(Exception),
                        reraise=True,
                    ):
                        with attempt:
                            res = await self.backend.complete(item_id, system_prompt, str(item[prompt_key]), temperature)
                except Exception as exc:
                    async with write_lock:
                        failed += 1
                        append_jsonl(output_path, {id_key: item_id, "error": str(exc), "raw_output": None})
                    return

                async with write_lock:
                    total_prompt += res.prompt_tokens
                    total_completion += res.completion_tokens
                    processed += 1
                    append_jsonl(
                        output_path,
                        {
                            id_key: item_id,
                            "raw_output": res.text,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "error": None,
                        },
                    )
                    if self.estimate_rmb(total_prompt, total_completion) > self.max_budget_rmb:
                        budget_tripped = True

        await asyncio.gather(*(_worker(it) for it in pending))
        cost_rmb = self.estimate_rmb(total_prompt, total_completion)
        if budget_tripped:
            raise BudgetExceededError(f"Budget cap {self.max_budget_rmb} RMB exceeded (actual: {cost_rmb:.4f} RMB)")
        return {
            "total_input": len(items),
            "skipped": len(items) - len(pending),
            "processed": processed,
            "failed": failed,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_completion,
            "estimated_rmb": round(cost_rmb, 4),
        }
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_async_llm.py -v`
Expected: `3 passed`.
Commit:
```powershell
git add src/common/async_llm.py tests/test_async_llm.py
git commit -m "feat(common): add async batch LLM runner with retry, resume, and RMB budget guard"
```

---

### Task 4: 容错多源加载器（本地缓存优先 + 重试 + 离线 Fixture + `Exp 1 / Exp 1'` 脏基线）（`src/curation/loader.py`）

**Files:**
- Create: `src/curation/loader.py`
- Test: `tests/test_loader.py`

- [x] **Step 1: 编写失败测试 `tests/test_loader.py`**

```python
from __future__ import annotations

from pathlib import Path
from src.common.io import save_parquet
from src.curation.loader import (
    load_offline_fixture,
    load_or_cache_raw_samples,
    normalize_source_rows,
    sample_dirty_baseline,
)


def test_normalize_multi_source_rows_and_baselines() -> None:
    alpaca = [{"instruction": "Write add", "input": "a=1, b=2", "output": "def add(a,b): return a+b"}]
    magicoder = [{"problem": "Sort list", "solution": "```python\ndef s(x): return sorted(x)\n```"}]

    s1 = normalize_source_rows(alpaca, "code_alpaca", "instruction", "input", "output")
    s2 = normalize_source_rows(magicoder, "magicoder_oss", "problem", None, "solution")
    assert s1[0].id == "code_alpaca_000000" and "a=1, b=2" in s1[0].instruction
    assert s2[0].id == "magicoder_oss_000000"

    rows = [{"id": f"id_{i}", "instruction": f"q{i}", "response": f"r{i}"} for i in range(50)]
    a = sample_dirty_baseline(rows, n=10, seed=42)
    b = sample_dirty_baseline(rows, n=10, seed=42)
    assert [x["id"] for x in a] == [x["id"] for x in b]


def test_loader_prefers_local_cache_and_reads_offline_fixture(tmp_path: Path) -> None:
    cache_pq = tmp_path / "raw_dirty_pool.parquet"
    save_parquet(cache_pq, [{"id": "cached_1", "source": "local", "instruction": "q", "response": "r"}])
    # Should load directly from cache without touching HF network
    samples = load_or_cache_raw_samples(source_configs=[], cache_path=cache_pq, force_reload=False)
    assert len(samples) == 1 and samples[0].id == "cached_1"

    fixture_path = Path("tests/fixtures/offline_code_samples.jsonl")
    offline = load_offline_fixture(fixture_path)
    assert len(offline) >= 20
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_loader.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/loader.py`**

```python
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable
from tenacity import retry, stop_after_attempt, wait_exponential
from src.common.io import read_jsonl, read_parquet, save_parquet
from src.common.schemas import CodeSample


def normalize_source_rows(
    rows: Iterable[dict[str, Any]],
    source_name: str,
    instruction_col: str,
    input_col: str | None,
    output_col: str,
    limit: int | None = None,
) -> list[CodeSample]:
    samples: list[CodeSample] = []
    for idx, row in enumerate(rows):
        if limit is not None and len(samples) >= limit:
            break
        instr = str(row.get(instruction_col) or "").strip()
        extra = str(row.get(input_col) or "").strip() if input_col else ""
        if extra:
            instr = f"{instr}\n\nInput:\n{extra}"
        resp = str(row.get(output_col) or "").strip()
        samples.append(CodeSample(id=f"{source_name}_{idx:06d}", source=source_name, instruction=instr, response=resp))
    return samples


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1.0, min=1.0, max=8.0), reraise=True)
def _load_single_hf_source(cfg: dict[str, Any], seed: int) -> list[CodeSample]:
    from datasets import load_dataset

    ds = load_dataset(cfg["hf_path"], split=cfg.get("split", "train"), streaming=True)
    shuffled = ds.shuffle(seed=seed, buffer_size=5000)
    return normalize_source_rows(
        shuffled,
        source_name=cfg["name"],
        instruction_col=cfg["instruction_col"],
        input_col=cfg.get("input_col"),
        output_col=cfg["output_col"],
        limit=int(cfg["sample_size"]),
    )


def load_offline_fixture(path: Path) -> list[CodeSample]:
    return [CodeSample(**row) for row in read_jsonl(path)]


def load_or_cache_raw_samples(
    source_configs: list[dict[str, Any]],
    cache_path: Path,
    seed: int = 42,
    force_reload: bool = False,
    offline_fixture: Path | None = None,
) -> list[CodeSample]:
    if offline_fixture is not None:
        samples = load_offline_fixture(offline_fixture)
        save_parquet(cache_path, [s.model_dump() for s in samples])
        return samples

    if cache_path.exists() and not force_reload:
        return [CodeSample(**r) for r in read_parquet(cache_path)]

    all_samples: list[CodeSample] = []
    for cfg in source_configs:
        all_samples.extend(_load_single_hf_source(cfg, seed=seed))
    save_parquet(cache_path, [s.model_dump() for s in all_samples])
    return all_samples


def sample_dirty_baseline(rows: list[dict[str, Any]], n: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    return rng.sample(rows, min(n, len(rows)))
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_loader.py -v`
Expected: `2 passed`.
Commit:
```powershell
git add src/curation/loader.py tests/test_loader.py
git commit -m "feat(curation): add cache-first resilient HF loader, offline fixture support, and Exp1/Exp1' samplers"
```

---

### Task 5: 代码专用启发式与 AST 清洗漏斗 + 误杀审计池（`src/curation/cleaning_funnel.py`）

**Files:**
- Create: `src/curation/cleaning_funnel.py`
- Test: `tests/test_cleaning_funnel.py`

- [x] **Step 1: 编写失败测试 `tests/test_cleaning_funnel.py`**

```python
from __future__ import annotations

from src.common.schemas import CodeSample
from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, run_cleaning_funnel


def _mk(sid: str, instr: str, resp: str) -> CodeSample:
    return CodeSample(id=sid, source="test", instruction=instr, response=resp)


def test_cleaning_funnel_preserves_valid_python_and_filters_noise() -> None:
    good = _mk(
        "good_1",
        "Write a Python function to parse key=value tokens using regex and return a dict.",
        "Here is a clean implementation:\n```python\nimport re\n\ndef parse_kv(text: str) -> dict[str, str]:\n    pattern = r'([a-zA-Z_]+)=\\{([^}]+)\\}'\n    result = {}\n    for k, v in re.findall(pattern, text):\n        result[k] = v.strip()\n    return result\n```",
    )
    bad_js = _mk("bad_js", "Sum array in JS.", "```javascript\nconst sum = (arr) => arr.reduce((a, b) => a + b, 0);\n```")
    bad_syntax = _mk("bad_syntax", "Compute factorial in Python.", "```python\ndef fact(n):\n    return n * fact(n - 1\n```")
    bad_stub = _mk("bad_stub", "Invert a binary tree in Python.", "```python\ndef invert_tree(root):\n    # TODO\n    pass\n```")
    bad_refusal = _mk("bad_refusal", "Clean whitespace in Python.", "As an AI language model, I cannot write this.\n```python\ndef f(x):\n    y = x.strip()\n    return y\n```")
    pii_sample = _mk(
        "pii_1",
        "Write a Python config loader that builds default headers for an API client.",
        "```python\ndef get_headers():\n    email = 'alice@example.com'\n    token = 'sk-1234567890abcdef1234567890'\n    return {'user': email, 'auth': token}\n```",
    )
    mixed_bash_py = _mk(
        "mixed_bash_py",
        "Write a Python helper to compute moving averages after installing dependencies.",
        "First install:\n```bash\npip install numpy\n```\n\nThen run:\n```\ndef moving_avg(nums, k):\n    out = []\n    for i in range(len(nums) - k + 1):\n        out.append(sum(nums[i:i+k]) / k)\n    return out\n```",
    )
    pure_bash = _mk(
        "pure_bash",
        "Install dependencies and print version.",
        "```bash\npip install numpy\n```\n\n```\nnumpy 1.26.4\n```",
    )

    cfg = CleaningConfig(min_prompt_tokens=5, min_response_tokens=10, max_total_tokens=2048, min_effective_code_lines=3)
    res = run_cleaning_funnel([good, bad_js, bad_syntax, bad_stub, bad_refusal, pii_sample, mixed_bash_py, pure_bash], cfg, TokenCounter(None), seed=42)
    assert {s.id for s in res.kept} == {"good_1", "pii_1", "mixed_bash_py"}
    # python_dirty_pool captures all Python candidates after Step 1 (excluding JS and pure bash) and is deep-copied before Step 6 PII redaction
    assert {s.id for s in res.python_dirty_pool} == {"good_1", "bad_syntax", "bad_stub", "bad_refusal", "pii_1", "mixed_bash_py"}
    pii_dirty = next(s for s in res.python_dirty_pool if s.id == "pii_1")
    assert "alice@example.com" in pii_dirty.response
    pii_kept = next(s for s in res.kept if s.id == "pii_1")
    assert "alice@example.com" not in pii_kept.response
    assert "sk-1234567890abcdef1234567890" not in pii_kept.response
    assert len(res.funnel_steps) == 6
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_cleaning_funnel.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/cleaning_funnel.py`**

```python
from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass, field
from typing import Any
from src.common.schemas import CodeSample
from src.common.token_utils import TokenCounter

ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.S)
PY_LANGS = {"python", "py", "python3"}
AUX_NON_PROG_LANGS = {"bash", "sh", "shell", "zsh", "console", "text", "txt", "plaintext", "json", "yaml", "yml", "toml", "ini", "output"}
OTHER_PROG_LANGS = {
    "javascript", "js", "typescript", "ts", "cpp", "c++", "c", "java", "go", "rust",
    "sql", "html", "css", "php", "ruby", "swift", "kotlin", "csharp", "cs", "r", "scala", "perl",
}
PY_HINT_RE = re.compile(r"^\s*(def |class |import |from )", re.M)
REFUSAL_PATTERNS = ("as an ai", "as a language model", "i cannot fulfill", "i cannot write", "sorry, i can't", "作为一个ai")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")


@dataclass
class CleaningConfig:
    min_prompt_tokens: int = 10
    min_response_tokens: int = 20
    max_total_tokens: int = 2048
    min_effective_code_lines: int = 3
    max_line_5gram_dup_ratio: float = 0.35
    audit_samples_per_rule: int = 10


@dataclass
class FunnelStepStat:
    rule_name: str
    input_count: int
    kept_count: int
    dropped_count: int
    drop_rate: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleaningResult:
    kept: list[CodeSample]
    python_dirty_pool: list[CodeSample]
    funnel_steps: list[FunnelStepStat]
    dropped_audit: list[dict[str, Any]]


def extract_python_code(response: str) -> str | None:
    blocks = [(lang.strip().lower(), body.strip()) for lang, body in ANY_FENCE_RE.findall(response) if body.strip()]
    if blocks:
        py_blocks = [body for lang, body in blocks if lang in PY_LANGS]
        if py_blocks:
            return max(py_blocks, key=len)

        if any(lang in OTHER_PROG_LANGS for lang, _ in blocks):
            return None

        unlabeled = [body for lang, body in blocks if lang == ""]
        if unlabeled:
            has_aux = any(lang in AUX_NON_PROG_LANGS for lang, _ in blocks)
            if has_aux:
                py_like = [b for b in unlabeled if PY_HINT_RE.search(b)]
                return max(py_like, key=len) if py_like else None
            return max(unlabeled, key=len)
        return None

    if PY_HINT_RE.search(response):
        return response.strip()
    return None


def is_stub_code(code: str) -> bool:
    if "# todo" in code.lower() and effective_code_lines(code) <= 2:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in funcs:
        body = [
            stmt
            for stmt in fn.body
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
        ]
        if not body:
            return True
        if all(
            isinstance(st, ast.Pass)
            or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis)
            or (isinstance(st, ast.Raise) and "NotImplementedError" in ast.unparse(st))
            for st in body
        ):
            return True
    return False


def line_5gram_dup_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return 0.0
    grams = [tuple(lines[i : i + 5]) for i in range(len(lines) - 4)]
    return 1.0 - (len(set(grams)) / len(grams))


def effective_code_lines(code: str) -> int:
    return sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def redact_pii(text: str) -> tuple[str, int]:
    hits = 0
    for regex, repl in ((EMAIL_RE, "<EMAIL>"), (SECRET_RE, "<SECRET_KEY>"), (IPV4_RE, "<IP_ADDR>")):
        text, n = regex.subn(repl, text)
        hits += n
    return text, hits


def run_cleaning_funnel(
    samples: list[CodeSample],
    config: CleaningConfig,
    token_counter: TokenCounter,
    seed: int = 42,
) -> CleaningResult:
    rng = random.Random(seed)
    current = list(samples)
    steps: list[FunnelStepStat] = []
    audit: list[dict[str, Any]] = []

    def _record(rule_name: str, kept: list[CodeSample], dropped: list[CodeSample], extra: dict[str, Any] | None = None) -> list[CodeSample]:
        n_in = len(kept) + len(dropped)
        n_drop = len(dropped)
        steps.append(FunnelStepStat(rule_name, n_in, len(kept), n_drop, (n_drop / n_in) if n_in else 0.0, extra or {}))
        if dropped:
            for s in rng.sample(dropped, min(config.audit_samples_per_rule, len(dropped))):
                audit.append({"rule_name": rule_name, "id": s.id, "source": s.source, "instruction_preview": s.instruction[:200], "response_preview": s.response[:300]})
        return kept

    kept, dropped = [], []
    for s in current:
        code = extract_python_code(s.response)
        if code:
            s.extracted_code = code
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("1_python_code_extraction", kept, dropped)
    # Deep-copy snapshot right after Step 1 so Exp 1 / Exp 1' dirty Python baselines are untouched by downstream PII redaction
    python_dirty_pool = [s.model_copy(deep=True) for s in current]

    kept, dropped = [], []
    for s in current:
        try:
            ast.parse(s.extracted_code)
            s.meta["ast_valid"] = True
            kept.append(s)
        except SyntaxError:
            s.meta["ast_valid"] = False
            dropped.append(s)
    current = _record("2_ast_syntax_valid", kept, dropped)

    kept, dropped = [], []
    for s in current:
        if any(p in s.response.lower() for p in REFUSAL_PATTERNS) or is_stub_code(s.extracted_code):
            dropped.append(s)
        else:
            kept.append(s)
    current = _record("3_stub_and_refusal_filter", kept, dropped)

    kept, dropped = [], []
    for s in current:
        s.prompt_tokens = token_counter.count(s.instruction)
        s.response_tokens = token_counter.count(s.response)
        if s.prompt_tokens >= config.min_prompt_tokens and s.response_tokens >= config.min_response_tokens and (s.prompt_tokens + s.response_tokens) <= config.max_total_tokens:
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("4_qwen_token_length_filter", kept, dropped)

    kept, dropped = [], []
    for s in current:
        if effective_code_lines(s.extracted_code) >= config.min_effective_code_lines and line_5gram_dup_ratio(s.response) <= config.max_line_5gram_dup_ratio:
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("5_completeness_and_repetition_filter", kept, dropped)

    total_hits, redacted_cnt = 0, 0
    for s in current:
        s.response, h1 = redact_pii(s.response)
        s.extracted_code, h2 = redact_pii(s.extracted_code)
        s.instruction, h3 = redact_pii(s.instruction)
        if (h := h1 + h2 + h3) > 0:
            s.meta["pii_redacted_hits"] = h
            total_hits += h
            redacted_cnt += 1
    current = _record("6_pii_and_secret_redaction", current, [], extra={"redacted_samples": redacted_cnt, "total_pii_hits": total_hits})
    return CleaningResult(kept=current, python_dirty_pool=python_dirty_pool, funnel_steps=steps, dropped_audit=audit)
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_cleaning_funnel.py -v`
Expected: `1 passed`.
Commit:
```powershell
git add src/curation/cleaning_funnel.py tests/test_cleaning_funnel.py
git commit -m "feat(curation): add code-specific AST cleaning funnel with PII redaction and audit pool"
```

---

### Task 6: 三级渐进去重（变量名归一化 256-perm MinHash + 按 ID 索引的语义去重与敏感性表）（`src/curation/dedup.py`）

**Files:**
- Create: `src/curation/dedup.py`
- Test: `tests/test_dedup.py`

- [x] **Step 1: 编写失败测试 `tests/test_dedup.py`（重点验证改变量名仍被 MinHash 抓出 + `embeddings` 按 `id` 索引 + 敏感性表）**

```python
from __future__ import annotations

import numpy as np
from src.common.schemas import CodeSample
from src.curation.dedup import DedupConfig, normalize_code_identifiers, run_three_stage_dedup


class MockEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "prime" in t.lower():
                vecs.append([1.0, 0.0, 0.0])
            elif "two sum" in t.lower():
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.asarray(vecs, dtype=np.float32)


def test_normalize_code_identifiers_invariant_to_renaming() -> None:
    c1 = "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n"
    c2 = "def pair_idx(arr, goal):\n    memo = {}\n    for idx, val in enumerate(arr):\n        if goal - val in memo:\n            return [memo[goal - val], idx]\n        memo[val] = idx\n"
    assert normalize_code_identifiers(c1) == normalize_code_identifiers(c2)


def test_three_stage_dedup_dict_embeddings_and_sensitivity() -> None:
    c1 = "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n"
    c2 = "def pair_idx(arr, goal):\n    memo = {}\n    for idx, val in enumerate(arr):\n        if goal - val in memo:\n            return [memo[goal - val], idx]\n        memo[val] = idx\n"
    samples = [
        CodeSample(id="1", source="a", instruction="Check if a number is prime", response="r1", extracted_code="def is_prime(n):\n    return n > 1"),
        CodeSample(id="2", source="b", instruction="Check if a number is prime  ", response="r2", extracted_code="def is_prime(n):\n  return n > 1"),
        CodeSample(id="3", source="b", instruction="Find two indices adding to target (two sum)", response="r3", extracted_code=c1),
        CodeSample(id="4", source="c", instruction="Return pair indices summing to goal (two sum)", response="r4", extracted_code=c2),
        CodeSample(id="5", source="c", instruction="Test whether an integer is prime value", response="r5", extracted_code="def check(x):\n    return all(x % i for i in range(2, x))"),
        CodeSample(id="6", source="c", instruction="Implement an LRU cache using OrderedDict", response="r6", extracted_code="class LRU:\n    pass"),
    ]
    res = run_three_stage_dedup(samples, DedupConfig(minhash_num_perm=256, minhash_threshold=0.75, semantic_threshold=0.90), encoder=MockEncoder())
    assert len(res.kept) == 3
    assert set(res.embeddings.keys()) == {s.id for s in res.kept}
    assert res.stats["l1_exact_dropped"] == 1
    assert res.stats["l2_minhash_dropped"] == 1
    assert res.stats["l3_semantic_dropped"] == 1
    assert len(res.sensitivity_table) >= 3
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_dedup.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/dedup.py`**

```python
from __future__ import annotations

import hashlib
import io
import keyword
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
import numpy as np
from datasketch import MinHash, MinHashLSH
from src.common.io import load_embeddings_npz, save_embeddings_npz
from src.common.schemas import CodeSample


class TextEncoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 128) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=True)
        return np.asarray(vecs, dtype=np.float32)


@dataclass
class DedupConfig:
    minhash_num_perm: int = 256
    minhash_shingle_k: int = 5
    minhash_threshold: float = 0.80
    semantic_threshold: float = 0.90
    sensitivity_thresholds: list[float] = field(default_factory=lambda: [0.85, 0.88, 0.90, 0.92, 0.95])


@dataclass
class DedupResult:
    kept: list[CodeSample]
    embeddings: dict[str, np.ndarray]
    stats: dict[str, Any]
    duplicate_examples: list[dict[str, str]]
    sensitivity_table: list[dict[str, Any]]


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def normalize_code_identifiers(code: str) -> list[str]:
    """Normalize Python code into variable-name-invariant token sequence (non-keyword NAME -> ID)."""
    tokens: list[str] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type in (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.ENDMARKER):
                continue
            if tok.type == tokenize.NAME:
                tokens.append(tok.string if keyword.iskeyword(tok.string) else "ID")
            elif tok.type == tokenize.STRING:
                tokens.append("STR")
            elif tok.type == tokenize.NUMBER:
                tokens.append("NUM")
            else:
                tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError):
        tokens = re.findall(r"\w+|[^\w\s]", code)
    return tokens


def _token_shingles(tokens: list[str], k: int) -> set[str]:
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else {""}
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def mean_nearest_neighbor_distance(vecs: np.ndarray, max_points: int = 2000) -> float:
    if len(vecs) < 2:
        return 0.0
    sub = vecs[:max_points]
    sub = sub / np.clip(np.linalg.norm(sub, axis=1, keepdims=True), 1e-8, None)
    sim = sub @ sub.T
    np.fill_diagonal(sim, -1.0)
    return float(np.mean(1.0 - sim.max(axis=1)))


def encode_with_cache(samples: list[CodeSample], encoder: TextEncoder, cache_path: Path | None = None) -> dict[str, np.ndarray]:
    cached = load_embeddings_npz(cache_path) if cache_path else {}
    missing = [s for s in samples if s.id not in cached]
    if missing:
        new_vecs = encoder.encode([s.instruction for s in missing])
        new_vecs = new_vecs / np.clip(np.linalg.norm(new_vecs, axis=1, keepdims=True), 1e-8, None)
        for s, v in zip(missing, new_vecs):
            cached[s.id] = v.astype(np.float32)
        if cache_path:
            save_embeddings_npz(cache_path, cached)
    return {s.id: cached[s.id] for s in samples}


def run_three_stage_dedup(
    samples: list[CodeSample],
    config: DedupConfig,
    encoder: TextEncoder,
    embedding_cache_path: Path | None = None,
) -> DedupResult:
    dup_examples: list[dict[str, str]] = []

    # L1: Exact SHA-256
    seen_hashes: dict[str, str] = {}
    l1_kept: list[CodeSample] = []
    for s in samples:
        h = hashlib.sha256(_normalize_text(f"{s.instruction}\n{s.extracted_code}").encode("utf-8")).hexdigest()
        if h in seen_hashes:
            if len(dup_examples) < 10:
                dup_examples.append({"level": "L1_exact", "kept_id": seen_hashes[h], "dropped_id": s.id})
            continue
        seen_hashes[h] = s.id
        l1_kept.append(s)

    # L2: Identifier-normalized structural MinHash + LSH (256 perm)
    lsh = MinHashLSH(threshold=config.minhash_threshold, num_perm=config.minhash_num_perm)
    l2_kept: list[CodeSample] = []
    for s in l1_kept:
        mh = MinHash(num_perm=config.minhash_num_perm)
        code_tokens = normalize_code_identifiers(s.extracted_code)
        for sh in _token_shingles(code_tokens, config.minhash_shingle_k):
            mh.update(sh.encode("utf-8"))
        hits = lsh.query(mh)
        if hits:
            if len(dup_examples) < 20:
                dup_examples.append({"level": "L2_structural_minhash", "kept_id": hits[0], "dropped_id": s.id})
            continue
        lsh.insert(s.id, mh)
        l2_kept.append(s)

    if not l2_kept:
        return DedupResult(kept=[], embeddings={}, stats={}, duplicate_examples=dup_examples, sensitivity_table=[])

    # L3: Cached semantic cosine dedup + threshold sensitivity sweep
    emb_map = encode_with_cache(l2_kept, encoder=encoder, cache_path=embedding_cache_path)
    vecs = np.vstack([emb_map[s.id] for s in l2_kept]).astype(np.float32)
    div_before = mean_nearest_neighbor_distance(vecs)

    keep_indices: list[int] = []
    kept_mat = np.empty_like(vecs)
    n_kept = 0
    max_prev_sims: list[float] = []

    for idx in range(len(l2_kept)):
        v = vecs[idx]
        max_sim = 0.0
        if n_kept > 0:
            sims = kept_mat[:n_kept] @ v
            max_pos = int(np.argmax(sims))
            max_sim = float(sims[max_pos])
            if max_sim >= config.semantic_threshold:
                max_prev_sims.append(max_sim)
                if len(dup_examples) < 30:
                    dup_examples.append(
                        {"level": "L3_semantic", "kept_id": l2_kept[keep_indices[max_pos]].id, "dropped_id": l2_kept[idx].id, "cosine": f"{max_sim:.4f}"}
                    )
                continue
        max_prev_sims.append(max_sim)
        keep_indices.append(idx)
        kept_mat[n_kept] = v
        n_kept += 1

    l3_kept = [l2_kept[i] for i in keep_indices]
    final_emb_map = {s.id: emb_map[s.id] for s in l3_kept}
    div_after = mean_nearest_neighbor_distance(kept_mat[:n_kept])

    arr_max_sim = np.asarray(max_prev_sims, dtype=np.float32)
    sensitivity_table = [
        {"threshold": thr, "dropped_count": int(np.sum(arr_max_sim >= thr)), "drop_rate": round(float(np.mean(arr_max_sim >= thr)), 4)}
        for thr in config.sensitivity_thresholds
    ]

    stats = {
        "input_count": len(samples),
        "l1_exact_dropped": len(samples) - len(l1_kept),
        "l2_minhash_dropped": len(l1_kept) - len(l2_kept),
        "l3_semantic_dropped": len(l2_kept) - len(l3_kept),
        "kept_count": len(l3_kept),
        "diversity_before_l3": round(div_before, 4),
        "diversity_after_l3": round(div_after, 4),
    }
    return DedupResult(kept=l3_kept, embeddings=final_emb_map, stats=stats, duplicate_examples=dup_examples, sensitivity_table=sensitivity_table)
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_dedup.py -v`
Expected: `2 passed`.
Commit:
```powershell
git add src/curation/dedup.py tests/test_dedup.py
git commit -m "feat(curation): add identifier-normalized 256-perm MinHash, ID-keyed embedding cache, and sensitivity sweep"
```

---

### Task 7: EvalPlus 双模去污与阈值敏感性表（`src/curation/decontamination.py`）

**Files:**
- Create: `src/curation/decontamination.py`
- Test: `tests/test_decontamination.py`

- [x] **Step 1: 编写失败测试 `tests/test_decontamination.py`**

```python
from __future__ import annotations

import numpy as np
from src.common.schemas import CodeSample
from src.curation.decontamination import BenchmarkProblem, DecontamConfig, run_dual_decontamination


class MockDecontamEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            if "close elements" in t.lower() or "two numbers closer" in t.lower():
                out.append([1.0, 0.0])
            else:
                out.append([0.0, 1.0])
        return np.asarray(out, dtype=np.float32)


def test_dual_decontamination_catches_leaks_and_reports_sensitivity() -> None:
    benchmarks = [
        BenchmarkProblem(
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            entry_point="has_close_elements",
            prompt="Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]
    samples = [
        CodeSample(id="leak_ngram", source="evol", instruction="Check if in given list of numbers, are any two numbers closer to each other than given threshold in Python.", response="r", extracted_code="def has_close_elements(a,t): pass"),
        CodeSample(id="leak_sem", source="magicoder", instruction="Determine whether a float array has two numbers closer than a tolerance value.", response="r", extracted_code="def check_gap(a,e): pass"),
        CodeSample(id="clean_1", source="code_alpaca", instruction="Parse an INI configuration string into nested dictionaries.", response="r", extracted_code="def parse_ini(s): return {}"),
    ]
    enc = MockDecontamEncoder()
    emb_map = {s.id: enc.encode([s.instruction])[0] for s in samples}

    res = run_dual_decontamination(samples, benchmarks, DecontamConfig(), encoder=enc, sample_embeddings=emb_map)
    assert [s.id for s in res.kept] == ["clean_1"]
    assert res.stats["ngram_hits"] == 1
    assert res.stats["semantic_only_hits"] == 1
    assert len(res.sensitivity_table) == 4
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_decontamination.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/decontamination.py`**

```python
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from src.common.schemas import CodeSample
from src.curation.dedup import TextEncoder


@dataclass
class BenchmarkProblem:
    task_id: str
    benchmark: str
    entry_point: str
    prompt: str


@dataclass
class DecontamConfig:
    ngram_n: int = 10
    semantic_threshold: float = 0.85
    sensitivity_thresholds: list[float] = field(default_factory=lambda: [0.75, 0.80, 0.85, 0.90])
    top_k_audit: int = 15


@dataclass
class DecontamResult:
    kept: list[CodeSample]
    contaminated: list[dict[str, Any]]
    top_audit_rows: list[dict[str, Any]]
    sensitivity_table: list[dict[str, Any]]
    stats: dict[str, Any]


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9_]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_evalplus_benchmarks() -> list[BenchmarkProblem]:
    """Load ONLY HumanEval+ (164) and MBPP+ (378). LiveCodeBench holdout is intentionally excluded."""
    from datasets import load_dataset

    problems: list[BenchmarkProblem] = []
    for row in load_dataset("evalplus/humanevalplus", split="test"):
        problems.append(BenchmarkProblem(str(row["task_id"]), "humaneval_plus", str(row["entry_point"]), str(row["prompt"])))
    for row in load_dataset("evalplus/mbppplus", split="test"):
        problems.append(BenchmarkProblem(str(row["task_id"]), "mbpp_plus", str(row.get("entry_point", "")), str(row["prompt"])))
    return problems


def run_dual_decontamination(
    samples: list[CodeSample],
    benchmarks: list[BenchmarkProblem],
    config: DecontamConfig,
    encoder: TextEncoder,
    sample_embeddings: dict[str, np.ndarray] | None = None,
) -> DecontamResult:
    ngram_index: dict[tuple[str, ...], str] = {}
    for bp in benchmarks:
        for ng in _word_ngrams(bp.prompt, config.ngram_n):
            ngram_index.setdefault(ng, bp.task_id)

    bench_vecs = encoder.encode([bp.prompt for bp in benchmarks])
    bench_vecs = bench_vecs / np.clip(np.linalg.norm(bench_vecs, axis=1, keepdims=True), 1e-8, None)

    if sample_embeddings is not None:
        sample_vecs = np.vstack([sample_embeddings[s.id] for s in samples]).astype(np.float32)
    else:
        sample_vecs = encoder.encode([s.instruction for s in samples])
    sample_vecs = sample_vecs / np.clip(np.linalg.norm(sample_vecs, axis=1, keepdims=True), 1e-8, None)

    sim_matrix = sample_vecs @ bench_vecs.T if len(samples) and len(benchmarks) else np.zeros((len(samples), 1))
    all_max_sims: list[float] = []

    kept, contaminated, audit_candidates = [], [], []
    ngram_hits, semantic_only_hits = 0, 0

    for idx, s in enumerate(samples):
        matched_ngram_task = next((ngram_index[ng] for ng in _word_ngrams(f"{s.instruction}\n{s.extracted_code}", config.ngram_n) if ng in ngram_index), None)
        best_b_idx = int(np.argmax(sim_matrix[idx]))
        max_sim = float(sim_matrix[idx, best_b_idx])
        all_max_sims.append(max_sim)
        s.meta["decontam_max_sim"] = round(max_sim, 4)

        is_ngram = matched_ngram_task is not None
        is_sem = max_sim >= config.semantic_threshold
        row_info = {
            "sample_id": s.id,
            "source": s.source,
            "matched_task": matched_ngram_task or benchmarks[best_b_idx].task_id,
            "ngram_hit": is_ngram,
            "max_cosine": round(max_sim, 4),
            "dropped": is_ngram or is_sem,
            "instruction_preview": s.instruction[:140],
        }
        audit_candidates.append(row_info)

        if is_ngram:
            ngram_hits += 1
            contaminated.append(row_info)
        elif is_sem:
            semantic_only_hits += 1
            contaminated.append(row_info)
        else:
            kept.append(s)

    arr_sims = np.asarray(all_max_sims, dtype=np.float32)
    sensitivity_table = [
        {"threshold": thr, "semantic_hits": int(np.sum(arr_sims >= thr)), "hit_rate": round(float(np.mean(arr_sims >= thr)), 4)}
        for thr in config.sensitivity_thresholds
    ]

    audit_candidates.sort(key=lambda r: (r["ngram_hit"], r["max_cosine"]), reverse=True)
    stats = {
        "input_count": len(samples),
        "benchmark_count": len(benchmarks),
        "ngram_hits": ngram_hits,
        "semantic_only_hits": semantic_only_hits,
        "total_contaminated": len(contaminated),
        "kept_count": len(kept),
    }
    return DecontamResult(kept=kept, contaminated=contaminated, top_audit_rows=audit_candidates[: config.top_k_audit], sensitivity_table=sensitivity_table, stats=stats)
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_decontamination.py -v`
Expected: `1 passed`.
Commit:
```powershell
git add src/curation/decontamination.py tests/test_decontamination.py
git commit -m "feat(curation): add dual-mode EvalPlus decontamination with threshold sensitivity sweep"
```

---

### Task 8: 无 in-sample 泄漏的质量分类器蒸馏与分层抽样（`src/curation/quality_classifier.py`）

**Files:**
- Create: `src/curation/quality_classifier.py`
- Test: `tests/test_quality_classifier.py`

- [x] **Step 1: 编写失败测试 `tests/test_quality_classifier.py`（锁定分层抽样 + OOF 无泄漏打分回归断言）**

```python
from __future__ import annotations

import numpy as np
from src.common.schemas import CodeSample
from src.curation.quality_classifier import (
    ClassifierConfig,
    extract_ast_features,
    parse_teacher_score,
    stratified_sample_by_source,
    train_and_filter_quality,
)


def test_stratified_sample_covers_all_sources_proportionally() -> None:
    samples = (
        [CodeSample(id=f"a_{i}", source="code_alpaca", instruction="q", response="r") for i in range(60)]
        + [CodeSample(id=f"e_{i}", source="evol_instruct_code", instruction="q", response="r") for i in range(30)]
        + [CodeSample(id=f"m_{i}", source="magicoder_oss", instruction="q", response="r") for i in range(10)]
    )
    picked = stratified_sample_by_source(samples, n=20, seed=42)
    assert len(picked) == 20
    counts = {src: sum(1 for s in picked if s.source == src) for src in ("code_alpaca", "evol_instruct_code", "magicoder_oss")}
    assert counts["code_alpaca"] >= 10 and counts["evol_instruct_code"] >= 5 and counts["magicoder_oss"] >= 2


def test_no_in_sample_leakage_labeled_uses_oof_and_unlabeled_uses_full_fit() -> None:
    assert parse_teacher_score('{"score": 4, "reason": "ok"}') == 4.0
    assert extract_ast_features("def f(x):\n    return x\n").shape == (5,)

    rng = np.random.default_rng(42)
    samples, emb_map, teacher_scores = [], {}, {}
    for i in range(60):
        high = i >= 20
        code = "def solve(nums):\n    res = 0\n    for x in nums:\n        if x > 0:\n            res += x\n    return res\n" if high else "def f(x):\n    return x\n"
        sid = f"s_{i}"
        samples.append(CodeSample(id=sid, source="test", instruction=f"Task {i}", response=code, extracted_code=code, prompt_tokens=20, response_tokens=80 if high else 25))
        emb_map[sid] = rng.normal(loc=1.0 if high else -1.0, scale=0.25, size=8).astype(np.float32)
        if i < 40:
            teacher_scores[sid] = 4.5 if high else 1.2

    res = train_and_filter_quality(samples, emb_map, teacher_scores, ClassifierConfig(min_predicted_score=2.5, drop_bottom_quantile=0.30, cv_folds=5))
    assert res.cv_metrics["spearman"] > 0.7
    assert res.cv_metrics["binary_f1"] > 0.8

    # Critical anti-leakage regression check: labeled samples MUST be tagged "oof", unlabeled MUST be tagged "full_fit"
    all_scored = res.kept + res.dropped
    for s in all_scored:
        if s.id in teacher_scores:
            assert s.meta["quality_score_source"] == "oof"
        else:
            assert s.meta["quality_score_source"] == "full_fit"
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_quality_classifier.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/quality_classifier.py`**

```python
from __future__ import annotations

import ast
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score, mean_absolute_error
from sklearn.model_selection import KFold
from src.common.schemas import CodeSample

TEACHER_SYSTEM_PROMPT = (
    "You are a strict LLM post-training code data curator. "
    "Score the given Python instruction-response pair from 0 to 5 on: "
    "(1) problem clarity, (2) algorithmic/engineering educational value, "
    "(3) code correctness & cleanliness, (4) absence of fluff/errors. "
    'Respond ONLY with JSON: {"score": <int 0-5>, "reason": "<brief 1 sentence>"}.'
)


@dataclass
class ClassifierConfig:
    min_predicted_score: float = 2.5
    drop_bottom_quantile: float = 0.30
    cv_folds: int = 5
    high_quality_cutoff: float = 3.0


@dataclass
class ClassifierFilterResult:
    kept: list[CodeSample]
    dropped: list[CodeSample]
    cv_metrics: dict[str, Any]
    threshold_used: float


def stratified_sample_by_source(samples: list[CodeSample], n: int, seed: int = 42) -> list[CodeSample]:
    if n >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    by_src: dict[str, list[CodeSample]] = defaultdict(list)
    for s in samples:
        by_src[s.source].append(s)

    total = len(samples)
    picked: list[CodeSample] = []
    remaining: list[CodeSample] = []
    for src in sorted(by_src.keys()):
        group = list(by_src[src])
        rng.shuffle(group)
        quota = max(1, int(round(n * (len(group) / total))))
        quota = min(quota, len(group))
        picked.extend(group[:quota])
        remaining.extend(group[quota:])

    if len(picked) > n:
        rng.shuffle(picked)
        picked = picked[:n]
    elif len(picked) < n:
        rng.shuffle(remaining)
        picked.extend(remaining[: n - len(picked)])
    return picked


def parse_teacher_score(raw_text: str | None) -> float | None:
    if not raw_text:
        return None
    m = re.search(r"\{.*\}", raw_text, re.S)
    if not m:
        return None
    try:
        val = float(json.loads(m.group(0))["score"])
        return max(0.0, min(5.0, val))
    except Exception:
        return None


def extract_ast_features(code: str) -> np.ndarray:
    lines = code.splitlines()
    n_lines = max(len(lines), 1)
    comment_ratio = sum(1 for ln in lines if ln.strip().startswith("#")) / n_lines
    try:
        tree = ast.parse(code)
        n_nodes = sum(1 for _ in ast.walk(tree))
        n_branches = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.If, ast.For, ast.While, ast.Try, ast.With)))
        n_funcs = sum(1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
    except SyntaxError:
        n_nodes, n_branches, n_funcs = 0, 0, 0
    return np.asarray([np.log1p(n_nodes), np.log1p(n_branches), float(n_funcs), comment_ratio, np.log1p(n_lines)], dtype=np.float32)


def build_feature_matrix(samples: list[CodeSample], embeddings: dict[str, np.ndarray]) -> np.ndarray:
    emb_mat = np.vstack([embeddings[s.id] for s in samples]).astype(np.float32)
    ast_feats = np.vstack([extract_ast_features(s.extracted_code) for s in samples])
    tok_feats = np.asarray([[np.log1p(s.prompt_tokens), np.log1p(s.response_tokens)] for s in samples], dtype=np.float32)
    return np.hstack([emb_mat, ast_feats, tok_feats])


def _fit_predict_backend(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray) -> np.ndarray:
    if len(y_train) >= 100:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1)
        model.fit(X_train, y_train)
        return np.clip(model.predict(X_val), 0.0, 5.0)
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return np.clip(model.predict(X_val), 0.0, 5.0)


def train_and_filter_quality(
    samples: list[CodeSample],
    embeddings: dict[str, np.ndarray],
    teacher_scores: dict[str, float],
    config: ClassifierConfig,
) -> ClassifierFilterResult:
    X_all = build_feature_matrix(samples, embeddings)
    labeled_idx = [i for i, s in enumerate(samples) if s.id in teacher_scores]
    unlabeled_idx = [i for i, s in enumerate(samples) if s.id not in teacher_scores]

    X_lab = X_all[labeled_idx]
    y_lab = np.asarray([teacher_scores[samples[i].id] for i in labeled_idx], dtype=np.float32)

    kf = KFold(n_splits=min(config.cv_folds, len(labeled_idx)), shuffle=True, random_state=42)
    oof_preds = np.zeros_like(y_lab)
    for tr_idx, va_idx in kf.split(X_lab):
        oof_preds[va_idx] = _fit_predict_backend(X_lab[tr_idx], y_lab[tr_idx], X_lab[va_idx])

    rho, _ = spearmanr(y_lab, oof_preds)
    mae = float(mean_absolute_error(y_lab, oof_preds))
    f1 = float(f1_score(y_lab >= config.high_quality_cutoff, oof_preds >= config.high_quality_cutoff, zero_division=0))

    # Zero in-sample leakage: labeled samples get OOF predictions; only unlabeled samples get full-fit predictions
    all_preds = np.zeros(len(samples), dtype=np.float32)
    for local_i, global_i in enumerate(labeled_idx):
        all_preds[global_i] = oof_preds[local_i]
        samples[global_i].meta["quality_score_source"] = "oof"

    if unlabeled_idx:
        unlab_preds = _fit_predict_backend(X_lab, y_lab, X_all[unlabeled_idx])
        for local_i, global_i in enumerate(unlabeled_idx):
            all_preds[global_i] = unlab_preds[local_i]
            samples[global_i].meta["quality_score_source"] = "full_fit"

    q_thresh = float(np.quantile(all_preds, config.drop_bottom_quantile))
    threshold = max(config.min_predicted_score, q_thresh)

    kept, dropped = [], []
    for s, pred in zip(samples, all_preds):
        s.quality_score = round(float(pred), 4)
        if s.quality_score >= threshold:
            kept.append(s)
        else:
            dropped.append(s)

    cv_metrics = {
        "labeled_count": len(labeled_idx),
        "unlabeled_count": len(unlabeled_idx),
        "backend": "LightGBM" if len(labeled_idx) >= 100 else "Ridge",
        "spearman": round(float(rho) if not np.isnan(rho) else 0.0, 4),
        "expected_real_spearman_range": "0.45~0.65 (discrete 0-5 teacher labels)",
        "mae": round(mae, 4),
        "binary_f1": round(f1, 4),
        "threshold_used": round(threshold, 4),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
    }
    return ClassifierFilterResult(kept=kept, dropped=dropped, cv_metrics=cv_metrics, threshold_used=threshold)
```

- [x] **Step 4: 运行测试并提交**

Run: `conda run -n cde-data pytest tests/test_quality_classifier.py -v`
Expected: `2 passed`.
Commit:
```powershell
git add src/curation/quality_classifier.py tests/test_quality_classifier.py
git commit -m "feat(curation): add stratified teacher sampling and leak-free OOF quality classifier"
```

---

### Task 9: 4 份含阈值敏感性的 Stage 1 报告、带硬断言 CLI 与离线端到端冒烟测试

**Files:**
- Create: `src/curation/report_writer.py`
- Create: `scripts/run_curation.py`
- Test: `tests/test_curation_e2e_smoke.py`

- [x] **Step 1: 编写离线端到端冒烟测试 `tests/test_curation_e2e_smoke.py`（直接读取 `tests/fixtures/offline_code_samples.jsonl`）**

```python
from __future__ import annotations

from pathlib import Path
import numpy as np
from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, run_cleaning_funnel
from src.curation.dedup import DedupConfig, run_three_stage_dedup
from src.curation.decontamination import BenchmarkProblem, DecontamConfig, run_dual_decontamination
from src.curation.loader import load_offline_fixture
from src.curation.quality_classifier import ClassifierConfig, stratified_sample_by_source, train_and_filter_quality
from src.curation.report_writer import write_all_stage1_reports


class DeterministicEncoder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "close elements" in t.lower():
                vecs.append(np.asarray([1.0] + [0.0] * 15, dtype=np.float32))
            else:
                rng = np.random.default_rng(abs(hash(t)) % (2**32))
                vecs.append(rng.normal(size=16).astype(np.float32))
        return np.asarray(vecs, dtype=np.float32)


def test_stage1_offline_fixture_e2e_generates_all_4_reports(tmp_path: Path) -> None:
    samples = load_offline_fixture(Path("tests/fixtures/offline_code_samples.jsonl"))
    clean_res = run_cleaning_funnel(samples, CleaningConfig(min_prompt_tokens=5, min_response_tokens=10), TokenCounter(None))
    enc = DeterministicEncoder()
    dedup_res = run_three_stage_dedup(clean_res.kept, DedupConfig(minhash_num_perm=256), encoder=enc, embedding_cache_path=tmp_path / "embs.npz")
    teacher_pool = stratified_sample_by_source(dedup_res.kept, n=min(12, len(dedup_res.kept)), seed=42)
    teacher_scores = {s.id: (4.2 if idx >= 4 else 1.5) for idx, s in enumerate(teacher_pool)}
    clf_res = train_and_filter_quality(dedup_res.kept, dedup_res.embeddings, teacher_scores, ClassifierConfig(cv_folds=4))
    benchmarks = [BenchmarkProblem("HumanEval/0", "humaneval_plus", "has_close_elements", "Check if in given list of numbers, are any two numbers closer to each other than given threshold.")]
    decontam_res = run_dual_decontamination(clf_res.kept, benchmarks, DecontamConfig(), encoder=enc, sample_embeddings=dedup_res.embeddings)

    paths = write_all_stage1_reports(tmp_path / "reports", clean_res, dedup_res, clf_res, decontam_res, runtime_records={"cleaning": {"elapsed_sec": 0.1, "peak_python_mb": 1.0}})
    assert len(clean_res.python_dirty_pool) >= len(clean_res.kept)
    assert len(paths) == 4
    assert "阈值敏感性" in paths["dedup_report"].read_text(encoding="utf-8")
    assert "阈值敏感性" in paths["decontamination_report"].read_text(encoding="utf-8")


def test_run_curation_cli_offline_mock_end_to_end(tmp_path: Path) -> None:
    from scripts.run_curation import main as run_curation_main

    work_dir = tmp_path / "curated"
    report_dir = tmp_path / "reports"
    run_curation_main(
        [
            "--config",
            "configs/curation.yaml",
            "--offline-mock",
            "--work-dir",
            str(work_dir),
            "--report-dir",
            str(report_dir),
        ]
    )
    assert (work_dir / "raw_dirty_pool.parquet").exists()
    assert (work_dir / "raw_python_dirty_pool.parquet").exists()
    assert (work_dir / "exp1_raw_dirty_8k.jsonl").exists()
    assert (work_dir / "exp1_prime_raw_dirty_2k.jsonl").exists()
    assert (work_dir / "real_clean_pool.parquet").exists()
    assert (work_dir / "stage1_manifest.json").exists()
    for name in ("curation_funnel.md", "dedup_report.md", "classifier_distill.md", "decontamination_report.md"):
        assert (report_dir / name).exists()
```

- [x] **Step 2: 运行测试验证失败**

Run: `conda run -n cde-data pytest tests/test_curation_e2e_smoke.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [x] **Step 3: 实现 `src/curation/report_writer.py` 与 `scripts/run_curation.py`**

`src/curation/report_writer.py`:
```python
from __future__ import annotations

from pathlib import Path
from typing import Any
from src.curation.cleaning_funnel import CleaningResult
from src.curation.dedup import DedupResult
from src.curation.decontamination import DecontamResult
from src.curation.quality_classifier import ClassifierFilterResult


def write_all_stage1_reports(
    report_dir: Path,
    clean_res: CleaningResult,
    dedup_res: DedupResult,
    clf_res: ClassifierFilterResult,
    decontam_res: DecontamResult,
    runtime_records: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Curation funnel report
    p_funnel = report_dir / "curation_funnel.md"
    lines = [
        "# Stage 1 数据清洗漏斗与误杀审计报告\n",
        "| 阶段算子 | 输入条数 | 保留条数 | 淘汰条数 | 淘汰率 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for st in clean_res.funnel_steps:
        lines.append(f"| `{st.rule_name}` | {st.input_count} | {st.kept_count} | {st.dropped_count} | {st.drop_rate:.2%} |")
    if runtime_records:
        lines.append("\n## 运行耗时与内存记录\n| 阶段 | 耗时 (s) | Python 峰值堆内存 (MB) |\n| :--- | ---: | ---: |")
        for k, v in runtime_records.items():
            lines.append(f"| `{k}` | {v['elapsed_sec']} | {v['peak_python_mb']} |")
    lines.append("\n## 淘汰样本抽样（供人工核验 20 条误杀率）\n")
    for idx, row in enumerate(clean_res.dropped_audit[:20], 1):
        lines.append(f"- **#{idx} [{row['rule_name']}]** `{row['id']}` ({row['source']}): {row['instruction_preview'].replace(chr(10), ' ')}")
    p_funnel.write_text("\n".join(lines) + "\n", encoding="utf-8")
    paths["curation_funnel"] = p_funnel

    # 2. Dedup report (with threshold sensitivity table)
    p_dedup = report_dir / "dedup_report.md"
    d_lines = ["# Stage 1 三级渐进去重统计报告\n"]
    for k, v in dedup_res.stats.items():
        d_lines.append(f"- **{k}**: `{v}`")
    d_lines.append("\n## L3 语义去重阈值敏感性扫描表\n| 余弦阈值 | 淘汰条数 | 淘汰率 |\n| ---: | ---: | ---: |")
    for r in dedup_res.sensitivity_table:
        d_lines.append(f"| {r['threshold']:.2f} | {r['dropped_count']} | {r['drop_rate']:.2%} |")
    d_lines.append("\n## 去重命中样例\n")
    for ex in dedup_res.duplicate_examples[:15]:
        d_lines.append(f"- `{ex}`")
    p_dedup.write_text("\n".join(d_lines) + "\n", encoding="utf-8")
    paths["dedup_report"] = p_dedup

    # 3. Classifier distill report
    p_clf = report_dir / "classifier_distill.md"
    c_lines = [
        "# Stage 1 无泄漏轻量质量分类器蒸馏报告\n",
        "> 注：2,000 条已标注样本严格使用 5 折 OOF 预测分，仅未标注样本使用全量拟合模型预测分，杜绝 in-sample 泄漏。\n",
    ]
    for k, v in clf_res.cv_metrics.items():
        c_lines.append(f"- **{k}**: `{v}`")
    p_clf.write_text("\n".join(c_lines) + "\n", encoding="utf-8")
    paths["classifier_distill"] = p_clf

    # 4. Decontamination report (with threshold sensitivity table)
    p_dec = report_dir / "decontamination_report.md"
    dec_lines = [
        "# Stage 1 EvalPlus (HumanEval+ / MBPP+) 双模去污报告\n",
        "> 注：本去污管线刻意不触碰独立 Holdout 基准 `LiveCodeBench`，确保下游泛化评测无构造偏差。\n",
    ]
    for k, v in decontam_res.stats.items():
        dec_lines.append(f"- **{k}**: `{v}`")
    dec_lines.append("\n## 语义去污阈值敏感性扫描表\n| 余弦阈值 | 命中条数 | 命中率 |\n| ---: | ---: | ---: |")
    for r in decontam_res.sensitivity_table:
        dec_lines.append(f"| {r['threshold']:.2f} | {r['semantic_hits']} | {r['hit_rate']:.2%} |")
    dec_lines.append("\n## Top 相似度审计表\n| Sample ID | Benchmark Task | N-gram 命中 | Max Cosine | 是否拦截 |")
    dec_lines.append("| :--- | :--- | :---: | ---: | :---: |")
    for r in decontam_res.top_audit_rows:
        dec_lines.append(f"| `{r['sample_id']}` | `{r['matched_task']}` | {r['ngram_hit']} | {r['max_cosine']:.4f} | {r['dropped']} |")
    p_dec.write_text("\n".join(dec_lines) + "\n", encoding="utf-8")
    paths["decontamination_report"] = p_dec

    return paths
```

`scripts/run_curation.py`:
```python
from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import numpy as np
import yaml

from src.common.async_llm import AsyncBatchLLMRunner, OpenAICompatibleBackend
from src.common.io import read_jsonl, save_parquet, write_jsonl
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.token_utils import TokenCounter
from src.curation.cleaning_funnel import CleaningConfig, effective_code_lines, run_cleaning_funnel
from src.curation.dedup import DedupConfig, SentenceTransformerEncoder, run_three_stage_dedup
from src.curation.decontamination import BenchmarkProblem, DecontamConfig, load_evalplus_benchmarks, run_dual_decontamination
from src.curation.loader import load_or_cache_raw_samples, sample_dirty_baseline
from src.curation.quality_classifier import (
    TEACHER_SYSTEM_PROMPT,
    ClassifierConfig,
    parse_teacher_score,
    stratified_sample_by_source,
    train_and_filter_quality,
)
from src.curation.report_writer import write_all_stage1_reports


class OfflineHashEncoder:
    """Deterministic zero-network encoder for --offline-mock CLI smoke tests."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            if "close elements" in t.lower():
                vecs.append(np.asarray([1.0] + [0.0] * 15, dtype=np.float32))
            else:
                digest = hashlib.sha256(t.encode("utf-8")).digest()
                seed_val = int.from_bytes(digest[:4], "little")
                rng = np.random.default_rng(seed_val)
                vecs.append(rng.normal(size=16).astype(np.float32))
        return np.asarray(vecs, dtype=np.float32)


def _offline_mock_benchmarks() -> list[BenchmarkProblem]:
    return [
        BenchmarkProblem(
            task_id="HumanEval/0",
            benchmark="humaneval_plus",
            entry_point="has_close_elements",
            prompt="Check if in given list of numbers, are any two numbers closer to each other than given threshold.",
        )
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 Code Corpus Curation Pipeline")
    parser.add_argument("--config", type=Path, default=Path("configs/curation.yaml"))
    parser.add_argument("--limit-per-source", type=int, default=None)
    parser.add_argument("--force-reload", action="store_true")
    parser.add_argument("--offline-fixture", type=Path, default=None)
    parser.add_argument(
        "--offline-mock",
        action="store_true",
        help="Run fully offline without HF/BGE/API calls (defaults fixture to tests/fixtures/offline_code_samples.jsonl)",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Override work_dir from config")
    parser.add_argument("--report-dir", type=Path, default=None, help="Override report_dir from config")
    parser.add_argument("--min-kept", type=int, default=None, help="Override hard minimum output assertion")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    work_dir = args.work_dir or Path(cfg["work_dir"])
    report_dir = args.report_dir or Path(cfg["report_dir"])
    offline_fixture = args.offline_fixture
    if args.offline_mock and offline_fixture is None:
        offline_fixture = Path("tests/fixtures/offline_code_samples.jsonl")
    timer = StageTimer()

    sources = cfg["sources"]
    if args.limit_per_source is not None:
        sources = [{**s, "sample_size": min(int(s["sample_size"]), args.limit_per_source)} for s in sources]

    raw_path = work_dir / "raw_dirty_pool.parquet"
    with timer.track("1_load_sources"):
        raw_samples = load_or_cache_raw_samples(sources, raw_path, seed=seed, force_reload=args.force_reload, offline_fixture=offline_fixture)

    raw_python_path = work_dir / "raw_python_dirty_pool.parquet"
    with timer.track("2_cleaning_funnel"):
        token_counter = TokenCounter(None if (args.offline_mock or offline_fixture) else cfg["tokenizer_name"])
        clean_res = run_cleaning_funnel(raw_samples, CleaningConfig(**cfg["cleaning"]), token_counter, seed=seed)
        python_dirty_dicts = [s.model_dump() for s in clean_res.python_dirty_pool]
        save_parquet(raw_python_path, python_dirty_dicts)
        # Sample Exp 1 / Exp 1' strictly from pure-Python dirty pool to isolate quality curation from language filtering
        write_jsonl(work_dir / "exp1_raw_dirty_8k.jsonl", sample_dirty_baseline(python_dirty_dicts, int(cfg["exp1_raw_baseline_size"]), seed=seed))
        write_jsonl(work_dir / "exp1_prime_raw_dirty_2k.jsonl", sample_dirty_baseline(python_dirty_dicts, int(cfg["exp1_prime_raw_baseline_size"]), seed=seed))
        write_jsonl(work_dir / "dropped_audit_samples.jsonl", clean_res.dropped_audit)

    with timer.track("3_three_stage_dedup"):
        encoder = OfflineHashEncoder() if args.offline_mock else SentenceTransformerEncoder(cfg["embedding_model"])
        dedup_res = run_three_stage_dedup(
            clean_res.kept,
            DedupConfig(**cfg["dedup"]),
            encoder=encoder,
            embedding_cache_path=work_dir / "embeddings.npz",
        )

    with timer.track("4_distill_classifier"):
        clf_cfg = cfg["classifier"]
        teacher_pool = stratified_sample_by_source(dedup_res.kept, int(clf_cfg["teacher_sample_size"]), seed=seed)
        if args.offline_mock:
            teacher_scores = {
                s.id: (4.2 if effective_code_lines(s.extracted_code) >= 5 else 2.0)
                for s in teacher_pool
            }
        else:
            api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
            if not api_key:
                raise RuntimeError("Please set DEEPSEEK_API_KEY or OPENAI_API_KEY for teacher quality labeling.")
            teacher_items = [{"id": s.id, "user_prompt": f"Instruction:\n{s.instruction[:1200]}\n\nCode:\n{s.extracted_code[:1800]}"} for s in teacher_pool]
            teacher_out = work_dir / "teacher_quality_labels.jsonl"
            backend = OpenAICompatibleBackend(api_key=api_key, base_url=clf_cfg["api_base_url"], model=clf_cfg["api_model"])
            runner = AsyncBatchLLMRunner(backend=backend, concurrency=int(clf_cfg["concurrency"]), max_budget_rmb=float(clf_cfg["max_budget_rmb"]))
            asyncio.run(runner.run_batch(teacher_items, output_path=teacher_out, system_prompt=TEACHER_SYSTEM_PROMPT, id_key="id"))
            teacher_scores = {str(r["id"]): sc for r in read_jsonl(teacher_out) if (sc := parse_teacher_score(r.get("raw_output"))) is not None}

        clf_res = train_and_filter_quality(
            dedup_res.kept,
            dedup_res.embeddings,
            teacher_scores,
            ClassifierConfig(float(clf_cfg["min_predicted_score"]), float(clf_cfg["drop_bottom_quantile"]), int(clf_cfg["cv_folds"])),
        )

    with timer.track("5_evalplus_decontam"):
        benchmarks = _offline_mock_benchmarks() if args.offline_mock else load_evalplus_benchmarks()
        decontam_res = run_dual_decontamination(
            clf_res.kept,
            benchmarks,
            DecontamConfig(**cfg["decontamination"]),
            encoder=encoder,
            sample_embeddings=dedup_res.embeddings,
        )

    min_kept = args.min_kept if args.min_kept is not None else int(cfg.get("min_kept_after_curation", 0))
    if args.limit_per_source is None and offline_fixture is None and not args.offline_mock and len(decontam_res.kept) < min_kept:
        raise RuntimeError(f"Output volume assertion failed: kept {len(decontam_res.kept)} < min_kept {min_kept}")

    clean_path = work_dir / "real_clean_pool.parquet"
    save_parquet(clean_path, [s.model_dump() for s in decontam_res.kept])
    report_paths = write_all_stage1_reports(report_dir, clean_res, dedup_res, clf_res, decontam_res, runtime_records=timer.records)
    write_manifest(
        work_dir / "stage1_manifest.json",
        stage="stage1_curation",
        config=cfg,
        outputs={"raw_dirty_pool": raw_path, "raw_python_dirty_pool": raw_python_path, "real_clean_pool": clean_path, **report_paths},
        metrics={"dedup": dedup_res.stats, "classifier": clf_res.cv_metrics, "decontam": decontam_res.stats, "runtime": timer.records},
    )
    print(f"Done! Kept {len(decontam_res.kept)} clean & decontaminated samples -> {clean_path}")


if __name__ == "__main__":
    main()
```

- [x] **Step 4: 运行全套测试并提交**

Run: `conda run -n cde-data pytest -v --durations=10`
Expected: 全套单元测试 + 离线 Fixture 端到端冒烟测试 `< 5s` 全部通过。
Commit:
```powershell
git add src/curation/report_writer.py scripts/run_curation.py tests/test_curation_e2e_smoke.py
git commit -m "feat(curation): add sensitivity-aware report writer, hard-assertion CLI, and offline e2e smoke test"
```
