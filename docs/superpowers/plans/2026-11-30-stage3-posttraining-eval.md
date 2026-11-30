# Stage 3: 入训体检、单卡 A800 严格因果后训练与统计严谨评测实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建端到端 Stage 3 后训练数据格式化与闭环评测工程（`src/formatting/`、`src/evaluation/`、`train_configs/`、`scripts/run_{format,onpolicy,grpo,eval_lcb,report}.py`），在本地 CPU 完成 **350 条通用防遗忘集抽取与 GSM8K/MMLU 10-gram 去污**、**Exp 1 / Exp 1' / Exp 2a / Exp 2b 严格因果四臂 ChatML 构建与统一 `max_steps` 预算对齐**、**`Qwen/Qwen3-4B-Base` 阻塞式 Token 级 Sanity Check**，并交付云端单卡 **A800 (80GB) 全程 bf16 LoRA** 一键训练与评测流水线（SFT + On-policy `K=8` DPO + Pass@8 精筛 vs 随机纯二元执行奖励 GRPO + EvalPlus 542 题 Bootstrap 95% CI & 配对 McNemar 检验 + `LiveCodeBench` post-2024-06 Functional Easy+Medium 独立 Holdout + `lm-eval` 通用回归 + Badcase 自动归因报告）。

**Architecture:** 延续 Stage 1/2 的 Core 零重依赖内核分层架构，所有纯数据/沙盒/统计逻辑放在 `src/formatting/` 与 `src/evaluation/`（直接复用 `src/common/{io,repro,schemas,token_utils}`、`src/curation/decontamination._word_ngrams`、`src/curation/cleaning_funnel.extract_python_code`、`src/synthesis/generator.strip_trailing_asserts` 与 `src/synthesis/sandbox_runner.run_batch_in_sandbox`），重 GPU 依赖（`vllm`、`trl`、`peft`、`llamafactory`、`evalplus`、`lm_eval`）仅在云端 CLI 运行期延迟导入，保证本地 CPU 与 GitHub Actions CI 全套离线单元测试（含 Stage 3 端到端冒烟）在 `< 5s` 内通过。

**Tech Stack:** Python 3.10 (conda `cde-data` 本地 CPU / 云端 Linux A800 80GB bf16), `pydantic`, `pyyaml`, `numpy`, `scipy`, `datasets`, `transformers` (`Qwen/Qwen3-4B-Base`), `LLaMA-Factory` (SFT/DPO), `TRL` + `vLLM` + `peft` (GRPO), `evalplus`, `lm-eval`, `pytest`, `ruff`.

---

## 文件结构总览（Milestone 3）

```text
code-data-engine/
├── configs/
│   └── experiments.yaml                       # Stage 3 全局配方：4个SFT臂、350通用防遗忘集、统一max_steps、双seed(42,123)、DPO/GRPO、Holdout与统计检验参数
├── src/
│   ├── formatting/
│   │   ├── __init__.py
│   │   ├── general_mix.py                     # 抽取 350 条非代码/非数学英文通用指令（tulu-3/ultrachat_200k + 离线兜底）+ GSM8K/MMLU 10-gram 去污
│   │   ├── dataset_builder.py                 # 构建 Exp 1 / Exp 1' / Exp 2a / Exp 2b ChatML 数据集、统一 max_steps 预算估算与 LLaMA-Factory dataset_info.json
│   │   └── sanity_check.py                    # 阻塞式 Qwen3-4B-Base Token 级体检器（无重复BOS/im_start、prompt==-100、<|im_end|>单Token监督、P99<=2048 & 截断<2%）
│   └── evaluation/
│       ├── __init__.py
│       ├── onpolicy_builder.py                # On-policy K=8 沙盒判题 + Pass@8 分桶：长度匹配(<=25%) DPO 偏好对 + GRPO 精筛(1/8~6/8) vs 随机对照池
│       ├── grpo_reward.py                     # 纯二元执行奖励（全通过 1.0 + 合法代码块格式 0.1）+ 3s 多进程沙盒强杀（TRL GRPOTrainer 兼容接口）
│       ├── stats.py                           # EvalPlus 542题 Micro Pass@1、1,000次 Bootstrap 95% CI、配对 McNemar p-value（p>0.05 显式标注统计噪声带）
│       ├── livecodebench_eval.py              # LiveCodeBench post-2024-06 Functional (LeetCode, starter_code) Easy+Medium 过滤、Prompt 与沙盒 Pass@1 评测
│       ├── badcase_analyzer.py                # 逐题对比 Exp 1' 错而目标臂对的修复样本，按报错根因分类并自动输出 3 组代码前后对照样例
│       └── report_writer.py                   # 汇总 EvalPlus + LiveCodeBench + lm-eval(GSM8K/MMLU) + Badcase 生成 reports/stage3_eval_report.md
├── scripts/
│   ├── run_format.py                          # Stage 3a CLI：本地 CPU 运行通用集去污、四臂格式化、dataset_info.json 与阻塞式 Sanity Check
│   ├── run_onpolicy.py                        # Stage 3b CLI：vLLM K=8 采样（支持 --mock-responses 离线测试）→ 沙盒判题 → 导出 DPO/GRPO 训练集
│   ├── run_grpo.py                            # Stage 3b CLI：单卡 A800 TRL GRPOTrainer + vLLM (bf16 LoRA) 纯二元执行奖励训练入口
│   ├── run_eval_lcb.py                        # Stage 3c CLI：LiveCodeBench post-2024-06 Functional Easy+Medium 推理与逐题沙盒评测
│   └── run_report.py                          # Stage 3c CLI：汇总所有评测产物并生成最终 reports/stage3_eval_report.md
├── train_configs/
│   ├── a800_sft_exp1_dirty8k.yaml             # Exp 1: 8K 纯Python脏池, 2 epochs, bf16 LoRA (r=32, alpha=64, template=qwen)
│   ├── a800_sft_exp1_prime_dirty2k.yaml       # Exp 1': 2K 纯Python脏池 + 350通用, 固定 max_steps, bf16 LoRA
│   ├── a800_sft_exp2a_clean2k.yaml            # Exp 2a: 2K 精真实 + 350通用, 同 max_steps, bf16 LoRA
│   ├── a800_sft_exp2b_mix2k.yaml              # Exp 2b: 1K 精真实 + 1K 合成 + 350通用, 同 max_steps, bf16 LoRA
│   ├── a800_dpo_exp3a_onpolicy.yaml           # Exp 3a: On-policy DPO (beta=0.1, lr=5e-6, bf16 LoRA)
│   ├── a800_grpo_exp3b_filtered.yaml          # Exp 3b-filtered: Pass@8 精筛(1/8~6/8) GRPO (纯二元奖励)
│   ├── a800_grpo_exp3b_random.yaml            # Exp 3b-random: 等步数未筛选随机题库 GRPO 对照
│   └── run_a800_pipeline.sh                   # 单卡 A800 (80GB) 一键训练 + 合并 + 采样 + 评测 + 报告脚本
└── tests/
    ├── test_general_mix.py
    ├── test_dataset_builder.py
    ├── test_sanity_check.py
    ├── test_onpolicy_builder.py
    ├── test_grpo_reward.py
    ├── test_eval_stats.py
    ├── test_livecodebench_eval.py
    ├── test_badcase_analyzer.py
    └── test_stage3_e2e_smoke.py
```

---

### Task 1: Stage 3 全局实验配置与模块骨架（`configs/experiments.yaml`, `src/formatting/__init__.py`, `src/evaluation/__init__.py`）

**Files:**
- Create: `configs/experiments.yaml`
- Create: `src/formatting/__init__.py`
- Create: `src/evaluation/__init__.py`

- [ ] **Step 1: 创建 `configs/experiments.yaml`、`src/formatting/__init__.py`、`src/evaluation/__init__.py`**

`configs/experiments.yaml`:
```yaml
seed: 42
core_sft_seeds: [42, 123]
base_model: "Qwen/Qwen3-4B-Base"
system_prompt: "You are a helpful, precise Python programming and general assistant. Follow instructions carefully and write clean, correct solutions."

inputs:
  exp1_dirty_8k: "data/curated/exp1_raw_dirty_8k.jsonl"
  exp1_prime_dirty_2k: "data/curated/exp1_prime_raw_dirty_2k.jsonl"
  real_clean_pool: "data/curated/real_clean_pool.parquet"
  verifiable_sft: "data/synthesized/verifiable_sft.jsonl"
  verifiable_rl_pool: "data/synthesized/verifiable_rl_pool.jsonl"

outputs:
  formatted_dir: "data/formatted"
  eval_dir: "outputs/eval"
  report_dir: "reports"

general_mix:
  target_count: 350
  decontam_ngram_n: 10
  max_scan_rows: 12000
  min_instruction_chars: 15
  min_response_chars: 30
  max_total_chars: 6000
  primary_dataset: "allenai/tulu-3-sft-mixture"
  fallback_dataset: "HuggingFaceH4/ultrachat_200k"

sft_arms:
  cutoff_len: 2048
  effective_batch_size: 16
  target_epochs_for_budget: 3.0
  unified_max_steps: 150
  exp1_dirty_8k_code_size: 8000
  exp1_prime_code_size: 2000
  exp2a_clean_code_size: 2000
  exp2b_real_code_size: 1000
  exp2b_synth_code_size: 1000

sanity_check:
  max_seq_len: 2048
  max_truncation_rate: 0.02
  im_start_token: "<|im_start|>"
  im_end_token: "<|im_end|>"

onpolicy:
  num_samples_k: 8
  temperature: 0.8
  top_p: 0.95
  max_new_tokens: 1024
  sandbox_timeout_sec: 3.0
  sandbox_max_workers: 8
  dpo_min_pass: 1
  dpo_max_pass: 7
  dpo_max_length_diff_ratio: 0.25
  grpo_min_pass: 1
  grpo_max_pass: 6

grpo_reward:
  pass_reward: 1.0
  format_reward: 0.1
  sandbox_timeout_sec: 3.0
  sandbox_max_workers: 8

evaluation:
  bootstrap_resamples: 1000
  confidence_level: 0.95
  significance_alpha: 0.05
  livecodebench:
    dataset_name: "livecodebench/code_generation_lite"
    version_tag: "release_v5"
    min_contest_date: "2024-06-01"
    platform: "leetcode"
    allowed_difficulties: ["easy", "medium"]
    sandbox_timeout_sec: 5.0
  lm_eval:
    gsm8k_limit: 200
    mmlu_limit: 400
```

`src/formatting/__init__.py`:
```python
"""Stage 3a dataset formatting, general anti-forgetting mix, and token-level sanity check."""
```

`src/evaluation/__init__.py`:
```python
"""Stage 3b/3c on-policy DPO/GRPO builders, execution rewards, statistical rigor, and evaluation reports."""
```

- [ ] **Step 2: 验证 YAML 解析与目录导入，并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -c "import yaml, src.formatting, src.evaluation; cfg = yaml.safe_load(open('configs/experiments.yaml', encoding='utf-8')); assert cfg['general_mix']['target_count'] == 350 and cfg['sft_arms']['unified_max_steps'] == 150; print('Stage 3 config OK')"
```
Expected: `Stage 3 config OK`.

Commit:
```powershell
git add configs/experiments.yaml src/formatting/__init__.py src/evaluation/__init__.py
git commit -m "feat(stage3): add experiments.yaml config and formatting/evaluation package skeletons"
```

---

### Task 2: 350 条通用防遗忘指令抽取与 GSM8K/MMLU 10-gram 去污（`src/formatting/general_mix.py`）

**Files:**
- Create: `src/formatting/general_mix.py`
- Test: `tests/test_general_mix.py`

> **核心契约（Spec 6.1）**：
> 1. 仅保留**纯非代码、非数学的英文通用单轮对话**（拦截代码块/编程语言关键词/LaTeX 算式/中文/空内容）；
> 2. 复用 `src/curation/decontamination._word_ngrams`，对 `GSM8K` 与 `MMLU` 评测集题面做 **10-gram 精确去污**，确保通用回归评测 0 污染；
> 3. 按 `seed=42` 确定性抽取固定 `350` 条（优先本地缓存 `data/formatted/general_350_clean.jsonl`，支持 `tulu-3` → `ultrachat_200k` 降级与离线 Fixture 测试）。

- [ ] **Step 1: 编写失败测试 `tests/test_general_mix.py`**

```python
from __future__ import annotations

from src.formatting.general_mix import (
    GeneralSample,
    filter_and_decontaminate_general,
    is_non_code_non_math_english,
)


def test_non_code_non_math_english_filter_rejects_code_math_and_non_english() -> None:
    assert is_non_code_non_math_english(
        "Explain three practical tips for organizing a productive morning routine.",
        "Start by preparing your to-do list the night before, hydrate upon waking, and block thirty minutes for deep focus.",
    )
    assert not is_non_code_non_math_english(
        "Write a Python function to reverse a linked list.",
        "Here is the code:\n```python\ndef rev(x): return x[::-1]\n```",
    )
    assert not is_non_code_non_math_english(
        "Solve the integral \\int_0^1 x^2 dx and compute the final equation.",
        "Using power rule we obtain 1/3.",
    )
    assert not is_non_code_non_math_english(
        "请帮我写一篇关于春天的散文。",
        "春天的风轻轻吹过田野，万物复苏。",
    )


def test_general_mix_decontaminates_gsm8k_mmlu_10gram_and_samples_deterministically() -> None:
    contaminated_prompt = (
        "Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning "
        "and bakes muffins for her friends every day."
    )
    eval_texts = [
        "Janet ducks lay sixteen eggs per day and she eats three for breakfast every morning and bakes muffins."
    ]
    candidates = [
        GeneralSample(
            id="bad_code",
            source="tulu3",
            instruction="Write a Python script using def solve(): pass",
            response="```python\ndef solve():\n    return 1\n```",
        ),
        GeneralSample(
            id="bad_decontam",
            source="tulu3",
            instruction=contaminated_prompt,
            response="This should be removed because it shares a 10-gram with the GSM8K benchmark.",
        ),
    ]
    for i in range(10):
        candidates.append(
            GeneralSample(
                id=f"clean_{i:02d}",
                source="tulu3",
                instruction=f"Summarize key leadership principles for collaborative team project number {i} in daily work.",
                response=f"Clear communication, shared goals, and timely feedback are essential for project {i} to succeed smoothly.",
            )
        )

    res_a = filter_and_decontaminate_general(
        candidates=candidates,
        eval_reference_texts=eval_texts,
        target_count=5,
        ngram_n=10,
        seed=42,
    )
    res_b = filter_and_decontaminate_general(
        candidates=candidates,
        eval_reference_texts=eval_texts,
        target_count=5,
        ngram_n=10,
        seed=42,
    )
    assert [s.id for s in res_a.kept] == [s.id for s in res_b.kept]
    assert len(res_a.kept) == 5
    assert all(s.id.startswith("clean_") for s in res_a.kept)
    assert res_a.stats["decontam_dropped"] == 1
    assert res_a.stats["domain_or_lang_dropped"] == 1
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_general_mix.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.formatting.general_mix'`.

- [ ] **Step 3: 实现 `src/formatting/general_mix.py`**

```python
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.io import read_jsonl, write_jsonl
from src.curation.decontamination import _word_ngrams

CODE_SIGNAL_RE = re.compile(
    r"(```|def\s+\w+\s*\(|class\s+\w+|import\s+\w+|#include|public\s+static|SELECT\s+.+\s+FROM|"
    r"\b(?:python|javascript|typescript|java|c\+\+|golang|rust|sql|html|css|regex|algorithm|leetcode|debugging|compile)\b)",
    re.IGNORECASE,
)
MATH_SIGNAL_RE = re.compile(
    r"(\\frac|\\int|\\sum|\\sqrt|\\begin\{|(?:\$[^$]+\$)|\b(?:equation|integral|derivative|theorem|polynomial|"
    r"probability|algebra|geometry|calculus|matrix|eigenvalue|calculate|arithmetic|gsm8k|mmlu)\b)",
    re.IGNORECASE,
)
NON_LATIN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")


@dataclass(frozen=True)
class GeneralSample:
    id: str
    source: str
    instruction: str
    response: str

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.id,
            "source": self.source,
            "instruction": self.instruction,
            "response": self.response,
        }


@dataclass
class GeneralMixResult:
    kept: list[GeneralSample]
    stats: dict[str, Any]


def is_non_code_non_math_english(
    instruction: str,
    response: str,
    min_instruction_chars: int = 15,
    min_response_chars: int = 30,
    max_total_chars: int = 6000,
) -> bool:
    inst = instruction.strip()
    resp = response.strip()
    if len(inst) < min_instruction_chars or len(resp) < min_response_chars:
        return False
    combined = f"{inst}\n{resp}"
    if len(combined) > max_total_chars:
        return False
    if NON_LATIN_RE.search(combined):
        return False
    ascii_letters = sum(1 for ch in combined if ("a" <= ch.lower() <= "z"))
    if ascii_letters / max(len(combined), 1) < 0.55:
        return False
    if CODE_SIGNAL_RE.search(combined) or MATH_SIGNAL_RE.search(combined):
        return False
    return True


def filter_and_decontaminate_general(
    candidates: list[GeneralSample],
    eval_reference_texts: list[str],
    target_count: int = 350,
    ngram_n: int = 10,
    seed: int = 42,
    min_instruction_chars: int = 15,
    min_response_chars: int = 30,
    max_total_chars: int = 6000,
) -> GeneralMixResult:
    eval_ngrams: set[tuple[str, ...]] = set()
    for txt in eval_reference_texts:
        eval_ngrams.update(_word_ngrams(txt, ngram_n))

    clean_pool: list[GeneralSample] = []
    seen_inst: set[str] = set()
    domain_dropped = 0
    decontam_dropped = 0
    dedup_dropped = 0

    for item in candidates:
        if not is_non_code_non_math_english(
            item.instruction,
            item.response,
            min_instruction_chars=min_instruction_chars,
            min_response_chars=min_response_chars,
            max_total_chars=max_total_chars,
        ):
            domain_dropped += 1
            continue
        norm_key = re.sub(r"\s+", " ", item.instruction.strip().lower())
        if norm_key in seen_inst:
            dedup_dropped += 1
            continue
        seen_inst.add(norm_key)

        sample_ngrams = _word_ngrams(f"{item.instruction}\n{item.response}", ngram_n)
        if eval_ngrams and any(ng in eval_ngrams for ng in sample_ngrams):
            decontam_dropped += 1
            continue
        clean_pool.append(item)

    if len(clean_pool) < target_count:
        raise RuntimeError(
            f"Insufficient clean general samples after filtering/decontamination: {len(clean_pool)} < {target_count}"
        )

    rng = random.Random(seed)
    chosen = list(clean_pool)
    rng.shuffle(chosen)
    kept = chosen[:target_count]
    stats = {
        "input_candidates": len(candidates),
        "domain_or_lang_dropped": domain_dropped,
        "exact_dedup_dropped": dedup_dropped,
        "decontam_dropped": decontam_dropped,
        "clean_pool_available": len(clean_pool),
        "kept_count": len(kept),
        "eval_reference_count": len(eval_reference_texts),
        "ngram_n": ngram_n,
    }
    return GeneralMixResult(kept=kept, stats=stats)


def load_gsm8k_mmlu_reference_texts(gsm8k_limit: int = 1319, mmlu_limit: int = 2000) -> list[str]:
    """Load GSM8K and MMLU test prompts for 10-gram decontamination of general anti-forgetting data."""
    from datasets import load_dataset

    refs: list[str] = []
    try:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds_gsm):
            if idx >= gsm8k_limit:
                break
            refs.append(str(row.get("question", "")))
    except Exception as exc:  # noqa: BLE001
        print(f"[Warn] Unable to load openai/gsm8k for general decontam: {exc}", flush=True)

    try:
        ds_mmlu = load_dataset("cais/mmlu", "all", split="test", streaming=True)
        for idx, row in enumerate(ds_mmlu):
            if idx >= mmlu_limit:
                break
            q = str(row.get("question", ""))
            choices = " ".join(str(c) for c in (row.get("choices") or []))
            refs.append(f"{q} {choices}".strip())
    except Exception as exc:  # noqa: BLE001
        print(f"[Warn] Unable to load cais/mmlu for general decontam: {exc}", flush=True)

    return refs


def _extract_first_turn_pair(messages: list[dict[str, Any]]) -> tuple[str, str] | None:
    user_msg = ""
    asst_msg = ""
    for m in messages:
        role = str(m.get("role", "")).lower()
        content = str(m.get("content", "")).strip()
        if not user_msg and role == "user":
            user_msg = content
        elif user_msg and role == "assistant":
            asst_msg = content
            break
    if user_msg and asst_msg:
        return user_msg, asst_msg
    return None


def fetch_general_candidates_from_hf(
    primary_dataset: str = "allenai/tulu-3-sft-mixture",
    fallback_dataset: str = "HuggingFaceH4/ultrachat_200k",
    max_scan_rows: int = 12000,
) -> list[GeneralSample]:
    from datasets import load_dataset

    candidates: list[GeneralSample] = []
    specs = [
        (primary_dataset, "train", "tulu3"),
        (fallback_dataset, "train_sft", "ultrachat_200k"),
    ]
    for ds_name, split_name, tag in specs:
        try:
            stream = load_dataset(ds_name, split=split_name, streaming=True)
            for idx, row in enumerate(stream):
                if idx >= max_scan_rows:
                    break
                src_sub = str(row.get("source", "")).lower()
                if any(bad in src_sub for bad in ("code", "math", "gsm", "numina", "evol_code", "opc")):
                    continue
                msgs = row.get("messages")
                if not isinstance(msgs, list):
                    continue
                pair = _extract_first_turn_pair(msgs)
                if pair is None:
                    continue
                candidates.append(
                    GeneralSample(
                        id=f"gen_{tag}_{idx:06d}",
                        source=f"{tag}:{src_sub}" if src_sub else tag,
                        instruction=pair[0],
                        response=pair[1],
                    )
                )
            if len(candidates) >= 1500:
                break
        except Exception as exc:  # noqa: BLE001
            print(f"[Warn] Failed streaming {ds_name} ({split_name}): {exc}", flush=True)
    return candidates


def load_or_build_general_mix(
    cache_path: Path,
    target_count: int = 350,
    ngram_n: int = 10,
    seed: int = 42,
    offline_candidates: list[GeneralSample] | None = None,
    eval_reference_texts: list[str] | None = None,
    primary_dataset: str = "allenai/tulu-3-sft-mixture",
    fallback_dataset: str = "HuggingFaceH4/ultrachat_200k",
    max_scan_rows: int = 12000,
    force_rebuild: bool = False,
) -> GeneralMixResult:
    if cache_path.exists() and not force_rebuild:
        rows = read_jsonl(cache_path)
        if len(rows) >= target_count:
            kept = [GeneralSample(**r) for r in rows[:target_count]]
            return GeneralMixResult(
                kept=kept,
                stats={"cached": True, "kept_count": len(kept), "cache_path": str(cache_path)},
            )

    candidates = (
        offline_candidates
        if offline_candidates is not None
        else fetch_general_candidates_from_hf(
            primary_dataset=primary_dataset,
            fallback_dataset=fallback_dataset,
            max_scan_rows=max_scan_rows,
        )
    )
    refs = eval_reference_texts if eval_reference_texts is not None else load_gsm8k_mmlu_reference_texts()
    res = filter_and_decontaminate_general(
        candidates=candidates,
        eval_reference_texts=refs,
        target_count=target_count,
        ngram_n=ngram_n,
        seed=seed,
    )
    write_jsonl(cache_path, [s.to_dict() for s in res.kept])
    return res
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_general_mix.py -v
```
Expected: `2 passed`, ruff 0 errors.

Commit:
```powershell
git add src/formatting/general_mix.py tests/test_general_mix.py
git commit -m "feat(formatting): add 350-sample non-code/non-math general mix filter with GSM8K/MMLU 10-gram decontamination"
```

---

### Task 3: 严格因果四臂数据集构建器、预算对齐与 `dataset_info.json` 导出（`src/formatting/dataset_builder.py`）

**Files:**
- Create: `src/formatting/dataset_builder.py`
- Test: `tests/test_dataset_builder.py`

> **核心因果契约（Spec 6.1 & 6.3）**：
> - **`Exp 1`**（多而脏上限）：`8,000` 条纯 Python 原始脏池（`exp1_raw_dirty_8k.jsonl`）；
> - **`Exp 1'`**（同量脏对照）：`2,000` 条纯 Python 原始脏池（`exp1_prime_raw_dirty_2k.jsonl`）+ 固定 `350` 条通用；
> - **`Exp 2a`**（上游清洗臂）：从 `real_clean_pool.parquet` 按 `seed=42` 确定性分层抽样 `2,000` 条 + 同一份 `350` 条通用；
> - **`Exp 2b`**（真实+合成臂）：严格取 `Exp 2a` 的前 `1,000` 条真实精筛（使真实部分作为严格子集以最小化抽样方差）+ `1,000` 条 `verifiable_sft.jsonl` + 同一份 `350` 条通用；
> - 全部导出为 LLaMA-Factory 原生 `sharegpt` 格式（`conversations: [{"from": "system"|"human"|"gpt", "value": ...}]`），同时生成 `data/formatted/dataset_info.json`（含 SFT 四臂与后续 DPO 偏好对注册条目），并统计各臂 Token 总量与 `packing=true` 下的建议统一 `max_steps`。

- [ ] **Step 1: 编写失败测试 `tests/test_dataset_builder.py`**

```python
from __future__ import annotations

import json
from pathlib import Path

from src.common.io import save_parquet, write_jsonl
from src.formatting.dataset_builder import (
    ArmBuildConfig,
    build_all_sft_arms,
    estimate_unified_max_steps,
)
from src.formatting.general_mix import GeneralSample


def _make_code_rows(prefix: str, count: int) -> list[dict]:
    return [
        {
            "id": f"{prefix}_{i:04d}",
            "source": "evol_instruct_code" if i % 2 == 0 else "magicoder_oss",
            "instruction": f"Write a Python function f_{i}(x) that returns x + {i}.",
            "response": f"Here is the function:\n```python\ndef f_{i}(x):\n    return x + {i}\n```",
            "extracted_code": f"def f_{i}(x):\n    return x + {i}",
            "prompt_tokens": 20,
            "response_tokens": 30,
            "quality_score": 4.0,
            "meta": {},
        }
        for i in range(count)
    ]


def _make_synth_rows(count: int) -> list[dict]:
    return [
        {
            "slot_id": f"synth_{i:05d}",
            "mode": "simula_xcoder",
            "taxonomy_path": "algorithms/dp",
            "difficulty": "hard",
            "problem_statement": f"Implement `solve_{i}(n: int) -> int` returning n * 2 + {i}.",
            "entry_point": f"solve_{i}",
            "reference_response": f"Compute result directly.\n```python\ndef solve_{i}(n: int) -> int:\n    return n * 2 + {i}\n```",
            "reference_solution": f"def solve_{i}(n: int) -> int:\n    return n * 2 + {i}",
            "unit_tests": f"assert solve_{i}(1) == {2 + i}",
        }
        for i in range(count)
    ]


def test_build_all_sft_arms_strict_causal_composition_and_dataset_info(tmp_path: Path) -> None:
    d8k = tmp_path / "dirty_8k.jsonl"
    d2k = tmp_path / "dirty_2k.jsonl"
    clean_pq = tmp_path / "clean.parquet"
    synth_sft = tmp_path / "verifiable_sft.jsonl"
    out_dir = tmp_path / "formatted"

    write_jsonl(d8k, _make_code_rows("d8k", 40))
    write_jsonl(d2k, _make_code_rows("d2k", 20))
    save_parquet(clean_pq, _make_code_rows("clean", 30))
    write_jsonl(synth_sft, _make_synth_rows(10))
    general = [
        GeneralSample(
            id=f"gen_{i:03d}",
            source="tulu3",
            instruction=f"Share two study habits for topic {i}.",
            response=f"Use active recall and spaced repetition when reviewing topic {i}.",
        )
        for i in range(5)
    ]

    cfg = ArmBuildConfig(
        exp1_dirty_8k_path=d8k,
        exp1_prime_dirty_2k_path=d2k,
        real_clean_pool_path=clean_pq,
        verifiable_sft_path=synth_sft,
        output_dir=out_dir,
        system_prompt="You are a helpful assistant.",
        exp1_code_size=40,
        exp1_prime_code_size=20,
        exp2a_clean_code_size=20,
        exp2b_real_code_size=10,
        exp2b_synth_code_size=10,
        cutoff_len=2048,
        effective_batch_size=16,
        target_epochs_for_budget=3.0,
        seed=42,
    )
    summary = build_all_sft_arms(cfg=cfg, general_samples=general, token_counter=None)

    assert summary["arms"]["exp1_dirty_8k"]["count"] == 40
    assert summary["arms"]["exp1_prime_dirty_2k"]["count"] == 25
    assert summary["arms"]["exp2a_clean_2k"]["count"] == 25
    assert summary["arms"]["exp2b_mix_2k"]["count"] == 25

    # Verify Exp 2b real subset is strictly contained inside Exp 2a real set, and general 5 are identical across 1'/2a/2b
    exp2a_rows = [json.loads(line) for line in (out_dir / "exp2a_clean_2k.jsonl").read_text(encoding="utf-8").splitlines()]
    exp2b_rows = [json.loads(line) for line in (out_dir / "exp2b_mix_2k.jsonl").read_text(encoding="utf-8").splitlines()]
    exp1p_rows = [json.loads(line) for line in (out_dir / "exp1_prime_dirty_2k.jsonl").read_text(encoding="utf-8").splitlines()]

    exp2a_real_ids = {r["sample_id"] for r in exp2a_rows if r["origin"] == "real_clean"}
    exp2b_real_ids = {r["sample_id"] for r in exp2b_rows if r["origin"] == "real_clean"}
    exp2b_synth_ids = {r["sample_id"] for r in exp2b_rows if r["origin"] == "verifiable_sft"}
    assert len(exp2b_real_ids) == 10
    assert exp2b_real_ids.issubset(exp2a_real_ids)
    assert len(exp2b_synth_ids) == 10

    gen_1p = {r["sample_id"] for r in exp1p_rows if r["origin"] == "general_mix"}
    gen_2a = {r["sample_id"] for r in exp2a_rows if r["origin"] == "general_mix"}
    gen_2b = {r["sample_id"] for r in exp2b_rows if r["origin"] == "general_mix"}
    assert gen_1p == gen_2a == gen_2b
    assert len(gen_2a) == 5

    # Verify ShareGPT conversations format and dataset_info.json
    sample_conv = exp2b_rows[0]["conversations"]
    assert [m["from"] for m in sample_conv] == ["system", "human", "gpt"]
    ds_info = json.loads((out_dir / "dataset_info.json").read_text(encoding="utf-8"))
    for key in ("exp1_dirty_8k", "exp1_prime_dirty_2k", "exp2a_clean_2k", "exp2b_mix_2k", "exp3a_onpolicy_dpo"):
        assert key in ds_info

    steps = estimate_unified_max_steps(
        arm_total_tokens={"exp1_prime_dirty_2k": 1_000_000, "exp2a_clean_2k": 1_200_000, "exp2b_mix_2k": 1_100_000},
        cutoff_len=2048,
        effective_batch_size=16,
        target_epochs=3.0,
    )
    assert steps >= 100
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_dataset_builder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.formatting.dataset_builder'`.

- [ ] **Step 3: 实现 `src/formatting/dataset_builder.py`**

```python
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.io import read_jsonl, read_parquet, write_jsonl
from src.common.token_utils import TokenCounter
from src.formatting.general_mix import GeneralSample
from src.synthesis.generator import build_blind_solution_prompt


@dataclass
class ArmBuildConfig:
    exp1_dirty_8k_path: Path
    exp1_prime_dirty_2k_path: Path
    real_clean_pool_path: Path
    verifiable_sft_path: Path
    output_dir: Path
    system_prompt: str
    exp1_code_size: int = 8000
    exp1_prime_code_size: int = 2000
    exp2a_clean_code_size: int = 2000
    exp2b_real_code_size: int = 1000
    exp2b_synth_code_size: int = 1000
    cutoff_len: int = 2048
    effective_batch_size: int = 16
    target_epochs_for_budget: float = 3.0
    seed: int = 42


def to_sharegpt_row(
    sample_id: str,
    origin: str,
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "origin": origin,
        "conversations": [
            {"from": "system", "value": system_prompt.strip()},
            {"from": "human", "value": user_prompt.strip()},
            {"from": "gpt", "value": assistant_response.strip()},
        ],
    }


def _stratified_select_by_source(rows: list[dict[str, Any]], k: int, seed: int) -> list[dict[str, Any]]:
    if len(rows) < k:
        raise RuntimeError(f"Not enough rows in real_clean_pool: {len(rows)} < {k}")
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)

    total = len(rows)
    selected: list[dict[str, Any]] = []
    leftovers: list[dict[str, Any]] = []
    for src in sorted(by_src):
        grp = list(by_src[src])
        rng.shuffle(grp)
        quota = min(len(grp), max(1, round(k * (len(grp) / total))))
        selected.extend(grp[:quota])
        leftovers.extend(grp[quota:])

    if len(selected) > k:
        rng.shuffle(selected)
        selected = selected[:k]
    elif len(selected) < k:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: k - len(selected)])

    rng.shuffle(selected)
    return selected


def estimate_unified_max_steps(
    arm_total_tokens: dict[str, int],
    cutoff_len: int = 2048,
    effective_batch_size: int = 16,
    target_epochs: float = 3.0,
) -> int:
    if not arm_total_tokens:
        return 1
    vals = sorted(arm_total_tokens.values())
    median_tokens = vals[len(vals) // 2]
    packed_seqs_per_epoch = max(1.0, median_tokens / float(cutoff_len))
    steps = math.ceil((packed_seqs_per_epoch * target_epochs) / float(effective_batch_size))
    return max(1, int(steps))


def write_llamafactory_dataset_info(output_dir: Path) -> Path:
    info: dict[str, Any] = {}
    for arm_name in ("exp1_dirty_8k", "exp1_prime_dirty_2k", "exp2a_clean_2k", "exp2b_mix_2k"):
        info[arm_name] = {
            "file_name": f"{arm_name}.jsonl",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
            "tags": {
                "role_tag": "from",
                "content_tag": "value",
                "user_tag": "human",
                "assistant_tag": "gpt",
                "system_tag": "system",
            },
        }
    info["exp3a_onpolicy_dpo"] = {
        "file_name": "exp3a_onpolicy_dpo.jsonl",
        "formatting": "sharegpt",
        "ranking": True,
        "columns": {
            "messages": "conversations",
            "chosen": "chosen",
            "rejected": "rejected",
        },
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
            "system_tag": "system",
        },
    }
    info_path = output_dir / "dataset_info.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info_path


def build_all_sft_arms(
    cfg: ArmBuildConfig,
    general_samples: list[GeneralSample],
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    counter = token_counter or TokenCounter(tokenizer_name=None)
    rng = random.Random(cfg.seed)

    dirty_8k_raw = read_jsonl(cfg.exp1_dirty_8k_path)
    dirty_2k_raw = read_jsonl(cfg.exp1_prime_dirty_2k_path)
    clean_pool_raw = read_parquet(cfg.real_clean_pool_path)
    synth_sft_raw = read_jsonl(cfg.verifiable_sft_path)

    if len(dirty_8k_raw) < cfg.exp1_code_size:
        raise RuntimeError(f"dirty_8k has {len(dirty_8k_raw)} < {cfg.exp1_code_size}")
    if len(dirty_2k_raw) < cfg.exp1_prime_code_size:
        raise RuntimeError(f"dirty_2k has {len(dirty_2k_raw)} < {cfg.exp1_prime_code_size}")
    if len(synth_sft_raw) < cfg.exp2b_synth_code_size:
        raise RuntimeError(f"verifiable_sft has {len(synth_sft_raw)} < {cfg.exp2b_synth_code_size}")

    clean_2k = _stratified_select_by_source(clean_pool_raw, cfg.exp2a_clean_code_size, seed=cfg.seed)
    clean_1k_subset = clean_2k[: cfg.exp2b_real_code_size]

    synth_shuffled = list(synth_sft_raw)
    rng.shuffle(synth_shuffled)
    synth_1k = synth_shuffled[: cfg.exp2b_synth_code_size]

    gen_rows = [
        to_sharegpt_row(g.id, "general_mix", cfg.system_prompt, g.instruction, g.response)
        for g in general_samples
    ]

    def _from_code(rows: list[dict[str, Any]], origin: str) -> list[dict[str, Any]]:
        return [
            to_sharegpt_row(str(r["id"]), origin, cfg.system_prompt, str(r["instruction"]), str(r["response"]))
            for r in rows
        ]

    def _from_synth(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in rows:
            prompt = build_blind_solution_prompt(str(r["problem_statement"]), str(r["entry_point"]))
            out.append(
                to_sharegpt_row(
                    str(r["slot_id"]),
                    "verifiable_sft",
                    cfg.system_prompt,
                    prompt,
                    str(r["reference_response"]),
                )
            )
        return out

    arms_data: dict[str, list[dict[str, Any]]] = {
        "exp1_dirty_8k": _from_code(dirty_8k_raw[: cfg.exp1_code_size], "raw_dirty_python"),
        "exp1_prime_dirty_2k": _from_code(dirty_2k_raw[: cfg.exp1_prime_code_size], "raw_dirty_python") + list(gen_rows),
        "exp2a_clean_2k": _from_code(clean_2k, "real_clean") + list(gen_rows),
        "exp2b_mix_2k": _from_code(clean_1k_subset, "real_clean") + _from_synth(synth_1k) + list(gen_rows),
    }

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    arm_stats: dict[str, dict[str, Any]] = {}
    comparable_tokens: dict[str, int] = {}

    for idx, (arm_name, rows) in enumerate(arms_data.items()):
        arm_rng = random.Random(cfg.seed + idx * 17)
        arm_rng.shuffle(rows)
        out_path = cfg.output_dir / f"{arm_name}.jsonl"
        write_jsonl(out_path, rows)

        total_toks = sum(
            counter.count("\n".join(m["value"] for m in r["conversations"]))
            for r in rows
        )
        arm_stats[arm_name] = {
            "path": str(out_path),
            "count": len(rows),
            "total_tokens_approx": total_toks,
            "avg_tokens_approx": round(total_toks / max(len(rows), 1), 1),
        }
        if arm_name in ("exp1_prime_dirty_2k", "exp2a_clean_2k", "exp2b_mix_2k"):
            comparable_tokens[arm_name] = total_toks

    ds_info_path = write_llamafactory_dataset_info(cfg.output_dir)
    recommended_max_steps = estimate_unified_max_steps(
        arm_total_tokens=comparable_tokens,
        cutoff_len=cfg.cutoff_len,
        effective_batch_size=cfg.effective_batch_size,
        target_epochs=cfg.target_epochs_for_budget,
    )
    return {
        "arms": arm_stats,
        "dataset_info": str(ds_info_path),
        "recommended_unified_max_steps": recommended_max_steps,
    }
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_dataset_builder.py -v
```
Expected: `1 passed`, ruff 0 errors.

Commit:
```powershell
git add src/formatting/dataset_builder.py tests/test_dataset_builder.py
git commit -m "feat(formatting): add causal 4-arm SFT builder, unified max_steps estimator, and LLaMA-Factory dataset_info"
```

---

### Task 4: `Qwen/Qwen3-4B-Base` 阻塞式 Token 级 Sanity Check 体检器与 Stage 3a CLI（`src/formatting/sanity_check.py`, `scripts/run_format.py`）

**Files:**
- Create: `src/formatting/sanity_check.py`
- Create: `scripts/run_format.py`
- Test: `tests/test_sanity_check.py`

> **Base 模型排雷核心契约（Spec 6.2，已按本地真实 `Qwen/Qwen3-4B-Base` Tokenizer 实测校准：`im_start=151644`, `im_end=151645`, `eos=<|endoftext|>=151643`, `bos=None`）**：
> 阻断式核验 4 项全绿，任一项失败直接抛 `SanityCheckError` 阻止入训：
> 1. **无重复 BOS / 无重复 `<|im_start|>` 头部**；
> 2. **Prompt Loss Mask**：`system` + `user` + `<|im_start|>assistant\n` 所有 Token 的 `labels == -100`；
> 3. **Assistant `<|im_end|>` EOS 监督**：`<|im_end|>` 必须被编码为单个特殊 Token（而非拆成普通子词），出现在 Assistant 响应末尾，且 `labels == im_end_id != -100`；
> 4. **长度分布安全线**：全量 `P99 <= 2048` 且截断率 `< 2.0%`。

- [ ] **Step 1: 编写失败测试 `tests/test_sanity_check.py`**

```python
from __future__ import annotations

import pytest

from src.formatting.sanity_check import (
    SanityCheckConfig,
    SanityCheckError,
    build_chatml_ids_and_labels,
    run_blocking_sanity_check,
)


class MockQwenTokenizer:
    bos_token_id = None
    eos_token_id = 151643
    _special = {"<|im_start|>": 151644, "<|im_end|>": 151645}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._special.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for sp, sp_id in self._special.items():
                if text.startswith(sp, i):
                    ids.append(sp_id)
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            j = i
            while j < len(text) and not any(text.startswith(sp, j) for sp in self._special) and not text[j].isspace():
                j += 1
            if j == i:
                ids.append(10 + (ord(text[i]) % 50))
                i += 1
            else:
                ids.append(100 + (abs(hash(text[i:j])) % 10000))
                i = j
        return ids


def _sample_row(user: str = "Write add(a, b).", asst: str = "```python\ndef add(a, b):\n    return a + b\n```") -> dict:
    return {
        "sample_id": "s1",
        "conversations": [
            {"from": "system", "value": "You are a helpful assistant."},
            {"from": "human", "value": user},
            {"from": "gpt", "value": asst},
        ],
    }


def test_build_chatml_ids_and_labels_masks_prompt_and_supervises_im_end() -> None:
    tok = MockQwenTokenizer()
    item = build_chatml_ids_and_labels(_sample_row()["conversations"], tok)
    assert item.prompt_len > 0
    assert all(lb == -100 for lb in item.labels[: item.prompt_len])
    assert item.im_end_id == 151645
    assert item.input_ids[item.assistant_im_end_index] == 151645
    assert item.labels[item.assistant_im_end_index] == 151645


def test_blocking_sanity_check_passes_clean_and_blocks_bad_truncation() -> None:
    tok = MockQwenTokenizer()
    rows = [_sample_row() for _ in range(10)]
    report = run_blocking_sanity_check(
        arm_name="exp2b_mix_2k",
        rows=rows,
        tokenizer=tok,
        config=SanityCheckConfig(max_seq_len=2048, max_truncation_rate=0.02),
    )
    assert report["passed"] is True
    assert report["im_end_supervised_rate"] == 1.0
    assert report["truncation_rate"] == 0.0

    # Inject overly long sequence exceeding max_seq_len=32 to verify blocking assertion
    long_rows = [_sample_row(asst=" ".join(["token"] * 60)) for _ in range(5)]
    with pytest.raises(SanityCheckError, match="Truncation|P99"):
        run_blocking_sanity_check(
            arm_name="bad_arm",
            rows=long_rows,
            tokenizer=tok,
            config=SanityCheckConfig(max_seq_len=32, max_truncation_rate=0.02),
        )
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_sanity_check.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.formatting.sanity_check'`.

- [ ] **Step 3: 实现 `src/formatting/sanity_check.py` 与 `scripts/run_format.py`**

`src/formatting/sanity_check.py`:
```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class SanityCheckError(RuntimeError):
    """Raised when any blocking token-level SFT sanity check invariant fails."""


class TokenizerLike(Protocol):
    bos_token_id: int | None
    eos_token_id: int | None

    def convert_tokens_to_ids(self, token: str) -> int: ...
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


@dataclass
class SanityCheckConfig:
    max_seq_len: int = 2048
    max_truncation_rate: float = 0.02
    im_start_token: str = "<|im_start|>"
    im_end_token: str = "<|im_end|>"
    enforce_length_gate: bool = True


@dataclass
class TokenizedChatML:
    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    im_start_id: int
    im_end_id: int
    assistant_im_end_index: int


def build_chatml_ids_and_labels(
    conversations: list[dict[str, str]],
    tokenizer: TokenizerLike,
    im_start_token: str = "<|im_start|>",
    im_end_token: str = "<|im_end|>",
) -> TokenizedChatML:
    im_start_ids = tokenizer.encode(im_start_token, add_special_tokens=False)
    im_end_ids = tokenizer.encode(im_end_token, add_special_tokens=False)
    if len(im_start_ids) != 1 or len(im_end_ids) != 1:
        raise SanityCheckError(
            f"Special tokens must encode to single atomic IDs: im_start={im_start_ids}, im_end={im_end_ids}"
        )
    im_start_id = im_start_ids[0]
    im_end_id = im_end_ids[0]

    sys_text = ""
    user_text = ""
    asst_text = ""
    for msg in conversations:
        role = msg.get("from") or msg.get("role")
        val = str(msg.get("value") if "value" in msg else msg.get("content", ""))
        if role == "system":
            sys_text = val
        elif role in ("human", "user"):
            user_text = val
        elif role in ("gpt", "assistant"):
            asst_text = val

    if not user_text or not asst_text:
        raise SanityCheckError("Conversation missing required human/user or gpt/assistant turn")

    prefix = (
        f"{im_start_token}system\n{sys_text}{im_end_token}\n"
        f"{im_start_token}user\n{user_text}{im_end_token}\n"
        f"{im_start_token}assistant\n"
    )
    answer_body = f"{asst_text}{im_end_token}"
    trailing_nl = "\n"

    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    body_ids = tokenizer.encode(answer_body, add_special_tokens=False)
    nl_ids = tokenizer.encode(trailing_nl, add_special_tokens=False)

    if not body_ids or body_ids[-1] != im_end_id:
        raise SanityCheckError(f"Assistant turn does not end with atomic {im_end_token} token (id={im_end_id})")

    input_ids = prefix_ids + body_ids + nl_ids
    labels = [-100] * len(prefix_ids) + list(body_ids) + [-100] * len(nl_ids)
    assistant_im_end_idx = len(prefix_ids) + len(body_ids) - 1

    return TokenizedChatML(
        input_ids=input_ids,
        labels=labels,
        prompt_len=len(prefix_ids),
        im_start_id=im_start_id,
        im_end_id=im_end_id,
        assistant_im_end_index=assistant_im_end_idx,
    )


def run_blocking_sanity_check(
    arm_name: str,
    rows: list[dict[str, Any]],
    tokenizer: TokenizerLike,
    config: SanityCheckConfig | None = None,
) -> dict[str, Any]:
    cfg = config or SanityCheckConfig()
    if not rows:
        raise SanityCheckError(f"[{arm_name}] Empty dataset cannot pass sanity check")

    lengths: list[int] = []
    dup_bos_count = 0
    prompt_mask_ok = 0
    im_end_supervised_ok = 0
    truncated_count = 0

    for row in rows:
        item = build_chatml_ids_and_labels(
            row["conversations"],
            tokenizer=tokenizer,
            im_start_token=cfg.im_start_token,
            im_end_token=cfg.im_end_token,
        )
        ids = item.input_ids
        lbs = item.labels
        lengths.append(len(ids))

        bos_id = getattr(tokenizer, "bos_token_id", None)
        has_dup_bos = (bos_id is not None and len(ids) >= 2 and ids[0] == bos_id and ids[1] == bos_id) or (
            len(ids) >= 2 and ids[0] == item.im_start_id and ids[1] == item.im_start_id
        )
        if has_dup_bos:
            dup_bos_count += 1

        if all(x == -100 for x in lbs[: item.prompt_len]):
            prompt_mask_ok += 1

        if (
            ids[item.assistant_im_end_index] == item.im_end_id
            and lbs[item.assistant_im_end_index] == item.im_end_id
            and lbs[item.assistant_im_end_index] != -100
        ):
            im_end_supervised_ok += 1

        if len(ids) > cfg.max_seq_len:
            truncated_count += 1

    arr = np.asarray(lengths, dtype=np.int64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_len = int(arr.max())
    trunc_rate = truncated_count / len(rows)

    failures: list[str] = []
    if dup_bos_count > 0:
        failures.append(f"Duplicate BOS/im_start detected in {dup_bos_count} rows")
    if prompt_mask_ok != len(rows):
        failures.append(f"Prompt loss mask failed in {len(rows) - prompt_mask_ok} rows")
    if im_end_supervised_ok != len(rows):
        failures.append(f"<|im_end|> EOS supervision missing in {len(rows) - im_end_supervised_ok} rows")
    if cfg.enforce_length_gate and p99 > cfg.max_seq_len:
        failures.append(f"P99 length {p99:.1f} exceeds max_seq_len {cfg.max_seq_len}")
    if cfg.enforce_length_gate and trunc_rate > cfg.max_truncation_rate:
        failures.append(f"Truncation rate {trunc_rate:.2%} exceeds limit {cfg.max_truncation_rate:.2%}")

    if failures:
        raise SanityCheckError(f"[{arm_name}] Blocking sanity check FAILED: " + "; ".join(failures))

    return {
        "arm": arm_name,
        "passed": True,
        "count": len(rows),
        "duplicate_bos_count": dup_bos_count,
        "prompt_mask_rate": round(prompt_mask_ok / len(rows), 4),
        "im_end_supervised_rate": round(im_end_supervised_ok / len(rows), 4),
        "p50_tokens": round(p50, 1),
        "p95_tokens": round(p95, 1),
        "p99_tokens": round(p99, 1),
        "max_tokens": max_len,
        "truncated_count": truncated_count,
        "truncation_rate": round(trunc_rate, 4),
    }


def write_sanity_check_report(report_path: Path, results: list[dict[str, Any]], recommended_max_steps: int) -> Path:
    lines = [
        "# Stage 3a 入训前 Token 级 Sanity Check 体检报告\n",
        "> 校验基座：`Qwen/Qwen3-4B-Base` | 模板：非思考 ChatML (`template: qwen`) | 阻断条件：无重复 BOS、Prompt Loss Mask=`-100`、`<|im_end|>` 单 Token 监督、`P99 <= 2048` 且截断率 `< 2%`。\n",
        "| 实验臂 | 样本数 | 重复 BOS | Prompt Mask (`-100`) | `<|im_end|>` 监督 | P50 / P95 / P99 (tokens) | 截断数 (截断率) | 状态 |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['arm']}` | {r['count']} | {r['duplicate_bos_count']} | {r['prompt_mask_rate']:.2%} | "
            f"{r['im_end_supervised_rate']:.2%} | {r['p50_tokens']:.0f} / {r['p95_tokens']:.0f} / {r['p99_tokens']:.0f} | "
            f"{r['truncated_count']} ({r['truncation_rate']:.2%}) | PASS |"
        )
    lines.extend(
        [
            "",
            f"- **同 Token 预算对齐建议统一 `max_steps`**（`Exp 1'` / `Exp 2a` / `Exp 2b`，`packing=true, cutoff_len=2048, eff_bs=16, 3 epochs`）：**`{recommended_max_steps}`**",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
```

`scripts/run_format.py`:
```python
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.common.repro import StageTimer, set_seed, write_manifest
from src.common.token_utils import TokenCounter
from src.formatting.dataset_builder import ArmBuildConfig, build_all_sft_arms
from src.formatting.general_mix import GeneralSample, load_or_build_general_mix
from src.formatting.sanity_check import (
    SanityCheckConfig,
    run_blocking_sanity_check,
    write_sanity_check_report,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3a: Build general anti-forgetting mix, 4 SFT arms, and run blocking Qwen3-4B-Base sanity check")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--offline-general-fixture", type=Path, default=None, help="Optional offline JSONL candidates for general_mix")
    parser.add_argument("--force-rebuild-general", action="store_true")
    parser.add_argument("--local-files-only", action="store_true", help="Load Qwen/Qwen3-4B-Base tokenizer strictly from local HF cache")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    timer = StageTimer()

    formatted_dir = Path(cfg["outputs"]["formatted_dir"])
    report_dir = Path(cfg["outputs"]["report_dir"])
    gen_cfg = cfg["general_mix"]
    general_cache = formatted_dir / "general_350_clean.jsonl"

    offline_cands = None
    eval_refs = None
    if args.offline_general_fixture is not None:
        offline_cands = [GeneralSample(**r) for r in read_jsonl(args.offline_general_fixture)]
        eval_refs = []

    print("[Stage 3a - 1/3] Building 350-sample decontaminated general anti-forgetting mix ...", flush=True)
    with timer.track("1_general_mix"):
        gen_res = load_or_build_general_mix(
            cache_path=general_cache,
            target_count=int(gen_cfg["target_count"]),
            ngram_n=int(gen_cfg["decontam_ngram_n"]),
            seed=seed,
            offline_candidates=offline_cands,
            eval_reference_texts=eval_refs,
            primary_dataset=str(gen_cfg["primary_dataset"]),
            fallback_dataset=str(gen_cfg["fallback_dataset"]),
            max_scan_rows=int(gen_cfg["max_scan_rows"]),
            force_rebuild=args.force_rebuild_general,
        )

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["base_model"],
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    tok_counter = TokenCounter(tokenizer_name=None)
    tok_counter._tokenizer = tokenizer

    print("[Stage 3a - 2/3] Building Exp 1 / Exp 1' / Exp 2a / Exp 2b ShareGPT datasets & dataset_info.json ...", flush=True)
    sft_cfg = cfg["sft_arms"]
    with timer.track("2_build_sft_arms"):
        arm_cfg = ArmBuildConfig(
            exp1_dirty_8k_path=Path(cfg["inputs"]["exp1_dirty_8k"]),
            exp1_prime_dirty_2k_path=Path(cfg["inputs"]["exp1_prime_dirty_2k"]),
            real_clean_pool_path=Path(cfg["inputs"]["real_clean_pool"]),
            verifiable_sft_path=Path(cfg["inputs"]["verifiable_sft"]),
            output_dir=formatted_dir,
            system_prompt=str(cfg["system_prompt"]),
            exp1_code_size=int(sft_cfg["exp1_dirty_8k_code_size"]),
            exp1_prime_code_size=int(sft_cfg["exp1_prime_code_size"]),
            exp2a_clean_code_size=int(sft_cfg["exp2a_clean_code_size"]),
            exp2b_real_code_size=int(sft_cfg["exp2b_real_code_size"]),
            exp2b_synth_code_size=int(sft_cfg["exp2b_synth_code_size"]),
            cutoff_len=int(sft_cfg["cutoff_len"]),
            effective_batch_size=int(sft_cfg["effective_batch_size"]),
            target_epochs_for_budget=float(sft_cfg["target_epochs_for_budget"]),
            seed=seed,
        )
        build_summary = build_all_sft_arms(cfg=arm_cfg, general_samples=gen_res.kept, token_counter=tok_counter)

    print("[Stage 3a - 3/3] Running blocking token-level sanity check across all 4 SFT arms ...", flush=True)
    sc_cfg = SanityCheckConfig(**cfg["sanity_check"])
    sanity_results: list[dict] = []
    with timer.track("3_sanity_check"):
        for arm_name, meta in build_summary["arms"].items():
            rows = read_jsonl(Path(meta["path"]))
            # Raw dirty arms (Exp 1 / Exp 1') intentionally skip Stage 1 length filtering; enforce length gate strictly on cleaned arms
            arm_sc_cfg = SanityCheckConfig(
                max_seq_len=sc_cfg.max_seq_len,
                max_truncation_rate=sc_cfg.max_truncation_rate,
                im_start_token=sc_cfg.im_start_token,
                im_end_token=sc_cfg.im_end_token,
                enforce_length_gate=("dirty" not in arm_name),
            )
            res = run_blocking_sanity_check(arm_name=arm_name, rows=rows, tokenizer=tokenizer, config=arm_sc_cfg)
            sanity_results.append(res)
        report_path = write_sanity_check_report(
            report_dir / "stage3_sanity_check.md",
            results=sanity_results,
            recommended_max_steps=int(build_summary["recommended_unified_max_steps"]),
        )

    write_manifest(
        formatted_dir / "stage3_format_manifest.json",
        stage="stage3_format_and_sanity_check",
        config=cfg,
        outputs={
            "general_350_clean": general_cache,
            "dataset_info": Path(build_summary["dataset_info"]),
            "sanity_report": report_path,
        },
        metrics={
            "general_mix": gen_res.stats,
            "arms": build_summary["arms"],
            "recommended_unified_max_steps": build_summary["recommended_unified_max_steps"],
            "sanity_check": sanity_results,
            "runtime": timer.records,
        },
    )
    print(
        f"Stage 3a complete! Recommended unified max_steps={build_summary['recommended_unified_max_steps']}, "
        f"report={report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_sanity_check.py -v
```
Expected: `2 passed`, ruff 0 errors.

Commit:
```powershell
git add src/formatting/sanity_check.py scripts/run_format.py tests/test_sanity_check.py
git commit -m "feat(formatting): add blocking Qwen3-4B-Base token sanity check and Stage 3a run_format CLI"
```

---

### Task 5: On-policy `K=8` 沙盒判题、长度匹配 DPO 偏好对与 Pass@8 分桶 GRPO 题库构造（`src/evaluation/onpolicy_builder.py`, `scripts/run_onpolicy.py`）

**Files:**
- Create: `src/evaluation/onpolicy_builder.py`
- Create: `scripts/run_onpolicy.py`
- Test: `tests/test_onpolicy_builder.py`

> **核心契约（Spec 6.3 Exp 3a & 3b）**：
> - 在 `Exp 2b` 完全未见过的 `verifiable_rl_pool.jsonl`（`1,070` 条）上对每道题采样 `K=8 (T=0.8)` 个候选响应；
> - 抽取 Python 代码块 + `strip_trailing_asserts` 后拼接原始锁死 `unit_tests`，用 `run_batch_in_sandbox(timeout_sec=3.0)` 并发判题；
> - **DPO 偏好对（`Exp 3a`）**：仅保留 `1/8 <= pass <= 7/8` 且 `abs(len(chosen) - len(rejected)) / max(len(chosen), len(rejected), 1) <= 0.25` 的最优长度匹配正负对，导出 LLaMA-Factory `sharegpt` ranking 格式 (`exp3a_onpolicy_dpo.jsonl`)；
> - **GRPO 对照题库（`Exp 3b`）**：同步导出 **`grpo_filtered_pool.jsonl`（`1/8 <= pass <= 6/8`）** 与 **`grpo_random_pool.jsonl`（等量随机未筛选对照池）**，以及 Pass@8 难度分桶统计报告。

- [ ] **Step 1: 编写失败测试 `tests/test_onpolicy_builder.py`**

```python
from __future__ import annotations

from src.evaluation.onpolicy_builder import (
    OnPolicyConfig,
    build_dpo_and_grpo_datasets,
)


def _rl_problem(idx: int) -> dict:
    return {
        "slot_id": f"rl_{idx:04d}",
        "difficulty": "hard",
        "problem_statement": f"Implement `fn_{idx}(x: int) -> int` returning `x + {idx}`.",
        "entry_point": f"fn_{idx}",
        "unit_tests": f"assert fn_{idx}(0) == {idx}\nassert fn_{idx}(5) == {5 + idx}",
    }


def _good(idx: int, pad: str = "") -> str:
    return f"Return x plus offset.{pad}\n```python\ndef fn_{idx}(x: int) -> int:\n    return x + {idx}\n```"


def _bad(idx: int, pad: str = "") -> str:
    return f"Return x minus offset.{pad}\n```python\ndef fn_{idx}(x: int) -> int:\n    return x - {idx + 1}\n```"


def test_onpolicy_builder_buckets_pass8_and_enforces_25pct_length_match() -> None:
    problems = [_rl_problem(i) for i in range(4)]
    # rl_0000: 0/8 (all fail -> excluded from both DPO and GRPO filtered)
    # rl_0001: 4/8 with close lengths -> kept in both DPO and GRPO filtered
    # rl_0002: 7/8 with huge length mismatch -> excluded from DPO (length > 25%) and excluded from GRPO filtered (7/8 > 6/8)
    # rl_0003: 8/8 (all pass -> excluded from both)
    samples_by_id = {
        "rl_0000": [_bad(0) for _ in range(8)],
        "rl_0001": [_good(1) for _ in range(4)] + [_bad(1) for _ in range(4)],
        "rl_0002": [_good(2, pad=" " + "detail " * 80) for _ in range(7)] + [_bad(2)],
        "rl_0003": [_good(3) for _ in range(8)],
    }

    res = build_dpo_and_grpo_datasets(
        rl_records=problems,
        candidates_by_slot=samples_by_id,
        system_prompt="You are a helpful assistant.",
        config=OnPolicyConfig(sandbox_timeout_sec=1.0, sandbox_max_workers=2),
    )

    assert res.stats["pass_histogram"][0] == 1
    assert res.stats["pass_histogram"][4] == 1
    assert res.stats["pass_histogram"][7] == 1
    assert res.stats["pass_histogram"][8] == 1

    assert [r["slot_id"] for r in res.dpo_rows] == ["rl_0001"]
    assert res.stats["dpo_dropped_length_mismatch"] == 1
    assert [r["slot_id"] for r in res.grpo_filtered_rows] == ["rl_0001"]
    assert len(res.grpo_random_rows) == 1
    assert set(res.dpo_rows[0].keys()) >= {"slot_id", "conversations", "chosen", "rejected"}
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_onpolicy_builder.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluation.onpolicy_builder'`.

- [ ] **Step 3: 实现 `src/evaluation/onpolicy_builder.py` 与 `scripts/run_onpolicy.py`**

`src/evaluation/onpolicy_builder.py`:
```python
from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.generator import build_blind_solution_prompt, strip_trailing_asserts
from src.synthesis.sandbox_runner import run_batch_in_sandbox


@dataclass
class OnPolicyConfig:
    num_samples_k: int = 8
    sandbox_timeout_sec: float = 3.0
    sandbox_max_workers: int = 8
    dpo_min_pass: int = 1
    dpo_max_pass: int = 7
    dpo_max_length_diff_ratio: float = 0.25
    grpo_min_pass: int = 1
    grpo_max_pass: int = 6
    seed: int = 42


@dataclass
class OnPolicyBuildResult:
    dpo_rows: list[dict[str, Any]]
    grpo_filtered_rows: list[dict[str, Any]]
    grpo_random_rows: list[dict[str, Any]]
    per_problem_audit: list[dict[str, Any]]
    stats: dict[str, Any]


def _length_diff_ratio(a: str, b: str) -> float:
    la, lb = len(a.strip()), len(b.strip())
    denom = max(la, lb, 1)
    return abs(la - lb) / float(denom)


def _select_best_length_matched_pair(
    passed_texts: list[str],
    failed_texts: list[str],
    max_diff_ratio: float,
) -> tuple[str, str, float] | None:
    best: tuple[float, str, str] | None = None
    for p in passed_texts:
        for f in failed_texts:
            ratio = _length_diff_ratio(p, f)
            if ratio <= max_diff_ratio and (best is None or ratio < best[0]):
                best = (ratio, p, f)
    if best is None:
        return None
    return best[1], best[2], round(best[0], 4)


def build_dpo_and_grpo_datasets(
    rl_records: list[dict[str, Any]],
    candidates_by_slot: dict[str, list[str]],
    system_prompt: str,
    config: OnPolicyConfig | None = None,
) -> OnPolicyBuildResult:
    cfg = config or OnPolicyConfig()

    jobs: list[tuple[str, str]] = []
    job_valid_code: dict[str, bool] = {}
    for rec in rl_records:
        sid = str(rec["slot_id"])
        unit_tests = str(rec["unit_tests"])
        cands = candidates_by_slot.get(sid, [])
        for k_idx, resp in enumerate(cands):
            jid = f"{sid}__k{k_idx}"
            code = extract_python_code(resp)
            if not code:
                job_valid_code[jid] = False
                continue
            cleaned = strip_trailing_asserts(code)
            if not cleaned:
                job_valid_code[jid] = False
                continue
            job_valid_code[jid] = True
            jobs.append((jid, f"{cleaned}\n\n{unit_tests}\n"))

    outcomes = run_batch_in_sandbox(
        jobs,
        timeout_sec=cfg.sandbox_timeout_sec,
        max_workers=cfg.sandbox_max_workers,
    )

    pass_hist: Counter[int] = Counter()
    dpo_rows: list[dict[str, Any]] = []
    grpo_filtered_rows: list[dict[str, Any]] = []
    all_grpo_formatted: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    dpo_dropped_len = 0

    for rec in rl_records:
        sid = str(rec["slot_id"])
        cands = candidates_by_slot.get(sid, [])
        passed_texts: list[str] = []
        failed_texts: list[str] = []
        for k_idx, resp in enumerate(cands):
            jid = f"{sid}__k{k_idx}"
            if job_valid_code.get(jid) and jid in outcomes and outcomes[jid].passed:
                passed_texts.append(resp.strip())
            else:
                failed_texts.append(resp.strip())

        n_pass = len(passed_texts)
        pass_hist[n_pass] += 1
        user_prompt = build_blind_solution_prompt(str(rec["problem_statement"]), str(rec["entry_point"]))

        grpo_item = {
            "slot_id": sid,
            "difficulty": str(rec.get("difficulty", "medium")),
            "entry_point": str(rec["entry_point"]),
            "unit_tests": str(rec["unit_tests"]),
            "pass_count": n_pass,
            "num_samples": len(cands),
            "prompt": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_prompt},
            ],
        }
        all_grpo_formatted.append(grpo_item)

        if cfg.grpo_min_pass <= n_pass <= cfg.grpo_max_pass:
            grpo_filtered_rows.append(grpo_item)

        dpo_kept = False
        dpo_ratio: float | None = None
        if cfg.dpo_min_pass <= n_pass <= cfg.dpo_max_pass and passed_texts and failed_texts:
            pair = _select_best_length_matched_pair(passed_texts, failed_texts, cfg.dpo_max_length_diff_ratio)
            if pair is None:
                dpo_dropped_len += 1
            else:
                chosen_txt, rejected_txt, dpo_ratio = pair
                dpo_kept = True
                dpo_rows.append(
                    {
                        "slot_id": sid,
                        "pass_count": n_pass,
                        "length_diff_ratio": dpo_ratio,
                        "conversations": [
                            {"from": "system", "value": system_prompt.strip()},
                            {"from": "human", "value": user_prompt},
                        ],
                        "chosen": {"from": "gpt", "value": chosen_txt},
                        "rejected": {"from": "gpt", "value": rejected_txt},
                    }
                )

        audit_rows.append(
            {
                "slot_id": sid,
                "difficulty": str(rec.get("difficulty", "medium")),
                "num_samples": len(cands),
                "pass_count": n_pass,
                "in_dpo": dpo_kept,
                "dpo_length_diff_ratio": dpo_ratio,
                "in_grpo_filtered": cfg.grpo_min_pass <= n_pass <= cfg.grpo_max_pass,
            }
        )

    rng = random.Random(cfg.seed)
    random_pool = list(all_grpo_formatted)
    rng.shuffle(random_pool)
    grpo_random_rows = random_pool[: len(grpo_filtered_rows)] if grpo_filtered_rows else random_pool

    stats = {
        "total_rl_problems": len(rl_records),
        "pass_histogram": dict(sorted(pass_hist.items())),
        "dpo_pairs_kept": len(dpo_rows),
        "dpo_dropped_length_mismatch": dpo_dropped_len,
        "grpo_filtered_count": len(grpo_filtered_rows),
        "grpo_random_count": len(grpo_random_rows),
        "zero_gradient_eliminated": pass_hist.get(0, 0) + pass_hist.get(cfg.num_samples_k, 0),
    }
    return OnPolicyBuildResult(
        dpo_rows=dpo_rows,
        grpo_filtered_rows=grpo_filtered_rows,
        grpo_random_rows=grpo_random_rows,
        per_problem_audit=audit_rows,
        stats=stats,
    )
```

`scripts/run_onpolicy.py`:
```python
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl, write_jsonl
from src.common.repro import set_seed, write_manifest
from src.evaluation.onpolicy_builder import OnPolicyConfig, build_dpo_and_grpo_datasets
from src.synthesis.generator import build_blind_solution_prompt


def _sample_with_vllm(
    model_path: str,
    rl_records: list[dict[str, Any]],
    system_prompt: str,
    k: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
    seed: int,
) -> dict[str, list[str]]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=model_path, dtype="bfloat16", trust_remote_code=False)
    params = SamplingParams(
        n=k,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        stop=["<|im_end|>", "<|endoftext|>"],
        seed=seed,
    )
    prompts = [
        f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
        f"<|im_start|>user\n{build_blind_solution_prompt(str(r['problem_statement']), str(r['entry_point']))}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for r in rl_records
    ]
    outputs = llm.generate(prompts, params)
    return {str(rec["slot_id"]): [cand.text for cand in out.outputs] for rec, out in zip(rl_records, outputs)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: On-policy K=8 sampling + sandbox judging for DPO and GRPO pools")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--model-path", type=str, default=None, help="Merged Exp 2b model path for vLLM K=8 sampling")
    parser.add_argument("--cached-samples", type=Path, default=None, help="Optional pre-sampled JSONL ({slot_id, responses})")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)
    op_cfg = cfg["onpolicy"]
    out_dir = args.out_dir or Path(cfg["outputs"]["formatted_dir"])
    rl_records = read_jsonl(Path(cfg["inputs"]["verifiable_rl_pool"]))

    samples_cache = args.cached_samples or (out_dir / "onpolicy_k8_samples.jsonl")
    if samples_cache.exists():
        candidates_by_slot = {str(r["slot_id"]): list(r["responses"]) for r in read_jsonl(samples_cache)}
    else:
        if not args.model_path:
            raise SystemExit("Please provide --model-path for vLLM sampling or an existing --cached-samples JSONL.")
        candidates_by_slot = _sample_with_vllm(
            model_path=args.model_path,
            rl_records=rl_records,
            system_prompt=str(cfg["system_prompt"]),
            k=int(op_cfg["num_samples_k"]),
            temperature=float(op_cfg["temperature"]),
            top_p=float(op_cfg["top_p"]),
            max_new_tokens=int(op_cfg["max_new_tokens"]),
            seed=seed,
        )
        write_jsonl(samples_cache, [{"slot_id": k, "responses": v} for k, v in candidates_by_slot.items()])

    res = build_dpo_and_grpo_datasets(
        rl_records=rl_records,
        candidates_by_slot=candidates_by_slot,
        system_prompt=str(cfg["system_prompt"]),
        config=OnPolicyConfig(
            num_samples_k=int(op_cfg["num_samples_k"]),
            sandbox_timeout_sec=float(op_cfg["sandbox_timeout_sec"]),
            sandbox_max_workers=int(op_cfg["sandbox_max_workers"]),
            dpo_min_pass=int(op_cfg["dpo_min_pass"]),
            dpo_max_pass=int(op_cfg["dpo_max_pass"]),
            dpo_max_length_diff_ratio=float(op_cfg["dpo_max_length_diff_ratio"]),
            grpo_min_pass=int(op_cfg["grpo_min_pass"]),
            grpo_max_pass=int(op_cfg["grpo_max_pass"]),
            seed=seed,
        ),
    )

    dpo_path = out_dir / "exp3a_onpolicy_dpo.jsonl"
    grpo_f_path = out_dir / "grpo_filtered_pool.jsonl"
    grpo_r_path = out_dir / "grpo_random_pool.jsonl"
    audit_path = out_dir / "onpolicy_pass8_audit.jsonl"
    write_jsonl(dpo_path, res.dpo_rows)
    write_jsonl(grpo_f_path, res.grpo_filtered_rows)
    write_jsonl(grpo_r_path, res.grpo_random_rows)
    write_jsonl(audit_path, res.per_problem_audit)

    write_manifest(
        out_dir / "stage3_onpolicy_manifest.json",
        stage="stage3_onpolicy_build",
        config=op_cfg,
        outputs={"dpo": dpo_path, "grpo_filtered": grpo_f_path, "grpo_random": grpo_r_path, "audit": audit_path},
        metrics=res.stats,
    )
    print(f"On-policy build complete: {res.stats}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_onpolicy_builder.py -v
```
Expected: `1 passed`, ruff 0 errors.

Commit:
```powershell
git add src/evaluation/onpolicy_builder.py scripts/run_onpolicy.py tests/test_onpolicy_builder.py
git commit -m "feat(evaluation): add on-policy K=8 sandbox judger, length-matched DPO pairer, and Pass@8 GRPO bucketer"
```

---

### Task 6: 纯二元执行奖励函数与 TRL GRPOTrainer 入口（`src/evaluation/grpo_reward.py`, `scripts/run_grpo.py`）

**Files:**
- Create: `src/evaluation/grpo_reward.py`
- Create: `scripts/run_grpo.py`
- Test: `tests/test_grpo_reward.py`

> **核心契约（Spec 6.3 Exp 3b）**：
> - **纯二元执行奖励**：合法 Python 代码块且语法可解析 → `+0.1` 格式奖励；拼接锁死 `unit_tests` 在 `3s` 隔离 `-I` 沙盒中全量通过 → `+1.0` 执行奖励（满分 `1.1`，格式正确但断言失败/超时为 `0.1`，无合法 Python 代码块为 `0.0`）；
> - 绝不做按断言数拆分的稠密奖励，防止投机与测试耦合；
> - 提供批量并发奖励函数工厂 `make_trl_reward_fn(...)`，直接对接 `trl.GRPOTrainer`。

- [ ] **Step 1: 编写失败测试 `tests/test_grpo_reward.py`**

```python
from __future__ import annotations

import pytest

from src.evaluation.grpo_reward import compute_batch_execution_rewards, make_trl_reward_fn


def test_pure_binary_execution_reward_and_timeout_kill() -> None:
    tests = "assert add(1, 2) == 3\nassert add(0, 0) == 0"
    completions = [
        "Solution:\n```python\ndef add(a, b):\n    return a + b\n```",
        "Wrong:\n```python\ndef add(a, b):\n    return a - b\n```",
        "Infinite loop:\n```python\ndef add(a, b):\n    while True:\n        pass\n```",
        "No code block at all just prose.",
        "Syntax error:\n```python\ndef add(a, b)\n    return a + b\n```",
    ]
    rewards = compute_batch_execution_rewards(
        completions=completions,
        unit_tests_list=[tests] * len(completions),
        timeout_sec=0.5,
        max_workers=2,
    )
    assert rewards[0] == pytest.approx(1.1)
    assert rewards[1] == pytest.approx(0.1)
    assert rewards[2] == pytest.approx(0.1)
    assert rewards[3] == pytest.approx(0.0)
    assert rewards[4] == pytest.approx(0.0)

    # TRL GRPOTrainer style completions (list of chat message dicts)
    trl_fn = make_trl_reward_fn(timeout_sec=0.5, max_workers=2)
    trl_scores = trl_fn(
        completions=[[{"role": "assistant", "content": completions[0]}], [{"role": "assistant", "content": completions[1]}]],
        unit_tests=[tests, tests],
    )
    assert trl_scores == [pytest.approx(1.1), pytest.approx(0.1)]
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_grpo_reward.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluation.grpo_reward'`.

- [ ] **Step 3: 实现 `src/evaluation/grpo_reward.py` 与 `scripts/run_grpo.py`**

`src/evaluation/grpo_reward.py`:
```python
from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.generator import strip_trailing_asserts
from src.synthesis.sandbox_runner import run_batch_in_sandbox

FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _normalize_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion or "")


def compute_batch_execution_rewards(
    completions: list[Any],
    unit_tests_list: list[str],
    pass_reward: float = 1.0,
    format_reward: float = 0.1,
    timeout_sec: float = 3.0,
    max_workers: int = 8,
) -> list[float]:
    if len(completions) != len(unit_tests_list):
        raise ValueError("completions and unit_tests_list must have identical length")

    rewards = [0.0] * len(completions)
    jobs: list[tuple[str, str]] = []

    for idx, (comp, tests) in enumerate(zip(completions, unit_tests_list)):
        text = _normalize_completion_text(comp)
        if not FENCED_PY_RE.search(text):
            continue
        code = extract_python_code(text)
        if not code:
            continue
        cleaned = strip_trailing_asserts(code)
        if not cleaned:
            continue
        try:
            ast.parse(cleaned)
        except SyntaxError:
            continue
        rewards[idx] = format_reward
        jobs.append((str(idx), f"{cleaned}\n\n{tests}\n"))

    outcomes = run_batch_in_sandbox(jobs, timeout_sec=timeout_sec, max_workers=max_workers)
    for jid, outcome in outcomes.items():
        if outcome.passed:
            rewards[int(jid)] = round(format_reward + pass_reward, 4)
    return rewards


def make_trl_reward_fn(
    pass_reward: float = 1.0,
    format_reward: float = 0.1,
    timeout_sec: float = 3.0,
    max_workers: int = 8,
) -> Callable[..., list[float]]:
    def _reward_fn(completions: list[Any], unit_tests: list[str], **kwargs: Any) -> list[float]:
        del kwargs
        return compute_batch_execution_rewards(
            completions=completions,
            unit_tests_list=unit_tests,
            pass_reward=pass_reward,
            format_reward=format_reward,
            timeout_sec=timeout_sec,
            max_workers=max_workers,
        )

    return _reward_fn
```

`scripts/run_grpo.py`:
```python
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl
from src.common.repro import set_seed
from src.evaluation.grpo_reward import make_trl_reward_fn


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3b: Single-A800 bf16 LoRA GRPO training with pure binary execution reward")
    parser.add_argument("--config", type=Path, required=True, help="GRPO YAML config (e.g. train_configs/a800_grpo_exp3b_filtered.yaml)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    set_seed(int(cfg.get("seed", 42)))

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    rows = read_jsonl(Path(cfg["dataset_path"]))
    dataset = Dataset.from_list(rows)

    peft_config = LoraConfig(
        r=int(cfg.get("lora_r", 32)),
        lora_alpha=int(cfg.get("lora_alpha", 64)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        target_modules=cfg.get("target_modules", "all-linear"),
        task_type="CAUSAL_LM",
    )
    grpo_args = GRPOConfig(
        output_dir=str(cfg["output_dir"]),
        learning_rate=float(cfg.get("learning_rate", 5e-6)),
        max_steps=int(cfg["max_steps"]),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 2)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 4)),
        num_generations=int(cfg.get("num_generations", 8)),
        max_prompt_length=int(cfg.get("max_prompt_length", 1024)),
        max_completion_length=int(cfg.get("max_completion_length", 1024)),
        beta=float(cfg.get("beta", 0.04)),
        bf16=True,
        logging_steps=int(cfg.get("logging_steps", 5)),
        save_steps=int(cfg.get("save_steps", 50)),
        seed=int(cfg.get("seed", 42)),
        use_vllm=bool(cfg.get("use_vllm", True)),
        vllm_gpu_memory_utilization=float(cfg.get("vllm_gpu_memory_utilization", 0.35)),
        report_to="none",
    )

    reward_fn = make_trl_reward_fn(
        pass_reward=float(cfg.get("pass_reward", 1.0)),
        format_reward=float(cfg.get("format_reward", 0.1)),
        timeout_sec=float(cfg.get("sandbox_timeout_sec", 3.0)),
        max_workers=int(cfg.get("sandbox_max_workers", 8)),
    )

    trainer = GRPOTrainer(
        model=str(cfg["model_name_or_path"]),
        reward_funcs=[reward_fn],
        args=grpo_args,
        train_dataset=dataset,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(str(cfg["output_dir"]))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_grpo_reward.py -v
```
Expected: `1 passed`, ruff 0 errors.

Commit:
```powershell
git add src/evaluation/grpo_reward.py scripts/run_grpo.py tests/test_grpo_reward.py
git commit -m "feat(evaluation): add pure binary execution reward (1.0 pass + 0.1 format) and TRL GRPO runner"
```

---

### Task 7: 统计严谨检验（Bootstrap 95% CI + 配对 McNemar）与 `LiveCodeBench` Functional Holdout 评测器（`src/evaluation/stats.py`, `src/evaluation/livecodebench_eval.py`, `scripts/run_eval_lcb.py`）

**Files:**
- Create: `src/evaluation/stats.py`
- Create: `src/evaluation/livecodebench_eval.py`
- Create: `scripts/run_eval_lcb.py`
- Test: `tests/test_eval_stats.py`
- Test: `tests/test_livecodebench_eval.py`

> **核心契约（Spec 6.4）**：
> 1. `stats.py` 支持解析 EvalPlus 逐题评测 JSON (`*_eval_results.json`)、合并 `HumanEval+` (164) + `MBPP+` (378) = 542 题 Micro Pass@1、计算 **1,000 次 Bootstrap 95% CI** 与 **配对 McNemar p-value**（`b + c < 25` 用精确二项检验，否则用连续性校正卡方检验），当 `p > 0.05` 时强制标记 `in_noise_band=True`；
> 2. `livecodebench_eval.py` 严格筛选 **`contest_date >= "2024-06-01"`、`platform == "leetcode"`（带 `starter_code`）、`difficulty in {"easy", "medium"}`**，在 `-I` 隔离沙盒中执行 Functional 测试用例并输出逐题 JSONL 供 CI 与 McNemar 检验。

- [ ] **Step 1: 编写失败测试 `tests/test_eval_stats.py` 与 `tests/test_livecodebench_eval.py`**

`tests/test_eval_stats.py`:
```python
from __future__ import annotations

import json
from pathlib import Path

from src.evaluation.stats import (
    bootstrap_pass_at_1_ci,
    load_evalplus_task_outcomes,
    paired_mcnemar_test,
)


def test_bootstrap_ci_and_paired_mcnemar_exact_and_noise_band() -> None:
    outcomes = [True] * 60 + [False] * 40
    mean, lo, hi = bootstrap_pass_at_1_ci(outcomes, n_resamples=1000, seed=42)
    assert 0.59 <= mean <= 0.61
    assert lo < mean < hi
    assert 0.48 <= lo <= 0.54
    assert 0.66 <= hi <= 0.72

    # Strong significant gain: b=20 wins, c=2 regressions -> p < 0.001
    a = {f"t_{i}": (i < 50) for i in range(100)}
    b = {f"t_{i}": ((i < 48) or (50 <= i < 70)) for i in range(100)}
    sig = paired_mcnemar_test(a, b, alpha=0.05)
    assert sig.b_only_target_pass == 20
    assert sig.c_only_baseline_pass == 2
    assert sig.p_value < 0.001
    assert sig.in_noise_band is False

    # Tiny gain inside noise band: b=3, c=1 -> p > 0.05
    b_noise = dict(a)
    b_noise["t_50"] = True
    b_noise["t_51"] = True
    b_noise["t_52"] = True
    b_noise["t_0"] = False
    noise = paired_mcnemar_test(a, b_noise, alpha=0.05)
    assert noise.in_noise_band is True
    assert noise.p_value > 0.05


def test_load_evalplus_task_outcomes_parses_base_and_plus(tmp_path: Path) -> None:
    payload = {
        "eval": {
            "HumanEval/0": [{"base_status": "pass", "plus_status": "pass"}],
            "HumanEval/1": [{"base_status": "pass", "plus_status": "fail"}],
        }
    }
    p = tmp_path / "he_eval_results.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    base_map, plus_map = load_evalplus_task_outcomes(p)
    assert base_map == {"HumanEval/0": True, "HumanEval/1": True}
    assert plus_map == {"HumanEval/0": True, "HumanEval/1": False}
```

`tests/test_livecodebench_eval.py`:
```python
from __future__ import annotations

import json

from src.evaluation.livecodebench_eval import (
    evaluate_lcb_functional_problem,
    filter_lcb_functional_holdout,
)


def test_filter_lcb_functional_holdout_post_2024_06_leetcode_easy_medium() -> None:
    rows = [
        {
            "question_id": "lc_ok",
            "contest_date": "2024-07-15T00:00:00",
            "platform": "leetcode",
            "difficulty": "medium",
            "starter_code": "class Solution:\n    def add(self, a: int, b: int) -> int:\n        pass\n",
            "question_content": "Return a + b.",
            "public_test_cases": json.dumps([{"input": "1\n2", "output": "3", "testtype": "functional"}]),
            "metadata": json.dumps({"func_name": "add"}),
        },
        {
            "question_id": "lc_old",
            "contest_date": "2024-05-01",
            "platform": "leetcode",
            "difficulty": "easy",
            "starter_code": "class Solution:\n    def f(self): pass",
        },
        {
            "question_id": "cf_stdin",
            "contest_date": "2024-08-01",
            "platform": "codeforces",
            "difficulty": "medium",
            "starter_code": "",
        },
        {
            "question_id": "lc_hard",
            "contest_date": "2024-08-01",
            "platform": "leetcode",
            "difficulty": "hard",
            "starter_code": "class Solution:\n    def f(self): pass",
        },
    ]
    kept = filter_lcb_functional_holdout(rows)
    assert [r["question_id"] for r in kept] == ["lc_ok"]


def test_evaluate_lcb_functional_problem_executes_solution_class_in_sandbox() -> None:
    prob = {
        "question_id": "lc_sum",
        "difficulty": "easy",
        "contest_date": "2024-07-01",
        "starter_code": "class Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        pass",
        "public_test_cases": json.dumps(
            [
                {"input": "2\n3", "output": "5", "testtype": "functional"},
                {"input": "-1\n4", "output": "3", "testtype": "functional"},
            ]
        ),
        "private_test_cases": "[]",
        "metadata": json.dumps({"func_name": "twoSumPair"}),
    }
    good_resp = "```python\nclass Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        return a + b\n```"
    bad_resp = "```python\nclass Solution:\n    def twoSumPair(self, a: int, b: int) -> int:\n        return a - b\n```"

    res_ok = evaluate_lcb_functional_problem(prob, good_resp, timeout_sec=1.0)
    res_bad = evaluate_lcb_functional_problem(prob, bad_resp, timeout_sec=1.0)
    assert res_ok["passed"] is True
    assert res_bad["passed"] is False
    assert res_bad["error_type"] == "AssertionError"
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_eval_stats.py tests/test_livecodebench_eval.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现 `src/evaluation/stats.py`、`src/evaluation/livecodebench_eval.py` 与 `scripts/run_eval_lcb.py`**

`src/evaluation/stats.py`:
```python
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2


@dataclass
class McNemarResult:
    n_paired: int
    baseline_pass_rate: float
    target_pass_rate: float
    delta: float
    b_only_target_pass: int
    c_only_baseline_pass: int
    p_value: float
    method: str
    in_noise_band: bool


def bootstrap_pass_at_1_ci(
    outcomes: Sequence[bool | int],
    n_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    if not outcomes:
        return 0.0, 0.0, 0.0
    arr = np.asarray([1.0 if bool(x) else 0.0 for x in outcomes], dtype=np.float64)
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    lo = float(np.quantile(means, alpha))
    hi = float(np.quantile(means, 1.0 - alpha))
    return round(point, 4), round(lo, 4), round(hi, 4)


def paired_mcnemar_test(
    baseline_outcomes: dict[str, bool],
    target_outcomes: dict[str, bool],
    alpha: float = 0.05,
) -> McNemarResult:
    shared_ids = sorted(set(baseline_outcomes.keys()) & set(target_outcomes.keys()))
    if not shared_ids:
        raise ValueError("No overlapping task IDs between baseline and target outcomes")

    b = sum(1 for tid in shared_ids if (not baseline_outcomes[tid]) and target_outcomes[tid])
    c = sum(1 for tid in shared_ids if baseline_outcomes[tid] and (not target_outcomes[tid]))
    base_rate = sum(1 for tid in shared_ids if baseline_outcomes[tid]) / len(shared_ids)
    targ_rate = sum(1 for tid in shared_ids if target_outcomes[tid]) / len(shared_ids)

    n_disc = b + c
    if n_disc == 0:
        p_val = 1.0
        method = "exact_binomial"
    elif n_disc < 25:
        p_val = float(binomtest(min(b, c), n=n_disc, p=0.5, alternative="two-sided").pvalue)
        method = "exact_binomial"
    else:
        stat = ((abs(b - c) - 1.0) ** 2) / float(n_disc)
        p_val = float(chi2.sf(stat, df=1))
        method = "chi2_continuity_corrected"

    return McNemarResult(
        n_paired=len(shared_ids),
        baseline_pass_rate=round(base_rate, 4),
        target_pass_rate=round(targ_rate, 4),
        delta=round(targ_rate - base_rate, 4),
        b_only_target_pass=b,
        c_only_baseline_pass=c,
        p_value=round(p_val, 6),
        method=method,
        in_noise_band=(p_val > alpha),
    )


def load_evalplus_task_outcomes(eval_results_path: Path) -> tuple[dict[str, bool], dict[str, bool]]:
    """Parse EvalPlus `*_eval_results.json` into (base_outcomes, plus_outcomes) keyed by task_id."""
    data = json.loads(eval_results_path.read_text(encoding="utf-8"))
    eval_block = data.get("eval", data)
    base_out: dict[str, bool] = {}
    plus_out: dict[str, bool] = {}
    for task_id, entries in eval_block.items():
        if not entries:
            continue
        first = entries[0]
        base_out[str(task_id)] = str(first.get("base_status", "")).lower() == "pass"
        plus_out[str(task_id)] = str(first.get("plus_status", "")).lower() == "pass"
    return base_out, plus_out
```

`src/evaluation/livecodebench_eval.py`:
```python
from __future__ import annotations

import base64
import json
import pickle
import zlib
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.sandbox_runner import run_in_sandbox


def filter_lcb_functional_holdout(
    rows: list[dict[str, Any]],
    min_contest_date: str = "2024-06-01",
    platform: str = "leetcode",
    allowed_difficulties: set[str] | None = None,
) -> list[dict[str, Any]]:
    allowed = {d.lower() for d in (allowed_difficulties or {"easy", "medium"})}
    kept: list[dict[str, Any]] = []
    for row in rows:
        cdate = str(row.get("contest_date") or "")[:10]
        plat = str(row.get("platform") or "").lower()
        diff = str(row.get("difficulty") or "").lower()
        starter = str(row.get("starter_code") or "").strip()
        if cdate >= min_contest_date and plat == platform.lower() and diff in allowed and starter:
            kept.append(row)
    return kept


def _decode_test_cases(raw: Any) -> list[dict[str, Any]]:
    if not raw:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        raw_s = raw.strip()
        if not raw_s:
            return []
        try:
            loaded = json.loads(raw_s)
            return loaded if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            try:
                blob = zlib.decompress(base64.b64decode(raw_s.encode("utf-8")))
                loaded = json.loads(pickle.loads(blob))  # noqa: S301
                return loaded if isinstance(loaded, list) else []
            except Exception:  # noqa: BLE001
                return []
    return []


def build_lcb_functional_prompt(problem: dict[str, Any]) -> str:
    content = str(problem.get("question_content") or "").strip()
    starter = str(problem.get("starter_code") or "").strip()
    return (
        "Solve the following Python programming problem. "
        "Complete the exact starter signature inside a single ```python ... ``` code block using only Python standard library.\n\n"
        f"Problem:\n{content}\n\n"
        f"Starter Code:\n```python\n{starter}\n```"
    )


def _extract_func_name(problem: dict[str, Any]) -> str:
    meta_raw = problem.get("metadata")
    if isinstance(meta_raw, str) and meta_raw.strip():
        try:
            meta = json.loads(meta_raw)
            if isinstance(meta, dict) and meta.get("func_name"):
                return str(meta["func_name"])
        except json.JSONDecodeError:
            pass
    elif isinstance(meta_raw, dict) and meta_raw.get("func_name"):
        return str(meta_raw["func_name"])
    starter = str(problem.get("starter_code") or "")
    for line in starter.splitlines():
        s = line.strip()
        if s.startswith("def "):
            return s.split("def ", 1)[1].split("(", 1)[0].strip()
    return ""


def evaluate_lcb_functional_problem(
    problem: dict[str, Any],
    model_response: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    qid = str(problem.get("question_id") or "")
    code = extract_python_code(model_response)
    if not code:
        return {
            "task_id": qid,
            "difficulty": str(problem.get("difficulty") or ""),
            "contest_date": str(problem.get("contest_date") or "")[:10],
            "passed": False,
            "error_type": "NoCodeBlockError",
            "stderr": "No Python code block extracted.",
        }

    cases = _decode_test_cases(problem.get("public_test_cases")) + _decode_test_cases(problem.get("private_test_cases"))
    func_cases = [c for c in cases if str(c.get("testtype", "functional")).lower() == "functional"]
    func_name = _extract_func_name(problem)
    if not func_cases or not func_name:
        return {
            "task_id": qid,
            "difficulty": str(problem.get("difficulty") or ""),
            "contest_date": str(problem.get("contest_date") or "")[:10],
            "passed": False,
            "error_type": "MissingFunctionalTestsError",
            "stderr": "Missing functional test cases or func_name.",
        }

    harness = (
        "import json\n"
        "from typing import *\n\n"
        f"{code}\n\n"
        f"_CASES = json.loads({json.dumps(json.dumps(func_cases))})\n"
        f"_FN_NAME = {json.dumps(func_name)}\n"
        "_TARGET = getattr(Solution(), _FN_NAME) if 'Solution' in globals() else globals()[_FN_NAME]\n"
        "for _idx, _case in enumerate(_CASES):\n"
        "    _raw_lines = [ln for ln in str(_case['input']).splitlines() if ln.strip() != '']\n"
        "    _args = [json.loads(ln) for ln in _raw_lines]\n"
        "    _expected = json.loads(str(_case['output']).strip())\n"
        "    _got = _TARGET(*_args)\n"
        "    assert _got == _expected, f'Case {_idx} failed: got {_got!r}, expected {_expected!r}'\n"
    )
    outcome = run_in_sandbox(harness, timeout_sec=timeout_sec)
    return {
        "task_id": qid,
        "difficulty": str(problem.get("difficulty") or ""),
        "contest_date": str(problem.get("contest_date") or "")[:10],
        "passed": outcome.passed,
        "error_type": outcome.error_type,
        "stderr": outcome.stderr,
    }
```

`scripts/run_eval_lcb.py`:
```python
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.common.io import read_jsonl, write_jsonl
from src.evaluation.livecodebench_eval import (
    build_lcb_functional_prompt,
    evaluate_lcb_functional_problem,
    filter_lcb_functional_holdout,
)
from src.evaluation.stats import bootstrap_pass_at_1_ci


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3c: Evaluate model on LiveCodeBench post-2024-06 Functional Easy+Medium holdout")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--local-lcb-jsonl", type=Path, default=None, help="Optional local LCB JSONL fixture")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lcb_cfg = cfg["evaluation"]["livecodebench"]

    if args.local_lcb_jsonl is not None:
        raw_rows = read_jsonl(args.local_lcb_jsonl)
    else:
        from datasets import load_dataset

        ds = load_dataset(
            str(lcb_cfg["dataset_name"]),
            version_tag=str(lcb_cfg["version_tag"]),
            split="test",
            trust_remote_code=True,
        )
        raw_rows = [dict(r) for r in ds]

    problems = filter_lcb_functional_holdout(
        raw_rows,
        min_contest_date=str(lcb_cfg["min_contest_date"]),
        platform=str(lcb_cfg["platform"]),
        allowed_difficulties=set(lcb_cfg["allowed_difficulties"]),
    )
    print(f"[LCB Holdout] Filtered {len(problems)} post-{lcb_cfg['min_contest_date']} LeetCode Easy+Medium problems.", flush=True)

    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model_path, dtype="bfloat16", trust_remote_code=False)
    params = SamplingParams(temperature=0.0, max_tokens=1024, stop=["<|im_end|>", "<|endoftext|>"])
    sys_prompt = str(cfg["system_prompt"]).strip()
    prompts = [
        f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{build_lcb_functional_prompt(p)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
        for p in problems
    ]
    outputs = llm.generate(prompts, params)

    results = []
    for prob, out in zip(problems, outputs):
        resp_text = out.outputs[0].text if out.outputs else ""
        row = evaluate_lcb_functional_problem(prob, resp_text, timeout_sec=float(lcb_cfg["sandbox_timeout_sec"]))
        row["response"] = resp_text
        results.append(row)

    write_jsonl(args.output_jsonl, results)
    mean, lo, hi = bootstrap_pass_at_1_ci([r["passed"] for r in results], seed=int(cfg["seed"]))
    print(f"[LCB Holdout] Pass@1 = {mean:.2%} (95% CI [{lo:.2%}, {hi:.2%}]) on {len(results)} problems", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_eval_stats.py tests/test_livecodebench_eval.py -v
```
Expected: `4 passed`, ruff 0 errors.

Commit:
```powershell
git add src/evaluation/stats.py src/evaluation/livecodebench_eval.py scripts/run_eval_lcb.py tests/test_eval_stats.py tests/test_livecodebench_eval.py
git commit -m "feat(evaluation): add Bootstrap CI, paired McNemar test, and LiveCodeBench post-2024-06 Functional evaluator"
```

---

### Task 8: Badcase 自动归因、最终消融报告生成器与 Stage 3c CLI（`src/evaluation/badcase_analyzer.py`, `src/evaluation/report_writer.py`, `scripts/run_report.py`）

**Files:**
- Create: `src/evaluation/badcase_analyzer.py`
- Create: `src/evaluation/report_writer.py`
- Create: `scripts/run_report.py`
- Test: `tests/test_badcase_analyzer.py`

> **核心契约（Spec 6.4）**：
> - `badcase_analyzer.py` 对比 `Exp 1'`（基线）与 `Exp 2b/3a/3b`（目标臂）的逐题执行日志，精确统计 `fixed`（基线错、目标对）与 `regressed`（基线对、目标错），将基线失败原因归类为 `AssertionError / EdgeCase`、`SyntaxError`、`Type/Name/AttributeError`、`Index/Key/ValueError`、`TimeoutError`、`Other`，并自动挑出 **3 个不同类别的代表性代码前后对照样例**；
> - `report_writer.py` 将所有实验臂的 `EvalPlus` (542 合并 Micro Pass@1 + `MBPP+` 378 + `HumanEval+` 164 + 95% CI)、关键相邻臂配对 McNemar p-value（含诚实的“统计噪声带”标注）、`LiveCodeBench` Functional Holdout、`lm-eval` (`GSM8K` 200 + `MMLU` 400) 与 Badcase 案例汇总输出为 `reports/stage3_eval_report.md`。

- [ ] **Step 1: 编写失败测试 `tests/test_badcase_analyzer.py`**

```python
from __future__ import annotations

from pathlib import Path

from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report


def test_badcase_analyzer_categorizes_and_picks_3_diverse_examples() -> None:
    baseline = [
        {"task_id": "T1", "passed": False, "error_type": "AssertionError", "response": "def f(): return 0"},
        {"task_id": "T2", "passed": False, "error_type": "IndexError", "response": "def g(a): return a[9]"},
        {"task_id": "T3", "passed": False, "error_type": "TimeoutError", "response": "def h():\n while True: pass"},
        {"task_id": "T4", "passed": True, "error_type": None, "response": "def k(): return 1"},
    ]
    target = [
        {"task_id": "T1", "passed": True, "error_type": None, "response": "def f(): return 1"},
        {"task_id": "T2", "passed": True, "error_type": None, "response": "def g(a): return a[0] if a else None"},
        {"task_id": "T3", "passed": True, "error_type": None, "response": "def h(): return 42"},
        {"task_id": "T4", "passed": False, "error_type": "AssertionError", "response": "def k(): return 2"},
    ]
    res = analyze_badcases(baseline, target, top_examples=3)
    assert res["fixed_count"] == 3
    assert res["regressed_count"] == 1
    assert len(res["examples"]) == 3
    assert len({ex["category"] for ex in res["examples"]}) == 3


def test_stage3_report_writer_emits_ci_mcnemar_and_noise_band(tmp_path: Path) -> None:
    he_1p = {f"HE/{i}": (i < 5) for i in range(10)}
    mb_1p = {f"MB/{i}": (i < 5) for i in range(10)}
    he_2a = {f"HE/{i}": (i < 6) for i in range(10)}
    mb_2a = {f"MB/{i}": (i < 6) for i in range(10)}

    bundles = [
        ArmEvalBundle(
            arm_name="Exp 1' (2K Dirty Python)",
            role="因果起点",
            humaneval_plus=he_1p,
            mbpp_plus=mb_1p,
            lcb_holdout={"LCB/0": False, "LCB/1": True},
            gsm8k_acc=0.45,
            mmlu_acc=0.58,
        ),
        ArmEvalBundle(
            arm_name="Exp 2a (2K Clean Real)",
            role="Stage 1 清洗臂",
            humaneval_plus=he_2a,
            mbpp_plus=mb_2a,
            lcb_holdout={"LCB/0": True, "LCB/1": True},
            gsm8k_acc=0.47,
            mmlu_acc=0.59,
        ),
    ]
    out = write_stage3_eval_report(
        report_path=tmp_path / "stage3_eval_report.md",
        bundles=bundles,
        comparisons=[("Exp 1' (2K Dirty Python)", "Exp 2a (2K Clean Real)")],
        badcase_summary={"fixed_count": 2, "regressed_count": 0, "category_counts": {"Logic / Edge Case": 2}, "examples": []},
    )
    txt = out.read_text(encoding="utf-8")
    assert "合并 542 题 Micro Pass@1" in txt
    assert "配对 McNemar 检验" in txt
    assert "统计噪声带" in txt
    assert "LiveCodeBench" in txt
```

- [ ] **Step 2: 运行测试验证失败**

Run: `E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_badcase_analyzer.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: 实现 `src/evaluation/badcase_analyzer.py`、`src/evaluation/report_writer.py` 与 `scripts/run_report.py`**

`src/evaluation/badcase_analyzer.py`:
```python
from __future__ import annotations

from collections import Counter
from typing import Any


def classify_error_category(error_type: str | None) -> str:
    err = str(error_type or "").strip()
    if not err or err == "AssertionError":
        return "Logic / Edge Case"
    if err in {"SyntaxError", "IndentationError", "NoCodeBlockError"}:
        return "Syntax / Format"
    if err in {"IndexError", "KeyError", "ValueError", "ZeroDivisionError"}:
        return "Boundary / Container"
    if err in {"TypeError", "NameError", "AttributeError", "UnboundLocalError"}:
        return "API / Typing"
    if err in {"TimeoutError", "RecursionError"}:
        return "Complexity / Timeout"
    return "Other Runtime"


def analyze_badcases(
    baseline_rows: list[dict[str, Any]],
    target_rows: list[dict[str, Any]],
    top_examples: int = 3,
) -> dict[str, Any]:
    base_map = {str(r["task_id"]): r for r in baseline_rows}
    targ_map = {str(r["task_id"]): r for r in target_rows}
    shared = sorted(set(base_map) & set(targ_map))

    fixed: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()

    for tid in shared:
        b = base_map[tid]
        t = targ_map[tid]
        b_ok = bool(b.get("passed"))
        t_ok = bool(t.get("passed"))
        if (not b_ok) and t_ok:
            cat = classify_error_category(b.get("error_type"))
            cat_counts[cat] += 1
            fixed.append(
                {
                    "task_id": tid,
                    "category": cat,
                    "baseline_error": b.get("error_type") or "AssertionError",
                    "baseline_code": str(b.get("response") or "")[:600],
                    "target_code": str(t.get("response") or "")[:600],
                }
            )
        elif b_ok and (not t_ok):
            regressed.append({"task_id": tid, "target_error": t.get("error_type") or "AssertionError"})

    # Pick diverse examples across categories first
    selected: list[dict[str, Any]] = []
    seen_cats: set[str] = set()
    for item in fixed:
        if item["category"] not in seen_cats:
            selected.append(item)
            seen_cats.add(item["category"])
            if len(selected) >= top_examples:
                break
    if len(selected) < top_examples:
        seen_ids = {x["task_id"] for x in selected}
        for item in fixed:
            if item["task_id"] not in seen_ids:
                selected.append(item)
                if len(selected) >= top_examples:
                    break

    return {
        "paired_total": len(shared),
        "fixed_count": len(fixed),
        "regressed_count": len(regressed),
        "category_counts": dict(cat_counts),
        "examples": selected,
    }
```

`src/evaluation/report_writer.py`:
```python
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.stats import bootstrap_pass_at_1_ci, paired_mcnemar_test


@dataclass
class ArmEvalBundle:
    arm_name: str
    role: str
    humaneval_plus: dict[str, bool] = field(default_factory=dict)
    mbpp_plus: dict[str, bool] = field(default_factory=dict)
    lcb_holdout: dict[str, bool] = field(default_factory=dict)
    gsm8k_acc: float | None = None
    mmlu_acc: float | None = None

    def merged_evalplus(self) -> dict[str, bool]:
        merged = {f"HE::{k}": v for k, v in self.humaneval_plus.items()}
        merged.update({f"MBPP::{k}": v for k, v in self.mbpp_plus.items()})
        return merged


def _fmt_pct_ci(outcomes: dict[str, bool], n_resamples: int = 1000, seed: int = 42) -> str:
    if not outcomes:
        return "—"
    m, lo, hi = bootstrap_pass_at_1_ci(list(outcomes.values()), n_resamples=n_resamples, seed=seed)
    return f"{m:.2%} [{lo:.2%}, {hi:.2%}]"


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val:.2%}" if val is not None else "—"


def write_stage3_eval_report(
    report_path: Path,
    bundles: list[ArmEvalBundle],
    comparisons: list[tuple[str, str]],
    badcase_summary: dict[str, Any] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Path:
    by_name = {b.arm_name: b for b in bundles}
    lines = [
        "# Stage 3 严格因果后训练消融与统计显著性评测报告\n",
        "> 基座：`Qwen/Qwen3-4B-Base`（单卡 A800 80GB 全程 bf16 LoRA，非思考 ChatML `template: qwen`）；"
        "`Exp 0` 仅作基座锚点，所有数据工程因果增益 Δ 从同协议纯 Python SFT 对照臂 `Exp 1'` 起算。\n",
        "## 1. 全矩阵评测总表（EvalPlus 合并 542 题 Micro Pass@1 + LiveCodeBench Holdout + 通用防遗忘）\n",
        "| 实验臂 | 角色 | 合并 542 题 Micro Pass@1 (95% CI) | MBPP+ (378) | HumanEval+ (164) | LiveCodeBench Holdout (95% CI) | GSM8K (200) | MMLU (400) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for b in bundles:
        merged = b.merged_evalplus()
        lines.append(
            f"| {b.arm_name} | {b.role} | {_fmt_pct_ci(merged, n_resamples, seed)} | "
            f"{_fmt_pct_ci(b.mbpp_plus, n_resamples, seed)} | {_fmt_pct_ci(b.humaneval_plus, n_resamples, seed)} | "
            f"{_fmt_pct_ci(b.lcb_holdout, n_resamples, seed)} | {_fmt_opt_pct(b.gsm8k_acc)} | {_fmt_opt_pct(b.mmlu_acc)} |"
        )

    lines.extend(
        [
            "",
            "## 2. 关键相邻对照配对 McNemar 检验（EvalPlus 合并 542 题）\n",
            "| 对照组（Target vs Baseline） | 样本数 | Δ Pass@1 | 净修复 (`b`: 0→1) | 回退 (`c`: 1→0) | McNemar p-value | 显著性结论 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for base_name, targ_name in comparisons:
        if base_name not in by_name or targ_name not in by_name:
            continue
        b_out = by_name[base_name].merged_evalplus()
        t_out = by_name[targ_name].merged_evalplus()
        if not (set(b_out) & set(t_out)):
            continue
        res = paired_mcnemar_test(b_out, t_out, alpha=alpha)
        verdict = "处于统计噪声带 (p > 0.05)" if res.in_noise_band else f"统计显著 (p <= {alpha}, {res.method})"
        lines.append(
            f"| `{targ_name}` vs `{base_name}` | {res.n_paired} | {res.delta:+.2%} | "
            f"+{res.b_only_target_pass} | -{res.c_only_baseline_pass} | `{res.p_value:.4f}` | {verdict} |"
        )

    if badcase_summary:
        lines.extend(
            [
                "",
                "## 3. Badcase 根因归因与前后代码修复样例\n",
                f"- **修复题数（Baseline 错 → Target 对）**：`{badcase_summary.get('fixed_count', 0)}`",
                f"- **回退题数（Baseline 对 → Target 错）**：`{badcase_summary.get('regressed_count', 0)}`",
                f"- **错误根因分类分布**：`{badcase_summary.get('category_counts', {})}`",
            ]
        )
        for idx, ex in enumerate(badcase_summary.get("examples", []), start=1):
            lines.extend(
                [
                    "",
                    f"### 样例 {idx}: `{ex['task_id']}` — `{ex['category']}`（基线报错：`{ex['baseline_error']}`）",
                    "**基线输出（失败）**：",
                    "```python",
                    ex["baseline_code"],
                    "```",
                    "**目标臂输出（通过）**：",
                    "```python",
                    ex["target_code"],
                    "```",
                ]
            )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
```

`scripts/run_report.py`:
```python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report
from src.evaluation.stats import load_evalplus_task_outcomes


def _load_lcb_outcomes(path: Path) -> dict[str, bool]:
    if not path.exists():
        return {}
    return {str(r["task_id"]): bool(r["passed"]) for r in read_jsonl(path)}


def _load_lm_eval_acc(path: Path, task_prefix: str) -> float | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    results = data.get("results", {})
    for key, val in results.items():
        if key.startswith(task_prefix) and isinstance(val, dict):
            for metric_key in ("exact_match,strict-match", "exact_match,flexible-extract", "acc,none", "acc"):
                if metric_key in val:
                    return float(val[metric_key])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3c: Aggregate EvalPlus, LiveCodeBench, lm-eval, and Badcase into final report")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--results-index", type=Path, required=True, help="JSON mapping arm entries to eval file paths")
    parser.add_argument("--report-path", type=Path, default=Path("reports/stage3_eval_report.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    index: dict[str, Any] = json.loads(args.results_index.read_text(encoding="utf-8"))

    bundles: list[ArmEvalBundle] = []
    for entry in index["arms"]:
        he_plus = load_evalplus_task_outcomes(Path(entry["humaneval_eval"]))[1] if entry.get("humaneval_eval") else {}
        mb_plus = load_evalplus_task_outcomes(Path(entry["mbpp_eval"]))[1] if entry.get("mbpp_eval") else {}
        lcb = _load_lcb_outcomes(Path(entry["lcb_jsonl"])) if entry.get("lcb_jsonl") else {}
        gsm = _load_lm_eval_acc(Path(entry["gsm8k_json"]), "gsm8k") if entry.get("gsm8k_json") else None
        mmlu = _load_lm_eval_acc(Path(entry["mmlu_json"]), "mmlu") if entry.get("mmlu_json") else None
        bundles.append(
            ArmEvalBundle(
                arm_name=str(entry["name"]),
                role=str(entry.get("role", "")),
                humaneval_plus=he_plus,
                mbpp_plus=mb_plus,
                lcb_holdout=lcb,
                gsm8k_acc=gsm,
                mmlu_acc=mmlu,
            )
        )

    badcase_summary = None
    if index.get("badcase_baseline_jsonl") and index.get("badcase_target_jsonl"):
        badcase_summary = analyze_badcases(
            read_jsonl(Path(index["badcase_baseline_jsonl"])),
            read_jsonl(Path(index["badcase_target_jsonl"])),
            top_examples=3,
        )

    out = write_stage3_eval_report(
        report_path=args.report_path,
        bundles=bundles,
        comparisons=[tuple(pair) for pair in index.get("comparisons", [])],
        badcase_summary=badcase_summary,
        n_resamples=int(eval_cfg["bootstrap_resamples"]),
        alpha=float(eval_cfg["significance_alpha"]),
        seed=int(cfg["seed"]),
    )
    print(f"Stage 3 evaluation report written to {out}", flush=True)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest tests/test_badcase_analyzer.py -v
```
Expected: `2 passed`, ruff 0 errors.

Commit:
```powershell
git add src/evaluation/badcase_analyzer.py src/evaluation/report_writer.py scripts/run_report.py tests/test_badcase_analyzer.py
git commit -m "feat(evaluation): add badcase root-cause analyzer and Stage 3 final ablation report generator"
```

---

### Task 9: 单卡 A800 (80GB) 全程 bf16 训练配置集、一键云端编排脚本与 Stage 3 断网端到端冒烟测试（`train_configs/`, `tests/test_stage3_e2e_smoke.py`）

**Files:**
- Create: `train_configs/a800_sft_exp1_dirty8k.yaml`
- Create: `train_configs/a800_sft_exp1_prime_dirty2k.yaml`
- Create: `train_configs/a800_sft_exp2a_clean2k.yaml`
- Create: `train_configs/a800_sft_exp2b_mix2k.yaml`
- Create: `train_configs/a800_dpo_exp3a_onpolicy.yaml`
- Create: `train_configs/a800_grpo_exp3b_filtered.yaml`
- Create: `train_configs/a800_grpo_exp3b_random.yaml`
- Create: `train_configs/run_a800_pipeline.sh`
- Test: `tests/test_stage3_e2e_smoke.py`

> **单卡 A800 (80GB) 全程 bf16 严格对齐契约（Spec 6.1 & 6.3）**：
> - 所有 SFT 臂：`model_name_or_path: Qwen/Qwen3-4B-Base`，`template: qwen`（非思考 ChatML），`bf16: true`，`finetuning_type: lora`，`lora_rank: 32`，`lora_alpha: 64`，`lora_target: all`，`learning_rate: 1.0e-4`，`lr_scheduler_type: cosine`，`warmup_ratio: 0.05`，`cutoff_len: 2048`，`packing: true`；
> - `Exp 1'` / `Exp 2a` / `Exp 2b` 统一固定相同 `max_steps`（由本地 Stage 3a `run_format.py` 实测校准后的值同步锁定，默认 `150`），`Exp 1` 固定 `num_train_epochs: 2.0`；
> - `Exp 3a` On-policy DPO：`stage: dpo`，`pref_beta: 0.1`，`learning_rate: 5.0e-6`，基于合并后的 `Exp 2b` 权重启动；
> - `Exp 3b` GRPO：`filtered` 与 `random` 同 `max_steps: 120`、同 `num_generations: 8`、同纯二元执行奖励。

- [ ] **Step 1: 创建全部 7 份 `train_configs/a800_*.yaml` 与 `train_configs/run_a800_pipeline.sh`**

`train_configs/a800_sft_exp1_dirty8k.yaml`:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

dataset_dir: data/formatted
dataset: exp1_dirty_8k
template: qwen
cutoff_len: 2048
packing: true
overwrite_cache: true
preprocessing_num_workers: 8

output_dir: checkpoints/exp1_dirty_8k_s42
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
seed: 42
report_to: none
```

`train_configs/a800_sft_exp1_prime_dirty2k.yaml`:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

dataset_dir: data/formatted
dataset: exp1_prime_dirty_2k
template: qwen
cutoff_len: 2048
packing: true
overwrite_cache: true
preprocessing_num_workers: 8

output_dir: checkpoints/exp1_prime_dirty_2k_s42
logging_steps: 10
save_steps: 75
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
max_steps: 150
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
seed: 42
report_to: none
```

`train_configs/a800_sft_exp2a_clean2k.yaml`:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

dataset_dir: data/formatted
dataset: exp2a_clean_2k
template: qwen
cutoff_len: 2048
packing: true
overwrite_cache: true
preprocessing_num_workers: 8

output_dir: checkpoints/exp2a_clean_2k_s42
logging_steps: 10
save_steps: 75
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
max_steps: 150
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
seed: 42
report_to: none
```

`train_configs/a800_sft_exp2b_mix2k.yaml`:
```yaml
model_name_or_path: Qwen/Qwen3-4B-Base
stage: sft
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

dataset_dir: data/formatted
dataset: exp2b_mix_2k
template: qwen
cutoff_len: 2048
packing: true
overwrite_cache: true
preprocessing_num_workers: 8

output_dir: checkpoints/exp2b_mix_2k_s42
logging_steps: 10
save_steps: 75
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 1.0e-4
max_steps: 150
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
seed: 42
report_to: none
```

`train_configs/a800_dpo_exp3a_onpolicy.yaml`:
```yaml
model_name_or_path: checkpoints/exp2b_mix_2k_s42_merged
stage: dpo
do_train: true
finetuning_type: lora
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target: all

pref_beta: 0.1
pref_loss: sigmoid

dataset_dir: data/formatted
dataset: exp3a_onpolicy_dpo
template: qwen
cutoff_len: 2048
overwrite_cache: true
preprocessing_num_workers: 8

output_dir: checkpoints/exp3a_onpolicy_dpo_s42
logging_steps: 5
save_steps: 50
plot_loss: true
overwrite_output_dir: true

per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 5.0e-6
num_train_epochs: 2.0
lr_scheduler_type: cosine
warmup_ratio: 0.1
bf16: true
seed: 42
report_to: none
```

`train_configs/a800_grpo_exp3b_filtered.yaml`:
```yaml
model_name_or_path: checkpoints/exp2b_mix_2k_s42_merged
dataset_path: data/formatted/grpo_filtered_pool.jsonl
output_dir: checkpoints/exp3b_grpo_filtered_s42
seed: 42

lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
target_modules: all-linear

learning_rate: 5.0e-6
max_steps: 120
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
num_generations: 8
max_prompt_length: 1024
max_completion_length: 1024
beta: 0.04
use_vllm: true
vllm_gpu_memory_utilization: 0.35

pass_reward: 1.0
format_reward: 0.1
sandbox_timeout_sec: 3.0
sandbox_max_workers: 8
```

`train_configs/a800_grpo_exp3b_random.yaml`:
```yaml
model_name_or_path: checkpoints/exp2b_mix_2k_s42_merged
dataset_path: data/formatted/grpo_random_pool.jsonl
output_dir: checkpoints/exp3b_grpo_random_s42
seed: 42

lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
target_modules: all-linear

learning_rate: 5.0e-6
max_steps: 120
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
num_generations: 8
max_prompt_length: 1024
max_completion_length: 1024
beta: 0.04
use_vllm: true
vllm_gpu_memory_utilization: 0.35

pass_reward: 1.0
format_reward: 0.1
sandbox_timeout_sec: 3.0
sandbox_max_workers: 8
```

`train_configs/run_a800_pipeline.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail

# Single A800 (80GB) bf16 closed-loop training & evaluation orchestration script.
# Prerequisite: run `python scripts/run_format.py` locally or here so data/formatted/ passes blocking sanity check.

export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

merge_lora() {
  local base_model="$1"
  local adapter_dir="$2"
  local export_dir="$3"
  if [ -d "${export_dir}" ]; then
    echo "[Skip] Merged model exists: ${export_dir}"
    return
  fi
  llamafactory-cli export \
    --model_name_or_path "${base_model}" \
    --adapter_name_or_path "${adapter_dir}" \
    --template qwen \
    --finetuning_type lora \
    --export_dir "${export_dir}" \
    --export_size 4 \
    --export_legacy_format false
}

eval_model_full() {
  local tag="$1"
  local model_dir="$2"
  local out_dir="outputs/eval/${tag}"
  mkdir -p "${out_dir}"

  evalplus.evaluate --model "${model_dir}" --dataset humaneval --backend vllm --greedy --root "${out_dir}"
  evalplus.evaluate --model "${model_dir}" --dataset mbpp --backend vllm --greedy --root "${out_dir}"
  python scripts/run_eval_lcb.py --model-path "${model_dir}" --output-jsonl "${out_dir}/lcb_holdout.jsonl"
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks gsm8k --limit 200 --seed 42 --output_path "${out_dir}/gsm8k"
  lm_eval --model vllm --model_args "pretrained=${model_dir},dtype=bfloat16,gpu_memory_utilization=0.8" \
    --tasks mmlu --limit 400 --seed 42 --output_path "${out_dir}/mmlu"
}

echo "=== [1/5] Exp 0 Base Reference Anchor ==="
eval_model_full "exp0_base" "Qwen/Qwen3-4B-Base"

echo "=== [2/5] SFT Arms (Exp 1 + Core 2-Seed Exp 1' / Exp 2a / Exp 2b) ==="
llamafactory-cli train train_configs/a800_sft_exp1_dirty8k.yaml
merge_lora "Qwen/Qwen3-4B-Base" "checkpoints/exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged"
eval_model_full "exp1_dirty_8k_s42" "checkpoints/exp1_dirty_8k_s42_merged"

for seed in 42 123; do
  for arm in exp1_prime_dirty2k exp2a_clean2k exp2b_mix2k; do
    cfg="train_configs/a800_sft_${arm}.yaml"
    ckpt="checkpoints/${arm}_s${seed}"
    merged="${ckpt}_merged"
    llamafactory-cli train "${cfg}" seed="${seed}" output_dir="${ckpt}"
    merge_lora "Qwen/Qwen3-4B-Base" "${ckpt}" "${merged}"
    eval_model_full "${arm}_s${seed}" "${merged}"
  done
done

echo "=== [3/5] On-policy K=8 Sampling & Pass@8 Bucketing on unseen verifiable_rl_pool ==="
python scripts/run_onpolicy.py --model-path "checkpoints/exp2b_mix2k_s42_merged"

echo "=== [4/5] Exp 3a On-policy DPO ==="
llamafactory-cli train train_configs/a800_dpo_exp3a_onpolicy.yaml model_name_or_path="checkpoints/exp2b_mix2k_s42_merged"
merge_lora "checkpoints/exp2b_mix2k_s42_merged" "checkpoints/exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged"
eval_model_full "exp3a_onpolicy_dpo_s42" "checkpoints/exp3a_onpolicy_dpo_s42_merged"

echo "=== [5/5] Exp 3b GRPO Ablation (Pass@8 Filtered vs Equal-Step Random) ==="
python scripts/run_grpo.py --config train_configs/a800_grpo_exp3b_filtered.yaml
merge_lora "checkpoints/exp2b_mix2k_s42_merged" "checkpoints/exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged"
eval_model_full "exp3b_grpo_filtered_s42" "checkpoints/exp3b_grpo_filtered_s42_merged"

python scripts/run_grpo.py --config train_configs/a800_grpo_exp3b_random.yaml
merge_lora "checkpoints/exp2b_mix2k_s42_merged" "checkpoints/exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged"
eval_model_full "exp3b_grpo_random_s42" "checkpoints/exp3b_grpo_random_s42_merged"

echo "All A800 Stage 3 runs finished! Run scripts/run_report.py to generate reports/stage3_eval_report.md."
```

- [ ] **Step 2: 编写 Stage 3 离线端到端冒烟测试 `tests/test_stage3_e2e_smoke.py`**

```python
from __future__ import annotations

from pathlib import Path

import yaml

from src.common.io import read_jsonl, save_parquet, write_jsonl
from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.grpo_reward import compute_batch_execution_rewards
from src.evaluation.onpolicy_builder import OnPolicyConfig, build_dpo_and_grpo_datasets
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report
from src.formatting.dataset_builder import ArmBuildConfig, build_all_sft_arms
from src.formatting.general_mix import GeneralSample, filter_and_decontaminate_general
from src.formatting.sanity_check import SanityCheckConfig, run_blocking_sanity_check
from tests.test_sanity_check import MockQwenTokenizer


def test_train_configs_yaml_validity_and_unified_max_steps() -> None:
    root = Path("train_configs")
    expected_files = [
        "a800_sft_exp1_dirty8k.yaml",
        "a800_sft_exp1_prime_dirty2k.yaml",
        "a800_sft_exp2a_clean2k.yaml",
        "a800_sft_exp2b_mix2k.yaml",
        "a800_dpo_exp3a_onpolicy.yaml",
        "a800_grpo_exp3b_filtered.yaml",
        "a800_grpo_exp3b_random.yaml",
    ]
    loaded = {fn: yaml.safe_load((root / fn).read_text(encoding="utf-8")) for fn in expected_files}

    # Verify causal alignment across Exp 1' / Exp 2a / Exp 2b
    sft_steps = {
        loaded["a800_sft_exp1_prime_dirty2k.yaml"]["max_steps"],
        loaded["a800_sft_exp2a_clean2k.yaml"]["max_steps"],
        loaded["a800_sft_exp2b_mix2k.yaml"]["max_steps"],
    }
    assert len(sft_steps) == 1
    for fn in ("a800_sft_exp1_dirty8k.yaml", "a800_sft_exp1_prime_dirty2k.yaml", "a800_sft_exp2a_clean2k.yaml", "a800_sft_exp2b_mix2k.yaml"):
        assert loaded[fn]["template"] == "qwen"
        assert loaded[fn]["bf16"] is True
        assert loaded[fn]["lora_rank"] == 32
        assert loaded[fn]["lora_alpha"] == 64

    # Verify GRPO filtered vs random share identical max_steps and pure binary reward
    gf = loaded["a800_grpo_exp3b_filtered.yaml"]
    gr = loaded["a800_grpo_exp3b_random.yaml"]
    assert gf["max_steps"] == gr["max_steps"]
    assert gf["pass_reward"] == 1.0 and gf["format_reward"] == 0.1
    assert (root / "run_a800_pipeline.sh").exists()


def test_stage3_full_offline_smoke_pipeline(tmp_path: Path) -> None:
    # 1. General mix + decontam
    cands = [
        GeneralSample(
            id=f"g_{i}",
            source="tulu3",
            instruction=f"Describe practical time management habits for daily work scenario {i}.",
            response=f"Prioritize deep focus blocks and review tasks each evening in scenario {i}.",
        )
        for i in range(6)
    ]
    gen = filter_and_decontaminate_general(cands, eval_reference_texts=[], target_count=4, seed=42)

    # 2. Build 4 SFT arms + blocking sanity check
    code_rows = [
        {
            "id": f"c_{i}",
            "source": "evol",
            "instruction": f"Write `inc_{i}(x)` returning x + {i}.",
            "response": f"Add offset.\n```python\ndef inc_{i}(x):\n    return x + {i}\n```",
            "extracted_code": f"def inc_{i}(x):\n    return x + {i}",
            "prompt_tokens": 15,
            "response_tokens": 25,
            "quality_score": 4.2,
            "meta": {},
        }
        for i in range(12)
    ]
    synth_rows = [
        {
            "slot_id": f"s_{i}",
            "difficulty": "medium",
            "problem_statement": f"Implement `mul_{i}(x: int) -> int` returning x * {i + 2}.",
            "entry_point": f"mul_{i}",
            "reference_response": f"Multiply input.\n```python\ndef mul_{i}(x: int) -> int:\n    return x * {i + 2}\n```",
            "reference_solution": f"def mul_{i}(x: int) -> int:\n    return x * {i + 2}",
            "unit_tests": f"assert mul_{i}(2) == {2 * (i + 2)}",
        }
        for i in range(6)
    ]
    d8k = tmp_path / "d8k.jsonl"
    d2k = tmp_path / "d2k.jsonl"
    clean_pq = tmp_path / "clean.parquet"
    synth_sft = tmp_path / "sft.jsonl"
    fmt_dir = tmp_path / "formatted"
    write_jsonl(d8k, code_rows)
    write_jsonl(d2k, code_rows[:6])
    save_parquet(clean_pq, code_rows)
    write_jsonl(synth_sft, synth_rows[:3])

    build_res = build_all_sft_arms(
        cfg=ArmBuildConfig(
            exp1_dirty_8k_path=d8k,
            exp1_prime_dirty_2k_path=d2k,
            real_clean_pool_path=clean_pq,
            verifiable_sft_path=synth_sft,
            output_dir=fmt_dir,
            system_prompt="You are a helpful assistant.",
            exp1_code_size=12,
            exp1_prime_code_size=6,
            exp2a_clean_code_size=6,
            exp2b_real_code_size=3,
            exp2b_synth_code_size=3,
            seed=42,
        ),
        general_samples=gen.kept,
    )
    tok = MockQwenTokenizer()
    for arm_name, meta in build_res["arms"].items():
        sc = run_blocking_sanity_check(arm_name, read_jsonl(Path(meta["path"])), tok, SanityCheckConfig(max_seq_len=2048))
        assert sc["passed"] is True

    # 3. On-policy DPO/GRPO + pure binary reward
    rl_rows = synth_rows[3:]
    cands_map = {
        r["slot_id"]: [
            r["reference_response"],
            f"Wrong impl.\n```python\ndef {r['entry_point']}(x: int) -> int:\n    return -1\n```",
        ]
        for r in rl_rows
    }
    op = build_dpo_and_grpo_datasets(rl_rows, cands_map, "You are a helpful assistant.", OnPolicyConfig(num_samples_k=2, sandbox_timeout_sec=1.0))
    assert len(op.dpo_rows) == 3
    assert len(op.grpo_filtered_rows) == 3

    rewards = compute_batch_execution_rewards(
        [rl_rows[0]["reference_response"]],
        [rl_rows[0]["unit_tests"]],
        timeout_sec=1.0,
    )
    assert rewards == [1.1]

    # 4. Badcase + Report
    bc = analyze_badcases(
        [{"task_id": "HE/0", "passed": False, "error_type": "AssertionError", "response": "def f(): return 0"}],
        [{"task_id": "HE/0", "passed": True, "error_type": None, "response": "def f(): return 1"}],
    )
    report = write_stage3_eval_report(
        report_path=tmp_path / "stage3_eval_report.md",
        bundles=[
            ArmEvalBundle("Exp 1'", "基线", {"HE/0": False}, {"MB/0": False}, {"LCB/0": False}, 0.4, 0.5),
            ArmEvalBundle("Exp 2b", "合成", {"HE/0": True}, {"MB/0": True}, {"LCB/0": True}, 0.42, 0.51),
        ],
        comparisons=[("Exp 1'", "Exp 2b")],
        badcase_summary=bc,
    )
    assert "Exp 2b" in report.read_text(encoding="utf-8")
```

- [ ] **Step 3: 运行全套 Stage 1 + Stage 2 + Stage 3 离线测试与 Lint 并提交**

Run:
```powershell
E:\Anaconda\envs\cde-data\python.exe -m ruff check src tests scripts
E:\Anaconda\envs\cde-data\python.exe -m pytest -v --durations=10
```
Expected: 全套测试全部通过（耗时 `< 10s`，单测全离线无网络依赖），`ruff` 0 errors。

Commit:
```powershell
git add train_configs/ tests/test_stage3_e2e_smoke.py
git commit -m "feat(stage3): add single-A800 bf16 train_configs, cloud pipeline script, and Stage 3 e2e offline smoke test"
```

---

## 本地 Stage 3a 真实数据验收步骤（全部任务实现完成后立即执行）

完成 Task 1 ~ Task 9 后，在本地 `cde-data` 环境执行真实 Stage 1/2 产物格式化与阻塞式 `Qwen/Qwen3-4B-Base` Token 级体检：

```powershell
E:\Anaconda\envs\cde-data\python.exe scripts/run_format.py --config configs/experiments.yaml
```

验收检查项：
1. `data/formatted/general_350_clean.jsonl` 恰好 `350` 条且通过 `GSM8K`/`MMLU` 10-gram 去污（`0` 污染）；
2. `data/formatted/{exp1_dirty_8k,exp1_prime_dirty_2k,exp2a_clean_2k,exp2b_mix_2k}.jsonl` 分别恰好 `8,000 / 2,350 / 2,350 / 2,350` 条；
3. `reports/stage3_sanity_check.md` 四臂全部 `PASS`（无重复 BOS、Prompt Mask `100%`、`<|im_end|>` 监督 `100%`、`P99 <= 2048`、截断率 `< 2%`）；
4. 根据 `run_format.py` 输出的真实 `recommended_unified_max_steps`，同步锁定 `train_configs/a800_sft_{exp1_prime_dirty2k,exp2a_clean2k,exp2b_mix2k}.yaml` 中的 `max_steps` 并提交归档，随后即可直接上云单卡 A800 (80GB) 一键开跑！

---

## 自检核对清单（Spec Coverage & Consistency）

1. **Spec 6.1（统一基座、A800 bf16 LoRA、2000+350 预算对齐、通用 350 去污）**：由 Task 1 (`configs/experiments.yaml`)、Task 2 (`general_mix.py`)、Task 3 (`dataset_builder.py`) 与 Task 9 (`train_configs/a800_*.yaml`) 完整覆盖；且 `Exp 2b` 的 `1,000` 条真实精筛严格取自 `Exp 2a` 的前 `1,000` 条以进一步收紧因果控制。
2. **Spec 6.2（阻塞式 Token 级 Sanity Check）**：由 Task 4 (`sanity_check.py` + `scripts/run_format.py`) 完整覆盖，已结合本地真实 `Qwen/Qwen3-4B-Base` Tokenizer 实测校准（`<|im_start|>=151644`, `<|im_end|>=151645`, `eos=<|endoftext|>=151643`）。
3. **Spec 6.3（10 评测点因果矩阵 + On-policy `K=8` DPO + Pass@8 精筛 vs 随机纯二元奖励 GRPO）**：由 Task 5 (`onpolicy_builder.py` + `scripts/run_onpolicy.py`)、Task 6 (`grpo_reward.py` + `scripts/run_grpo.py`) 与 Task 9 (`train_configs/run_a800_pipeline.sh`) 完整覆盖。
4. **Spec 6.4（EvalPlus 542 题 Micro Pass@1 + 1,000× Bootstrap 95% CI + 配对 McNemar + `LiveCodeBench` post-2024-06 Functional Easy+Medium Holdout + `lm-eval` + Badcase 归因）**：由 Task 7 (`stats.py`, `livecodebench_eval.py`, `scripts/run_eval_lcb.py`) 与 Task 8 (`badcase_analyzer.py`, `report_writer.py`, `scripts/run_report.py`) 完整覆盖。
