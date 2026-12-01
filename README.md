# Code-Data-Engine

[![CI](https://github.com/wty336/code-data-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/wty336/code-data-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

End-to-end Python code corpus curation, verifiable blind-decoupled synthesis, and EvalPlus / LiveCodeBench closed-loop post-training engine (`SFT` + `On-policy DPO` + `Pass@k GRPO`).

## Architecture Overview

- **Stage 1 (`src/curation/`)**: Multi-source resilient ingestion (60,000 scanned across 3 sources → 27,258 pure-Python dirty baseline snapshot `raw_python_dirty_pool.parquet` to isolate language filtering from quality curation), code-specific AST cleaning funnel + PII redaction, 3-level progressive dedup (L1 SHA-256 + L2 identifier-normalized 256-perm MinHash + L3 cached semantic dedup with sensitivity sweep), leak-free OOF quality classifier distillation, and EvalPlus (`HumanEval+` / `MBPP+`) dual-mode decontamination (`11,870` kept).
- **Stage 2 (`src/synthesis/`)**: Pilot-calibrated 2-wave Simula taxonomy planner, blind-decoupled synthesis (problem+tests first, blind solution second), AST anti-cheat auditor, locked-test sandbox self-correction, CuratorKIT fail-closed quality gate, and strict disjoint split into `verifiable_sft` (1,000) and `verifiable_rl_pool` (1,070).
- **Stage 3 (`src/formatting/`, `src/training/`, `src/evaluation/`)**: Token-level non-thinking ChatML/EOS loss-mask sanity check on `Qwen/Qwen3-4B-Base`, unified TRL + PEFT bf16 LoRA causal ablation on single A800 (80GB), EvalPlus 542-problem Micro Pass@1 with Bootstrap 95% CI & Holm–Bonferroni corrected McNemar p-values, untouched `LiveCodeBench` Functional (post-2024-06) holdout, and `GSM8K`/`MMLU` anti-forgetting regression with Wilson 95% CI.

## Quickstart (Local CPU Development)

```bash
conda create -n cde-data python=3.10 -y
conda run -n cde-data pip install -e ".[dev]"
conda run -n cde-data pytest -v --durations=10
```

## Documentation

- Architecture Specification (Rev 3): [docs/superpowers/specs/2026-11-28-code-data-engine-design.md](docs/superpowers/specs/2026-11-28-code-data-engine-design.md)
- Stage 1 Implementation Plan: [docs/superpowers/plans/2026-11-28-stage1-curation-engine.md](docs/superpowers/plans/2026-11-28-stage1-curation-engine.md)
