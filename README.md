# Code-Data-Engine

[![CI](https://github.com/wty336/code-data-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/wty336/code-data-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Multi-stage code corpus curation, out-of-core large-scale pretraining data engine (`src/scale/`, V2), and verifiable post-training synthesis & alignment loop (`SFT` + `On-policy DPO` + `Pass@k GRPO`, V1).

---

## V2 Large-Scale Pretraining Data Engine (`src/scale/`)

Out-of-core, checkpoint-resumable (`kill -9` SHA-256 deterministic) pipeline targeting **Python / JavaScript / C++** from `bigcode/starcoderdata` (60 / 172 shards ingested: `13,365,383` raw files / ~23 GB at `4,662 docs/s`, peak RSS `1.5 GB`; full closed-loop benchmarked end-to-end on the deterministic **3,000,000-file** sample across CPU-32GB & single RTX 4090).

### End-to-End Measured Funnel (3M Closed Loop)

| Stage | Input → Kept | Retention | Highlights / Measured Performance |
| :--- | ---: | ---: | :--- |
| **Stage 0 · Stream Ingest** (`ingest.py`) | → `3,000,000` (`py 1.2M / js 1.0M / cpp 0.8M`) | 100% | Full 60-shard run = `13,365,383` docs; zstd Parquet `3.8×` compression |
| **Stage 1 · 6-Rule Clean** (`code_cleaner.py`, `steps.py`) | `3,000,000` → `2,734,673` | 91.16% | Calibrated after 2 human audits (60 + 80 samples); `3,219 docs/s` (16 workers), peak RSS **`97.2 MB`**, `kill -9` resume 24/24 SHA-256 identical |
| **Stage 2A · L1 PySpark Dedup** (`spark_dedup.py`) | `2,734,673` → `2,532,038` | 92.59% | 6 GB heap spill stress test: `11.5 GiB` shuffle, `12.3 GiB` mem spill, `4.9 GiB` disk spill, zero OOM (`100.8 s`) |
| **Stage 2B · L2 DataTrove MinHash** (`datatrove_minhash.py`) | `2,532,038` → `2,243,656` | 88.61% | 4-stage external MinHash (`184 s`); V1 `24,497` regression Jaccard `0.895` |
| **Stage 3A/3B · Embed & OOF Quality** (`ray_embed_score.py`) | `2,243,656` → `1,682,742` | 75.00% | `BAAI/bge-small-en-v1.5` (`~918 docs/s`, `42.2 min`); 7,500 LLM teacher labels (`Cohen's κ = 0.746`, ¥16.47); OOF Spearman `0.537–0.619` |
| **Stage 3C · L3 FAISS SemDeDup** (`semdedup_faiss.py`) | `1,682,742` → `1,478,665` | 87.87% | K-Means (`n=10,000`); **`82.9×`** speedup vs `O(N²)` on V1 `24,497` (`100.4 s → 1.21 s`), kept Jaccard `0.9999` |
| **Stage 3D · Dual-Mode Decontam** (`stream_decontam.py`) | `1,478,665` → **`1,473,972`** | 99.68% | EvalPlus + LiveCodeBench + MultiPL-E (`py 643,921 / js 482,934 / cpp 347,117`) |
| **Stage 3E · Downstream Signal** (`bpb_eval.py`) | — | — | `Qwen3-4B-Base` bits-per-byte drops **`−12.4% ~ −21.5%`** across kept vs dropped (paired & unpaired 95% CIs exclude 0) |
| **Stage 4A · `mmap` Pretrain Pack** (`mmap_packer.py`) | `1,473,972` → `1,129,296` (`python 60% / js 20% / cpp 20%`) | — | **`1,685,430,272`** packed tokens (`411,482` seqs × `4096`, `50.03%` FIM); `uint32 mmap` loader `workers=8` = **`651,781 tok/s`** |
| **Stage 4B · V1 Seed Export** (`seed_exporter.py`) | `643,921` Python → **`20,000` seeds** | — | Top-20% quality (`score ≥ 2.5879`), AST function extraction covering `9,999 / 10,000` L3 clusters |

### V2 Technical Reports (`reports_scale/`)

- Report 01 (Ingest, 6-Rule Funnel & Misclassification Audits): [reports_scale/01_ingest_and_cleaning_funnel.md](reports_scale/01_ingest_and_cleaning_funnel.md)
- Report 02 (L1/L2/L3 Dedup, Spill & V1 Regression): [reports_scale/02_dedup_scale_and_v1_benchmark.md](reports_scale/02_dedup_scale_and_v1_benchmark.md)
- Report 03 (Embeddings, Teacher κ, OOF Classifier, Decontam & bpb): [reports_scale/03_embedding_and_quality_classifier.md](reports_scale/03_embedding_and_quality_classifier.md)
- Report 04 (`mmap` Packing, Loader Throughput & Seed Contract): [reports_scale/04_mmap_packing_and_seeds.md](reports_scale/04_mmap_packing_and_seeds.md)
- Report 05 (Dataset Card & ModelScope Release): [reports_scale/05_dataset_card_and_release.md](reports_scale/05_dataset_card_and_release.md)

### V2 Quickstart & Release

```bash
# Install core + scale dependencies (Linux cloud / GPU node)
pip install -e ".[dev,scale]"

# Run offline smoke test across Stage 0-4
python scripts/run_scale_stage.py --smoke 2000 --tasks 2 --workers 2

# Export L3+3D clean Parquet shards + README card and publish to ModelScope
python -m src.scale.modelscope_release export \
  --final-root data/scale/dedup/final \
  --scored-root data/scale/dedup/scored \
  --out-dir data/scale/release_pkg

python -m src.scale.modelscope_release publish \
  --export-dir data/scale/release_pkg \
  --dataset-id <namespace>/code-data-engine-v2-3m \
  --out-release-json data/scale/release.json \
  --version v1.0.0
```

---

## V1 Post-Training & Synthesis Engine (`src/curation/`, `src/synthesis/`, `src/training/`, `src/evaluation/`)

End-to-end Python code corpus curation, verifiable blind-decoupled synthesis, and EvalPlus / LiveCodeBench closed-loop post-training engine (`SFT` + `On-policy DPO` + `Pass@k GRPO`).

- **Stage 1 (`src/curation/`)**: Multi-source resilient ingestion (60,000 scanned across 3 sources → 27,258 pure-Python dirty baseline snapshot `raw_python_dirty_pool.parquet`), code-specific AST cleaning funnel + PII redaction, 3-level progressive dedup (L1 SHA-256 + L2 identifier-normalized 256-perm MinHash + L3 cached semantic dedup), leak-free OOF quality classifier distillation, and EvalPlus (`HumanEval+` / `MBPP+`) dual-mode decontamination (`11,870` kept).
- **Stage 2 (`src/synthesis/`)**: Pilot-calibrated 2-wave Simula taxonomy planner, blind-decoupled synthesis (problem+tests first, blind solution second), AST anti-cheat auditor, locked-test sandbox self-correction, CuratorKIT fail-closed quality gate, and strict disjoint split into `verifiable_sft` (1,000) and `verifiable_rl_pool` (1,070).
- **Stage 3 (`src/formatting/`, `src/training/`, `src/evaluation/`)**: Token-level non-thinking ChatML/EOS loss-mask sanity check on `Qwen/Qwen3-4B-Base`, unified TRL + PEFT bf16 LoRA causal ablation on single A800 (80GB), EvalPlus 542-problem Micro Pass@1 with Bootstrap 95% CI & Holm–Bonferroni corrected McNemar p-values, untouched `LiveCodeBench` Functional (post-2024-06) holdout, and `GSM8K`/`MMLU` anti-forgetting regression with Wilson 95% CI.

## Quickstart (Local CPU Development & CI)

```bash
conda create -n cde-data python=3.10 -y
conda run -n cde-data pip install -e ".[dev]"
conda run -n cde-data pytest -q
ruff check src tests scripts
```

## Documentation

- **Full Project Walkthrough (Chinese · V1 + V2 End-to-End Guide)**: [docs/PROJECT_WORKFLOW_GUIDE.md](docs/PROJECT_WORKFLOW_GUIDE.md)
- **ModelScope Public Dataset (V2 Clean Corpus, 1.47M rows / 2.39 GiB)**: [wtyu336/code-data-engine](https://modelscope.cn/datasets/wtyu336/code-data-engine)
- V1 Architecture Specification (Rev 3): [docs/superpowers/specs/2026-11-28-code-data-engine-design.md](docs/superpowers/specs/2026-11-28-code-data-engine-design.md)
- V2 Large-Scale Engine Specification: [docs/superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md](docs/superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md)
- Milestone Completion Records: [M0](docs/superpowers/records/2026-12-03-m0-completion-record.md) · [M1](docs/superpowers/records/2026-12-03-m1-completion-record.md) · [M2](docs/superpowers/records/2026-12-03-m2-completion-record.md) · [M3](docs/superpowers/records/2026-12-03-m3-completion-record.md) · [M4](docs/superpowers/records/2026-12-04-m4-packing-and-seeds.md)
