from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.common.async_llm import LLMResponse
from src.curation.decontamination import BenchmarkProblem
from src.synthesis.pipeline import SynthesisPipelineDeps, run_synthesis_pipeline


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
    summary = await run_synthesis_pipeline(
        cfg=cfg,
        pilot_slots=6,
        num_slots_override=None,
        naive_slots_override=2,
        min_kept_override=None,
        deps=deps,
    )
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


@pytest.mark.asyncio
async def test_skip_call1_errors_freezes_failed_call1_slots(tmp_path: Path) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    call1_path = work_dir / "simula_call1_problem_tests.jsonl"
    backend = ScriptedMockSynthesisBackend()
    rows = []
    for idx in range(4):
        sid = f"synth_{idx:05d}"
        if idx == 3:
            rows.append({"slot_id": sid, "error": "timeout", "raw_output": None})
        else:
            res = await backend.complete(sid, "You are a problem author", sid, 0.7)
            rows.append({"slot_id": sid, "raw_output": res.text, "prompt_tokens": 10, "completion_tokens": 10, "error": None})
    call1_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    cfg = {
        "seed": 42,
        "work_dir": str(work_dir),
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
            "pilot_slots": 4,
            "target_final_samples": 10,
            "min_kept_after_synthesis": 2,
            "sft_split_size": 1,
            "naive_baseline_slots": 0,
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
        backend=backend,
        encoder=UniqueOrthogonalEncoder(),
        benchmarks=[],
        stage1_embeddings={},
    )
    summary = await run_synthesis_pipeline(
        cfg=cfg,
        pilot_slots=4,
        num_slots_override=None,
        naive_slots_override=0,
        min_kept_override=None,
        deps=deps,
        skip_call1_errors=True,
    )
    assert summary["simula_slots"] == 4
    assert summary["final_kept"] == 3
    assert len(call1_path.read_text(encoding="utf-8").splitlines()) == 4
