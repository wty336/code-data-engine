from __future__ import annotations

import json
from pathlib import Path

import yaml

from scripts.run_report import build_methodology_notes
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
    # All four SFT arms share one 70-step token budget, so data composition is the only variable.
    sft_steps = {
        loaded[fn]["max_steps"]
        for fn in (
            "a800_sft_exp1_dirty8k.yaml",
            "a800_sft_exp1_prime_dirty2k.yaml",
            "a800_sft_exp2a_clean2k.yaml",
            "a800_sft_exp2b_mix2k.yaml",
        )
    }
    assert sft_steps == {70}
    for fn in (
        "a800_sft_exp1_dirty8k.yaml",
        "a800_sft_exp1_prime_dirty2k.yaml",
        "a800_sft_exp2a_clean2k.yaml",
        "a800_sft_exp2b_mix2k.yaml",
    ):
        assert loaded[fn]["bf16"] is True
        assert loaded[fn]["lora_r"] == 32
        assert loaded[fn]["lora_alpha"] == 64
        assert loaded[fn]["max_seq_len"] == 3072
        assert str(loaded[fn]["dataset_path"]).startswith("data/formatted/")

    dpo = loaded["a800_dpo_exp3a_onpolicy.yaml"]
    assert dpo["bf16"] is True
    assert dpo["beta"] == 0.1
    assert dpo["lora_r"] == 32
    assert dpo["max_length"] == 3072

    # Verify Exp 1 preserves equal-step checkpoint (70) while running 2.0 epochs upper bound
    # Exp 1 now shares the equal-token budget instead of running a free 2.0 epochs, and 70 packed
    # steps is ~one full pass over the 8000-row dirty pool, so no dirty sample is left unseen.
    exp1 = loaded["a800_sft_exp1_dirty8k.yaml"]
    assert exp1["max_steps"] == 70
    assert "num_train_epochs" not in exp1
    assert exp1["save_steps"] == 35
    assert exp1["save_total_limit"] == 2

    # Verify GRPO filtered vs random share identical max_steps and pure binary reward
    gf = loaded["a800_grpo_exp3b_filtered.yaml"]
    gr = loaded["a800_grpo_exp3b_random.yaml"]
    assert gf["max_steps"] == gr["max_steps"]
    assert gf["pass_reward"] == 1.0 and gf["format_reward"] == 0.1
    pipeline_sh = (root / "run_a800_pipeline.sh").read_text(encoding="utf-8")
    assert "llamafactory-cli" not in pipeline_sh
    assert "scripts/run_sft.py" in pipeline_sh
    assert "scripts/run_dpo.py" in pipeline_sh
    assert "scripts/run_grpo.py" in pipeline_sh
    assert "scripts/merge_lora.py" in pipeline_sh
    assert "resolve_lm_eval_fewshot_flag" in pipeline_sh
    assert "--fewshot_as_multiturn" in pipeline_sh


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
    gen = filter_and_decontaminate_general(
        cands, eval_reference_texts=[], target_count=4, seed=42, allow_empty_reference=True
    )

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
    op = build_dpo_and_grpo_datasets(
        rl_rows, cands_map, "You are a helpful assistant.", OnPolicyConfig(num_samples_k=2, sandbox_timeout_sec=1.0)
    )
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
        methodology_notes=["示例说明：保留 step-70 检查点"],
    )
    report_txt = report.read_text(encoding="utf-8")
    assert "Exp 2b" in report_txt
    assert "## 评测口径与局限性说明" in report_txt
    assert "保留 step-70 检查点" in report_txt


def test_build_methodology_notes_reads_protocol_and_audit_files(tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    fmt_dir = tmp_path / "formatted"
    ckpt_dir = tmp_path / "checkpoints"
    eval_dir.mkdir()
    fmt_dir.mkdir()
    ckpt_dir.mkdir()

    (eval_dir / ".lm_eval_fewshot_multiturn").write_text("1\n", encoding="utf-8")
    (fmt_dir / "stage3_contamination_audit.json").write_text(
        json.dumps(
            [
                {
                    "arm": "exp2a_clean_2k",
                    "prompt_10gram_hits": 0,
                    "bucket_15_24": 17,
                    "bucket_ge_25": 0,
                    "max_shared_run": 24,
                    "any_hit_rate": 0.0157,
                },
                {
                    "arm": "verifiable_sft",
                    "prompt_10gram_hits": 0,
                    "bucket_15_24": 1,
                    "bucket_ge_25": 0,
                    "max_shared_run": 17,
                    "any_hit_rate": 0.02,
                },
            ]
        ),
        encoding="utf-8",
    )

    notes_on = build_methodology_notes(eval_dir, fmt_dir, ckpt_dir)
    joined_on = "\n".join(notes_on)
    assert "--fewshot_as_multiturn" in joined_on
    assert "17" in joined_on
    assert "2.00%" in joined_on

    (eval_dir / ".lm_eval_fewshot_multiturn").write_text("0\n", encoding="utf-8")
    notes_off = build_methodology_notes(eval_dir, fmt_dir, ckpt_dir)
    assert "未启用 `--fewshot_as_multiturn`" in "\n".join(notes_off)

    # Exp 1 equal-step budget note must reflect max_steps=70 without printing epochs=None
    exp1_ckpt = ckpt_dir / "exp1_dirty_8k_s42"
    exp1_ckpt.mkdir()
    (exp1_ckpt / "train_meta.json").write_text(
        json.dumps({"max_steps": 70, "total_train_steps": 70, "epochs_equivalent": 0.97}),
        encoding="utf-8",
    )
    notes_exp1 = "\n".join(build_methodology_notes(eval_dir, fmt_dir, ckpt_dir))
    assert "max_steps=70" in notes_exp1
    assert "None" not in notes_exp1
