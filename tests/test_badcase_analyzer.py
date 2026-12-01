from __future__ import annotations

import json
from pathlib import Path

from scripts.run_report import discover_eval_index, load_lm_eval_acc
from src.common.io import write_jsonl
from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report
from src.evaluation.stats import load_evalplus_badcase_rows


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
    assert res["attribution"] == "exception"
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
    assert "Wilson CI" in txt
    assert "45.00% [" in txt


def test_run_report_discover_eval_dir_and_lm_eval_nested_json(tmp_path: Path) -> None:
    for arm_tag in ("exp1_prime_dirty_2k_s42", "exp3b_grpo_filtered_s42"):
        arm_dir = tmp_path / arm_tag
        (arm_dir / "humaneval").mkdir(parents=True)
        (arm_dir / "mbpp").mkdir(parents=True)
        (arm_dir / "gsm8k" / "model_sub").mkdir(parents=True)
        (arm_dir / "mmlu" / "model_sub").mkdir(parents=True)

        passed = "pass" if "grpo" in arm_tag else "fail"
        he_res = {"eval": {"HumanEval/0": [{"base_status": passed, "plus_status": passed, "solution": "def f(): return 1"}]}}
        mb_res = {"eval": {"Mbpp/1": [{"base_status": passed, "plus_status": passed, "solution": "def g(): return 2"}]}}
        (arm_dir / "humaneval" / "samples_eval_results.json").write_text(json.dumps(he_res), encoding="utf-8")
        (arm_dir / "mbpp" / "samples_eval_results.json").write_text(json.dumps(mb_res), encoding="utf-8")
        (arm_dir / "gsm8k" / "model_sub" / "results_2026.json").write_text(
            json.dumps({"results": {"gsm8k": {"exact_match,strict-match": 0.65}}}),
            encoding="utf-8",
        )
        (arm_dir / "mmlu" / "model_sub" / "results_2026.json").write_text(
            json.dumps({"results": {"mmlu": {"acc,none": 0.72}}}),
            encoding="utf-8",
        )
        write_jsonl(arm_dir / "lcb_holdout.jsonl", [{"task_id": "LCB/0", "passed": "grpo" in arm_tag, "error_type": None, "response": "ok"}])

    idx = discover_eval_index(tmp_path)
    assert len(idx["arms"]) == 2
    assert load_lm_eval_acc(Path(idx["arms"][0]["gsm8k_json"]), "gsm8k") == 0.65
    assert load_lm_eval_acc(Path(idx["arms"][0]["mmlu_json"]), "mmlu") == 0.72

    ep_badcases = load_evalplus_badcase_rows(Path(idx["arms"][0]["mbpp_eval"]))
    assert ep_badcases[0]["task_id"] == "Mbpp/1"
    assert ep_badcases[0]["passed"] is False
    ep_target = load_evalplus_badcase_rows(Path(idx["arms"][1]["mbpp_eval"]))
    ep_summary = analyze_badcases(ep_badcases, ep_target)
    assert ep_summary["attribution"] == "status_only"
