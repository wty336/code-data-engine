from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from src.common.io import read_jsonl
from src.evaluation.badcase_analyzer import analyze_badcases
from src.evaluation.report_writer import ArmEvalBundle, write_stage3_eval_report
from src.evaluation.stats import load_evalplus_badcase_rows, load_evalplus_task_outcomes

ARM_REGISTRY: list[tuple[str, str, str]] = [
    ("exp0_base", "Exp 0 (Base Anchor)", "参考锚点"),
    ("exp1_dirty_8k_s42", "Exp 1 (8K Dirty Python, s42)", "多而脏上限"),
    ("exp1_prime_dirty_2k_s42", "Exp 1' (2K Dirty+350, s42)", "同量脏对照"),
    ("exp1_prime_dirty_2k_s123", "Exp 1' (2K Dirty+350, s123)", "同量脏对照(seed123)"),
    ("exp2a_clean_2k_s42", "Exp 2a (2K Clean+350, s42)", "Stage 1 清洗臂"),
    ("exp2a_clean_2k_s123", "Exp 2a (2K Clean+350, s123)", "Stage 1 清洗臂(seed123)"),
    ("exp2b_mix_2k_s42", "Exp 2b (1K+1K Synth+350, s42)", "真实+合成臂"),
    ("exp2b_mix_2k_s123", "Exp 2b (1K+1K Synth+350, s123)", "真实+合成臂(seed123)"),
    ("exp3a_onpolicy_dpo_s42", "Exp 3a (On-policy DPO, s42)", "On-policy DPO"),
    ("exp3b_grpo_filtered_s42", "Exp 3b-filtered (Pass@8 GRPO, s42)", "Pass@8 精筛 GRPO"),
    ("exp3b_grpo_random_s42", "Exp 3b-random (Random GRPO, s42)", "等步随机 GRPO"),
]

DEFAULT_COMPARISONS: list[tuple[str, str]] = [
    ("Exp 1' (2K Dirty+350, s42)", "Exp 2a (2K Clean+350, s42)"),
    ("Exp 2a (2K Clean+350, s42)", "Exp 2b (1K+1K Synth+350, s42)"),
    ("Exp 1' (2K Dirty+350, s42)", "Exp 2b (1K+1K Synth+350, s42)"),
    ("Exp 2b (1K+1K Synth+350, s42)", "Exp 3a (On-policy DPO, s42)"),
    ("Exp 2b (1K+1K Synth+350, s42)", "Exp 3b-filtered (Pass@8 GRPO, s42)"),
    ("Exp 3b-random (Random GRPO, s42)", "Exp 3b-filtered (Pass@8 GRPO, s42)"),
]


def load_lcb_outcomes(path: Path) -> tuple[dict[str, bool], int]:
    """Return (judged outcomes, number of problems the judge could not adjudicate).

    Rows with judged=False are benchmark-side problems (design rows, undecodable private tests); they
    must leave the denominator rather than be counted as model failures.
    """
    if not path.exists():
        return {}, 0
    rows = read_jsonl(path)
    judged = {str(r["task_id"]): bool(r["passed"]) for r in rows if r.get("judged", True)}
    return judged, sum(1 for r in rows if not r.get("judged", True))


def build_training_budget(checkpoints_dir: Path) -> dict[str, Any]:
    """Derive each arm's steps and equivalent epochs from what actually ran.

    The report used to claim "3 epochs" as a constant. `train_meta.json` (written by run_sft) records
    the packed sequence count, the global batch and the resolved step count, so the table now states
    the numbers the run produced instead of the numbers the doc assumed.
    """
    rows: list[dict[str, Any]] = []
    for dir_tag, display_name, _role in ARM_REGISTRY:
        if dir_tag.startswith(("exp0", "exp3a", "exp3b")):
            continue  # DPO/GRPO arms are not epoch-scheduled SFT arms
        meta_path = checkpoints_dir / dir_tag / "train_meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        packed = int(meta.get("packed_sequences") or 0)
        global_bs = int(meta.get("global_batch_size") or 0)
        steps = int(meta.get("total_train_steps") or 0)
        if not packed or not global_bs:
            continue
        steps_per_epoch = max(1, -(-packed // global_bs))
        rows.append(
            {
                "arm": display_name,
                "packed_sequences": packed,
                "global_batch": global_bs,
                "steps_per_epoch": steps_per_epoch,
                "schedule": (
                    f"max_steps={meta['max_steps']}" if meta.get("max_steps") else f"epochs={meta.get('num_train_epochs')}"
                ),
                "steps": steps,
                "epochs": steps * global_bs / packed,
            }
        )
    return {
        "rows": rows,
        "notes": [
            "等效 epoch 数 = `steps * global_batch_size / packed_sequences`，由 `train_meta.json` 回算。",
            "`packed_sequences` 是打包后的序列数（packing=true 后每条约 3072 token），不是原始样本数。",
            "四组 SFT 臂（`Exp 1` / `Exp 1'` / `Exp 2a` / `Exp 2b`）均采用统一 `max_steps=70` 的等 token 预算；`Exp 1` 约覆盖 8K 脏池 1 个 epoch，`Exp 1'`/`2a`/`2b` 为同样本量（2K+350）因果对照。",
        ],
    }


def build_methodology_notes(
    eval_dir: Path,
    formatted_dir: Path,
    checkpoints_dir: Path,
) -> list[str]:
    """Assemble factual protocol & limitation notes directly from run artifacts."""
    notes: list[str] = []

    exp1_meta_path = checkpoints_dir / "exp1_dirty_8k_s42" / "train_meta.json"
    if exp1_meta_path.exists():
        meta = json.loads(exp1_meta_path.read_text(encoding="utf-8"))
        if meta.get("max_steps") is not None:
            eq = meta.get("epochs_equivalent")
            eq_str = f"（等效 `{eq}` epoch）" if eq is not None else ""
            notes.append(
                f"**`Exp 1` 算力预算口径**：`Exp 1` 与 `Exp 1'` / `Exp 2a` / `Exp 2b` 统一按 "
                f"`max_steps={meta.get('max_steps')}`（实跑 `{meta.get('total_train_steps')}` 步{eq_str}）"
                "对齐等 token 预算，四臂输入 token 总量一致，数据构成为唯一变量。"
            )
        else:
            notes.append(
                f"**`Exp 1` 算力预算口径**：`Exp 1` 实际运行 `{meta.get('total_train_steps')}` 步"
                f"（`epochs={meta.get('num_train_epochs')}`），作为“多而脏上限”非等步数参考；"
                "严格等步数数据质量与合成归因以 `Exp 1'` / `Exp 2a` / `Exp 2b`（同 `max_steps`）为准。"
            )
    else:
        notes.append(
            "**`Exp 1` 算力预算口径**：四组 SFT 臂（`Exp 1` / `Exp 1'` / `Exp 2a` / `Exp 2b`）统一按 "
            "`max_steps=70` 对齐等 token 预算（`Exp 1` 约覆盖 8K 脏池 1 个 epoch）；"
            "同数据量质量与合成归因以 `Exp 1'` / `Exp 2a` / `Exp 2b` 为主链。"
        )

    multiturn_flag_file = eval_dir / ".lm_eval_fewshot_multiturn"
    if multiturn_flag_file.exists() and multiturn_flag_file.read_text(encoding="utf-8").strip() == "1":
        notes.append(
            "**`GSM8K / MMLU` 5-shot 口径**：全部实验臂（含 `Exp 0`）均经过服务器实测探测并统一锁定 "
            "`--apply_chat_template --fewshot_as_multiturn`，用于跨臂内部防遗忘对比。"
        )
    else:
        notes.append(
            "**`GSM8K / MMLU` 5-shot 口径**：全部实验臂（含 `Exp 0`）统一使用 `--apply_chat_template`"
            "（未启用 `--fewshot_as_multiturn`，5 个 shot 拼入单条 user message）；四臂及锚点口径一致，仅作采样抽检内部防遗忘护栏，不直接对齐文献原生全量口径。"
        )

    audit_path = formatted_dir / "stage3_contamination_audit.json"
    if audit_path.exists():
        audit_rows = json.loads(audit_path.read_text(encoding="utf-8"))
        by_arm = {r["arm"]: r for r in audit_rows if isinstance(r, dict) and "arm" in r}
        e2a = by_arm.get("exp2a_clean_2k")
        synth = by_arm.get("verifiable_sft")
        if e2a:
            synth_part = (
                f"；结构上不接触 EvalPlus 的合成零假设基线 `verifiable_sft` 总命中率亦为 `{synth['any_hit_rate']:.2%}`"
                f"（最长 `{synth['max_shared_run']}` 词）"
                if synth
                else ""
            )
            notes.append(
                f"**污染审计局限性说明**：`exp2a_clean_2k` 对 EvalPlus 题面 10-gram 命中为 `{e2a['prompt_10gram_hits']}`、"
                f"`≥25` 词连续重合为 `{e2a['bucket_ge_25']}`（最长 `{e2a['max_shared_run']}` 词）；"
                f"其余 `{e2a['bucket_15_24']}` 条 `15–24` 词标准解重合主要为 `is_prime` 试除循环与双重 `for` 循环等通用 Python 惯用法碰撞{synth_part}。"
                "为保持 `Exp 2a = Stage 1 流水线产物` 及 `Exp 2b ⊆ Exp 2a` 的严格因果定义，未作事后人工删改。"
            )

    return notes


def _resolve_lm_eval_json(path: Path) -> Path | None:
    """Newest lm_eval results file for a task directory (or the file itself)."""
    if not path.exists():
        return None
    if not path.is_dir():
        return path
    for pattern in ("results*.json", "*.json"):
        candidates = sorted(path.rglob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            return candidates[0]
    return None


def load_lm_eval_n(path: Path, task_prefix: str) -> int | None:
    """Effective number of scored examples, summed over the task or its subtasks.

    lm_eval records this per task; it is not `--limit`, because MMLU is a group of 57 subtasks and a
    `--limit 100` scores 100 items in each of them. Using the limit as n made the MMLU Wilson
    interval roughly 7x too wide (73.86% +- 8.5pp instead of +- 1.2pp).
    """
    target = _resolve_lm_eval_json(path) if path else None
    if target is None:
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    samples = data.get("n-samples") or {}
    if task_prefix in samples:
        effective = int(samples[task_prefix].get("effective") or 0)
        if effective:
            return effective
    total = sum(
        int(v.get("effective") or 0) for k, v in samples.items() if k.startswith(task_prefix)
    )
    return total or None



def _measured_n(entries: list[dict[str, Any]], key: str, fallback: int) -> int:
    """First arm that actually reported a count wins; the config limit is only a fallback."""
    for entry in entries:
        raw = entry.get(key)
        if not raw:
            continue
        n = load_lm_eval_n(Path(raw), "gsm8k" if key.startswith("gsm8k") else "mmlu")
        if n:
            return n
    return fallback


def load_lm_eval_acc(path: Path, task_prefix: str) -> float | None:
    if not path.exists():
        return None
    target_json = _resolve_lm_eval_json(path)
    if target_json is None:
        return None
    data = json.loads(target_json.read_text(encoding="utf-8"))
    results = data.get("results", {})
    for key, val in results.items():
        if key.startswith(task_prefix) and isinstance(val, dict):
            # flexible-extract first: an SFT model on code data stops emitting the "#### N"
            # terminator, so strict-match scores 0.54 where flexible scores 0.77 on the same
            # generations. Preferring strict would report a 30pp "forgetting" that is pure format.
            for metric_key in ("exact_match,flexible-extract", "exact_match,strict-match", "acc,none", "acc"):
                if metric_key in val:
                    return float(val[metric_key])
    return None


def _find_evalplus_file(arm_dir: Path, dataset_tag: str) -> str | None:
    matches = sorted(
        (p for p in arm_dir.rglob("*eval_results.json") if dataset_tag in p.as_posix().lower()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return str(matches[0]) if matches else None


def discover_eval_index(eval_dir: Path) -> dict[str, Any]:
    arms: list[dict[str, Any]] = []
    by_tag: dict[str, Path] = {}
    for dir_tag, display_name, role in ARM_REGISTRY:
        arm_dir = eval_dir / dir_tag
        if not arm_dir.is_dir():
            continue
        by_tag[dir_tag] = arm_dir
        entry: dict[str, Any] = {
            "tag": dir_tag,
            "name": display_name,
            "role": role,
            "humaneval_eval": _find_evalplus_file(arm_dir, "humaneval"),
            "mbpp_eval": _find_evalplus_file(arm_dir, "mbpp"),
            "lcb_jsonl": str(arm_dir / "lcb_holdout.jsonl") if (arm_dir / "lcb_holdout.jsonl").exists() else None,
            "gsm8k_json": str(arm_dir / "gsm8k") if (arm_dir / "gsm8k").exists() else None,
            "mmlu_json": str(arm_dir / "mmlu") if (arm_dir / "mmlu").exists() else None,
        }
        arms.append(entry)

    index: dict[str, Any] = {"arms": arms, "comparisons": [list(p) for p in DEFAULT_COMPARISONS]}
    base_dir = by_tag.get("exp1_prime_dirty_2k_s42")
    targ_dir = by_tag.get("exp3b_grpo_filtered_s42") or by_tag.get("exp2b_mix_2k_s42")
    if base_dir and targ_dir:
        base_lcb = base_dir / "lcb_holdout.jsonl"
        targ_lcb = targ_dir / "lcb_holdout.jsonl"
        if base_lcb.exists() and targ_lcb.exists():
            index["badcase_baseline_jsonl"] = str(base_lcb)
            index["badcase_target_jsonl"] = str(targ_lcb)
        else:
            b_mbpp = _find_evalplus_file(base_dir, "mbpp")
            t_mbpp = _find_evalplus_file(targ_dir, "mbpp")
            if b_mbpp and t_mbpp:
                index["badcase_baseline_evalplus"] = b_mbpp
                index["badcase_target_evalplus"] = t_mbpp
    return index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3c: Aggregate EvalPlus, LiveCodeBench, lm-eval, and Badcase into final report"
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--results-index", type=Path, default=None, help="JSON mapping arm entries to eval file paths")
    parser.add_argument("--eval-dir", type=Path, default=None, help="Auto-discover outputs/eval/<arm_tag> layout")
    parser.add_argument("--report-path", type=Path, default=Path("reports/stage3_eval_report.md"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    eval_cfg = cfg["evaluation"]
    if args.results_index is not None:
        index: dict[str, Any] = json.loads(args.results_index.read_text(encoding="utf-8"))
        eval_root = args.eval_dir or Path(cfg["outputs"]["eval_dir"])
    else:
        eval_root = args.eval_dir or Path(cfg["outputs"]["eval_dir"])
        index = discover_eval_index(eval_root)

    bundles: list[ArmEvalBundle] = []
    for entry in index["arms"]:
        he_plus = load_evalplus_task_outcomes(Path(entry["humaneval_eval"]))[1] if entry.get("humaneval_eval") else {}
        mb_plus = load_evalplus_task_outcomes(Path(entry["mbpp_eval"]))[1] if entry.get("mbpp_eval") else {}
        lcb, lcb_excluded = load_lcb_outcomes(Path(entry["lcb_jsonl"])) if entry.get("lcb_jsonl") else ({}, 0)
        gsm = load_lm_eval_acc(Path(entry["gsm8k_json"]), "gsm8k") if entry.get("gsm8k_json") else None
        mmlu = load_lm_eval_acc(Path(entry["mmlu_json"]), "mmlu") if entry.get("mmlu_json") else None
        bundles.append(
            ArmEvalBundle(
                arm_name=str(entry["name"]),
                role=str(entry.get("role", "")),
                humaneval_plus=he_plus,
                mbpp_plus=mb_plus,
                lcb_holdout=lcb,
                gsm8k_acc=gsm,
                mmlu_acc=mmlu,
                lcb_excluded=lcb_excluded,
            )
        )

    badcase_summary = None
    if index.get("badcase_baseline_jsonl") and index.get("badcase_target_jsonl"):
        badcase_summary = analyze_badcases(
            read_jsonl(Path(index["badcase_baseline_jsonl"])),
            read_jsonl(Path(index["badcase_target_jsonl"])),
            top_examples=3,
        )
    elif index.get("badcase_baseline_evalplus") and index.get("badcase_target_evalplus"):
        badcase_summary = analyze_badcases(
            load_evalplus_badcase_rows(Path(index["badcase_baseline_evalplus"])),
            load_evalplus_badcase_rows(Path(index["badcase_target_evalplus"])),
            top_examples=3,
        )

    training_budget = build_training_budget(Path("checkpoints"))
    if not training_budget["rows"]:
        print("[report] no train_meta.json found under checkpoints/; the budget table will be omitted", flush=True)

    methodology_notes = build_methodology_notes(
        eval_dir=eval_root,
        formatted_dir=Path(cfg["outputs"]["formatted_dir"]),
        checkpoints_dir=Path("checkpoints"),
    )

    lm_cfg = eval_cfg.get("lm_eval", {})
    out = write_stage3_eval_report(
        report_path=args.report_path,
        bundles=bundles,
        comparisons=[tuple(pair) for pair in index.get("comparisons", [])],
        badcase_summary=badcase_summary,
        n_resamples=int(eval_cfg["bootstrap_resamples"]),
        alpha=float(eval_cfg["significance_alpha"]),
        confidence_level=float(eval_cfg.get("confidence_level", 0.95)),
        seed=int(cfg["seed"]),
        training_budget=training_budget if training_budget["rows"] else None,
        gsm8k_n=_measured_n(index.get("arms", []), "gsm8k_json", int(lm_cfg.get("gsm8k_limit", 200))),
        mmlu_n=_measured_n(index.get("arms", []), "mmlu_json", int(lm_cfg.get("mmlu_limit", 400))),
        methodology_notes=methodology_notes,
    )
    print(f"Stage 3 evaluation report written to {out}", flush=True)


if __name__ == "__main__":
    main()
