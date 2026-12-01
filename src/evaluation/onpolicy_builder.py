from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.evaluation.sandbox_guard import check_safe_python_ast, wrap_with_sentinel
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
    sentinels: dict[str, str] = {}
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
            is_safe, _ = check_safe_python_ast(cleaned, strict=False)
            if not is_safe:
                job_valid_code[jid] = False
                continue
            job_valid_code[jid] = True
            script, sentinel = wrap_with_sentinel(cleaned, unit_tests)
            jobs.append((jid, script))
            sentinels[jid] = sentinel

    outcomes = run_batch_in_sandbox(
        jobs,
        timeout_sec=cfg.sandbox_timeout_sec,
        max_workers=cfg.sandbox_max_workers,
        expected_sentinels=sentinels,
        require_sentinel=True,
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

    # An empty filtered pool used to fall back to the *whole* random pool, which silently turned the
    # "pass@8 精筛 vs 等步随机" ablation into "every problem vs every problem": the two arms would
    # then be the same dataset and the comparison vacuous.
    if not grpo_filtered_rows:
        raise ValueError(
            "grpo_filtered_rows is empty: no problem had pass_count in "
            f"[{cfg.grpo_min_pass}, {cfg.grpo_max_pass}] out of K={cfg.num_samples_k}. "
            "The equal-step GRPO ablation needs both arms; widen the window or fix the sampler "
            "instead of falling back to the full pool."
        )
    rng = random.Random(cfg.seed)
    random_pool = list(all_grpo_formatted)
    if len(random_pool) < len(grpo_filtered_rows):
        raise ValueError(
            f"random pool has {len(random_pool)} formatted problems but the filtered pool needs "
            f"{len(grpo_filtered_rows)}; the two GRPO arms would not be equal-sized."
        )
    rng.shuffle(random_pool)
    grpo_random_rows = random_pool[: len(grpo_filtered_rows)]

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
