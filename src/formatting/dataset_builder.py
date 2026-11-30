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
