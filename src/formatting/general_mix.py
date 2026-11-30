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
    return not (CODE_SIGNAL_RE.search(combined) or MATH_SIGNAL_RE.search(combined))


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
    min_instruction_chars: int = 15,
    min_response_chars: int = 30,
    max_total_chars: int = 6000,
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
        min_instruction_chars=min_instruction_chars,
        min_response_chars=min_response_chars,
        max_total_chars=max_total_chars,
    )
    write_jsonl(cache_path, [s.to_dict() for s in res.kept])
    return res
