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
    r"\b(?:python|javascript|typescript|java|c\+\+|golang|rust|sql|html|css|regex|algorithm|leetcode|debugging|compile|"
    r"programming|coding|software\s+development|source\s+code|programaci[oó]n|c[oó]digo)\b)",
    re.IGNORECASE,
)
MATH_SIGNAL_RE = re.compile(
    r"(\\frac|\\int|\\sum|\\sqrt|\\begin\{|(?:\$[^$]+\$)|\b(?:equation|integral|derivative|theorem|polynomial|"
    r"probability|algebra|geometry|calculus|matrix|eigenvalue|calculate|arithmetic|gsm8k|mmlu)\b)",
    re.IGNORECASE,
)
NON_LATIN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0400-\u04ff\u0600-\u06ff]")
NON_ENGLISH_LATIN_RE = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff\u00a1\u00bf\u00ab\u00bb]")
ENGLISH_STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "and",
        "in",
        "for",
        "on",
        "with",
        "that",
        "this",
        "a",
        "an",
        "you",
        "your",
        "it",
        "as",
        "can",
        "have",
        "has",
        "from",
        "or",
        "by",
        "not",
        "will",
        "would",
        "how",
        "what",
        "why",
        "when",
        "which",
        "who",
        "if",
        "do",
        "does",
        "about",
        "into",
        "more",
        "their",
        "they",
    }
)
FOREIGN_LATIN_STOPWORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "que",
        "para",
        "por",
        "una",
        "unos",
        "con",
        "como",
        "pero",
        "este",
        "esta",
        "estos",
        "estas",
        "son",
        "le",
        "les",
        "des",
        "une",
        "dans",
        "pour",
        "avec",
        "est",
        "sont",
        "der",
        "die",
        "das",
        "und",
        "ist",
        "nicht",
        "mit",
        "auf",
        "ein",
        "eine",
    }
)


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


def _looks_like_pure_english(text: str) -> bool:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) < 6:
        return True
    en_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
    foreign_hits = sum(1 for w in words if w in FOREIGN_LATIN_STOPWORDS)
    if foreign_hits >= 2 and foreign_hits >= en_hits:
        return False
    return (en_hits / len(words)) >= 0.12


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
    if NON_LATIN_RE.search(combined) or NON_ENGLISH_LATIN_RE.search(combined):
        return False
    ascii_letters = sum(1 for ch in combined if ("a" <= ch.lower() <= "z"))
    if ascii_letters / max(len(combined), 1) < 0.55:
        return False
    if not _looks_like_pure_english(combined):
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
    allow_empty_reference: bool = False,
) -> GeneralMixResult:
    if not eval_reference_texts and not allow_empty_reference:
        # Without reference text there is no decontamination at all: the 350 general samples could
        # then overlap GSM8K/MMLU verbatim and the anti-forgetting numbers would be measured on
        # contaminated data. Fail closed instead of silently skipping the check.
        raise ValueError(
            "filter_and_decontaminate_general needs eval_reference_texts (GSM8K/MMLU prompts); "
            "an empty reference set turns decontamination into a no-op."
        )
    eval_ngrams: set[tuple[str, ...]] = set()
    for txt in eval_reference_texts:
        eval_ngrams.update(_word_ngrams(txt, ngram_n))
    if not eval_ngrams and not allow_empty_reference:
        raise ValueError("eval_reference_texts produced no n-grams; decontamination would be a no-op.")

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
        "decontam_disabled_by_caller": bool(allow_empty_reference and not eval_ngrams),
    }
    return GeneralMixResult(kept=kept, stats=stats)


def load_gsm8k_mmlu_reference_texts(
    gsm8k_limit: int = 1319,
    mmlu_limit: int = 2000,
    allow_partial: bool = False,
) -> list[str]:
    """Load GSM8K and MMLU test prompts for 10-gram decontamination of general anti-forgetting data.

    A download failure used to print a warning and return whatever loaded, which silently disabled
    decontamination for the missing benchmark. Both sources are required unless allow_partial=True.
    """
    from datasets import load_dataset

    refs: list[str] = []
    failures: list[str] = []
    try:
        ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
        for idx, row in enumerate(ds_gsm):
            if idx >= gsm8k_limit:
                break
            refs.append(str(row.get("question", "")))
    except Exception as exc:  # noqa: BLE001
        failures.append(f"gsm8k: {type(exc).__name__}: {exc}")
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
        failures.append(f"mmlu: {type(exc).__name__}: {exc}")
        print(f"[Warn] Unable to load cais/mmlu for general decontam: {exc}", flush=True)

    if failures and not allow_partial:
        raise RuntimeError(
            "Cannot decontaminate the general mix: reference prompts failed to load "
            f"({'; '.join(failures)}). Re-run with network access or pass allow_partial=True explicitly."
        )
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
    target_qualified_pool: int = 1500,
) -> list[GeneralSample]:
    from datasets import load_dataset

    candidates: list[GeneralSample] = []
    qualified_count = 0
    specs = [
        (primary_dataset, "train", "tulu3"),
        (fallback_dataset, "train_sft", "ultrachat_200k"),
    ]
    for ds_name, split_name, tag in specs:
        try:
            stream = load_dataset(ds_name, split=split_name, streaming=True)
            for idx, row in enumerate(stream):
                if idx >= max_scan_rows or qualified_count >= target_qualified_pool:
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
                sample = GeneralSample(
                    id=f"gen_{tag}_{idx:06d}",
                    source=f"{tag}:{src_sub}" if src_sub else tag,
                    instruction=pair[0],
                    response=pair[1],
                )
                candidates.append(sample)
                if is_non_code_non_math_english(sample.instruction, sample.response):
                    qualified_count += 1
            if qualified_count >= target_qualified_pool:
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
    allow_missing_eval_refs: bool = False,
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
    refs = (
        eval_reference_texts
        if eval_reference_texts is not None
        else load_gsm8k_mmlu_reference_texts(allow_partial=allow_missing_eval_refs)
    )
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
