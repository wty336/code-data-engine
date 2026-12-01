from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.curation.decontamination import _word_ngrams


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


@dataclass(frozen=True)
class EvalPlusBenchmarkItem:
    task_id: str
    benchmark: str
    prompt: str
    canonical_solution: str


def load_evalplus_full_benchmarks(local_only: bool = False) -> list[EvalPlusBenchmarkItem]:
    """Load HumanEval+ and MBPP+ prompts AND canonical solutions for full n-gram audit."""
    from datasets import DownloadConfig, load_dataset

    dl_cfg = DownloadConfig(local_files_only=local_only)
    items: list[EvalPlusBenchmarkItem] = []
    for row in load_dataset("evalplus/humanevalplus", split="test", download_config=dl_cfg):
        items.append(
            EvalPlusBenchmarkItem(
                task_id=str(row["task_id"]),
                benchmark="humaneval_plus",
                prompt=str(row.get("prompt") or ""),
                canonical_solution=str(row.get("canonical_solution") or ""),
            )
        )
    for row in load_dataset("evalplus/mbppplus", split="test", download_config=dl_cfg):
        items.append(
            EvalPlusBenchmarkItem(
                task_id=str(row["task_id"]),
                benchmark="mbpp_plus",
                prompt=str(row.get("prompt") or ""),
                canonical_solution=str(row.get("canonical_solution") or row.get("code") or ""),
            )
        )
    return items


def _extract_sample_text(row: dict[str, Any]) -> tuple[str, str]:
    if "conversations" in row and isinstance(row["conversations"], list):
        parts = [str(m.get("value") or m.get("content") or "") for m in row["conversations"] if m.get("from") != "system"]
        sid = str(row.get("sample_id") or row.get("id") or "")
        return sid, "\n".join(parts)
    sid = str(row.get("slot_id") or row.get("id") or "")
    fields = [
        str(row.get("instruction") or ""),
        str(row.get("response") or ""),
        str(row.get("problem_statement") or ""),
        str(row.get("reference_response") or ""),
        str(row.get("reference_solution") or ""),
    ]
    return sid, "\n".join(f for f in fields if f)


def _longest_shared_run(sample_words: list[str], ref_words: list[str], ngram_n: int) -> tuple[int, str]:
    """Return (longest contiguous shared word run >= ngram_n, matched word slice) deterministically."""
    if len(sample_words) < ngram_n or len(ref_words) < ngram_n:
        return 0, ""
    ref_positions: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for j in range(len(ref_words) - ngram_n + 1):
        ref_positions[tuple(ref_words[j : j + ngram_n])].append(j)

    best_len = 0
    best_phrase = ""
    for i in range(len(sample_words) - ngram_n + 1):
        key = tuple(sample_words[i : i + ngram_n])
        if key not in ref_positions:
            continue
        for j in ref_positions[key]:
            # Skip non-maximal internal positions to avoid redundant scans
            if i > 0 and j > 0 and sample_words[i - 1] == ref_words[j - 1]:
                continue
            k = ngram_n
            while i + k < len(sample_words) and j + k < len(ref_words) and sample_words[i + k] == ref_words[j + k]:
                k += 1
            phrase = " ".join(sample_words[i : i + k])
            if k > best_len or (k == best_len and (not best_phrase or phrase < best_phrase)):
                best_len = k
                best_phrase = phrase
    return best_len, best_phrase


def _best_channel_match(
    sample_words: list[str],
    ngs: list[tuple[str, ...]],
    index: dict[tuple[str, ...], list[str]],
    ref_words_by_id: dict[str, list[str]],
    ngram_n: int,
) -> tuple[str | None, int, str]:
    """Deterministically find (task_id, max_shared_run, matched_ngram) preferring longest run then smallest task_id."""
    candidate_ids: set[str] = set()
    for ng in ngs:
        if ng in index:
            candidate_ids.update(index[ng])
    if not candidate_ids:
        return None, 0, ""

    best_tid: str | None = None
    best_run = 0
    best_phrase = ""
    for tid in sorted(candidate_ids):
        run_len, phrase = _longest_shared_run(sample_words, ref_words_by_id[tid], ngram_n)
        if run_len > best_run:
            best_run = run_len
            best_tid = tid
            best_phrase = phrase
    return best_tid, best_run, best_phrase


def audit_arm_10gram_contamination(
    arm_name: str,
    rows: list[dict[str, Any]],
    benchmarks: list[EvalPlusBenchmarkItem],
    ngram_n: int = 10,
    max_examples: int = 10,
) -> dict[str, Any]:
    """Audit a dataset against EvalPlus prompt AND canonical_solution n-grams (read-only & deterministic)."""
    sorted_benchmarks = sorted(benchmarks, key=lambda b: b.task_id)
    prompt_index: dict[tuple[str, ...], list[str]] = defaultdict(list)
    sol_index: dict[tuple[str, ...], list[str]] = defaultdict(list)
    prompt_words_by_id: dict[str, list[str]] = {}
    sol_words_by_id: dict[str, list[str]] = {}

    for bp in sorted_benchmarks:
        prompt_words_by_id[bp.task_id] = _tokenize_words(bp.prompt)
        sol_words_by_id[bp.task_id] = _tokenize_words(bp.canonical_solution)
        for ng in sorted(_word_ngrams(bp.prompt, ngram_n)):
            prompt_index[ng].append(bp.task_id)
        for ng in sorted(_word_ngrams(bp.canonical_solution, ngram_n)):
            sol_index[ng].append(bp.task_id)

    prompt_hits = 0
    solution_hits = 0
    any_hits = 0
    bucket_10_14 = 0
    bucket_15_24 = 0
    bucket_ge_25 = 0
    arm_max_run = 0
    hit_records: list[dict[str, Any]] = []

    for row in rows:
        sid, text = _extract_sample_text(row)
        sample_words = _tokenize_words(text)
        ngs = sorted(_word_ngrams(text, ngram_n))

        p_tid, p_run, p_phrase = _best_channel_match(sample_words, ngs, prompt_index, prompt_words_by_id, ngram_n)
        s_tid, s_run, s_phrase = _best_channel_match(sample_words, ngs, sol_index, sol_words_by_id, ngram_n)

        if p_tid is not None:
            prompt_hits += 1
        if s_tid is not None:
            solution_hits += 1
        if p_tid is not None or s_tid is not None:
            any_hits += 1
            sample_max_run = max(p_run, s_run)
            arm_max_run = max(arm_max_run, sample_max_run)
            if sample_max_run >= 25:
                bucket_ge_25 += 1
            elif sample_max_run >= 15:
                bucket_15_24 += 1
            else:
                bucket_10_14 += 1

            # Pick the phrase from whichever channel achieved sample_max_run (prompt tie-breaker)
            matched_ngram = p_phrase if p_run >= s_run else s_phrase
            hit_records.append(
                {
                    "sample_id": sid,
                    "origin": str(row.get("origin") or row.get("source") or ""),
                    "prompt_hit": p_tid or "",
                    "solution_hit": s_tid or "",
                    "max_shared_run": sample_max_run,
                    "matched_ngram": matched_ngram,
                }
            )

    hit_records.sort(key=lambda r: (-int(r["max_shared_run"]), r["sample_id"]))
    total = len(rows)
    return {
        "arm": arm_name,
        "total_rows": total,
        "prompt_10gram_hits": prompt_hits,
        "solution_10gram_hits": solution_hits,
        "any_10gram_hits": any_hits,
        "any_hit_rate": round(any_hits / max(total, 1), 4),
        "bucket_10_14": bucket_10_14,
        "bucket_15_24": bucket_15_24,
        "bucket_ge_25": bucket_ge_25,
        "max_shared_run": arm_max_run,
        "max_examples": max_examples,
        "examples": hit_records[:max_examples],
    }


def write_contamination_audit_report(
    report_path: Path,
    results: list[dict[str, Any]],
    benchmarks: list[EvalPlusBenchmarkItem] | None = None,
    ngram_n: int = 10,
    max_examples: int = 10,
) -> Path:
    if benchmarks is not None:
        counts = Counter(b.benchmark for b in benchmarks)
        bench_desc = " + ".join(f"`{name}` ({cnt})" for name, cnt in sorted(counts.items()))
    else:
        bench_desc = "EvalPlus 基准集合"

    lines = [
        "# Stage 3 各训练集与合成池 EvalPlus（题面 + 标准解）n-gram 重合只读审计报告\n",
        (
            f"> 审计基准：{bench_desc} 的 `prompt` 与 `canonical_solution`（`LiveCodeBench` Holdout 未纳入扫描以保持 0 触碰隔离）；"
            f"最小窗口 `{ngram_n}`-gram，并按最长连续重合词数 `max_shared_run` 分三档区分"
            f"「短模板碰撞（10–14）」与「真实题解重合（15–24 / ≥25）」（只读扫描，不修改训练文件）。\n"
        ),
        "| 数据集 / 实验臂 | 样本数 | 题面命中 | 标准解命中 | 总命中 (命中率) | 10–14 词 | 15–24 词 | ≥25 词 | 最长重合 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['arm']}` | {r['total_rows']} | {r['prompt_10gram_hits']} | "
            f"{r['solution_10gram_hits']} | {r['any_10gram_hits']} ({r['any_hit_rate']:.2%}) | "
            f"{r['bucket_10_14']} | {r['bucket_15_24']} | {r['bucket_ge_25']} | {r['max_shared_run']} |"
        )
    for r in results:
        examples = r.get("examples") or []
        if not examples:
            continue
        limit = int(r.get("max_examples", max_examples))
        lines.extend(["", f"## `{r['arm']}` 命中样例（最多展示前 {limit} 条，按最长连续重合词数降序）", ""])
        for ex in examples[:limit]:
            lines.append(
                f"- `{ex['sample_id']}` ({ex['origin'] or '—'}) | run=`{ex['max_shared_run']}` | "
                f"prompt=`{ex['prompt_hit'] or '—'}` | solution=`{ex['solution_hit'] or '—'}` | "
                f"ngram=`{ex['matched_ngram']}`"
            )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
