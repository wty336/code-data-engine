from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.curation.decontamination import _word_ngrams


@dataclass(frozen=True)
class EvalPlusBenchmarkItem:
    task_id: str
    benchmark: str
    prompt: str
    canonical_solution: str


def load_evalplus_full_benchmarks(local_only: bool = False) -> list[EvalPlusBenchmarkItem]:
    """Load HumanEval+ (164) and MBPP+ (378) prompts AND canonical solutions for full 10-gram audit."""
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


def audit_arm_10gram_contamination(
    arm_name: str,
    rows: list[dict[str, Any]],
    benchmarks: list[EvalPlusBenchmarkItem],
    ngram_n: int = 10,
) -> dict[str, Any]:
    """Audit an existing dataset against EvalPlus prompt AND canonical_solution 10-grams (read-only)."""
    prompt_index: dict[tuple[str, ...], str] = {}
    sol_index: dict[tuple[str, ...], str] = {}
    for bp in benchmarks:
        for ng in _word_ngrams(bp.prompt, ngram_n):
            prompt_index.setdefault(ng, bp.task_id)
        for ng in _word_ngrams(bp.canonical_solution, ngram_n):
            sol_index.setdefault(ng, bp.task_id)

    prompt_hits = 0
    solution_hits = 0
    any_hits = 0
    hit_examples: list[dict[str, str]] = []

    for row in rows:
        sid, text = _extract_sample_text(row)
        ngs = _word_ngrams(text, ngram_n)
        matched_prompt_id = next((prompt_index[ng] for ng in ngs if ng in prompt_index), None)
        matched_sol_id = next((sol_index[ng] for ng in ngs if ng in sol_index), None)

        if matched_prompt_id is not None:
            prompt_hits += 1
        if matched_sol_id is not None:
            solution_hits += 1
        if matched_prompt_id is not None or matched_sol_id is not None:
            any_hits += 1
            if len(hit_examples) < 10:
                hit_examples.append(
                    {
                        "sample_id": sid,
                        "origin": str(row.get("origin") or row.get("source") or ""),
                        "prompt_hit": matched_prompt_id or "",
                        "solution_hit": matched_sol_id or "",
                    }
                )

    total = len(rows)
    return {
        "arm": arm_name,
        "total_rows": total,
        "prompt_10gram_hits": prompt_hits,
        "solution_10gram_hits": solution_hits,
        "any_10gram_hits": any_hits,
        "any_hit_rate": round(any_hits / max(total, 1), 4),
        "examples": hit_examples,
    }


def write_contamination_audit_report(report_path: Path, results: list[dict[str, Any]], ngram_n: int = 10) -> Path:
    lines = [
        "# Stage 3 全臂 EvalPlus（题面 + 标准解）只读污染审计报告\n",
        (
            f"> 审计基准：`HumanEval+` (164) + `MBPP+` (378) 的 `prompt` 与 `canonical_solution`；"
            f"方法：{ngram_n}-gram 精确匹配（只读扫描，不修改训练文件）。\n"
        ),
        "| 数据集 / 实验臂 | 样本数 | 题面 10-gram 命中 | 标准解 10-gram 命中 | 合并去重总命中 | 命中率 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['arm']}` | {r['total_rows']} | {r['prompt_10gram_hits']} | "
            f"{r['solution_10gram_hits']} | {r['any_10gram_hits']} | {r['any_hit_rate']:.2%} |"
        )
    for r in results:
        examples = r.get("examples") or []
        if not examples:
            continue
        lines.extend(["", f"## `{r['arm']}` 命中样例（最多展示前 10 条）", ""])
        for ex in examples:
            lines.append(
                f"- `{ex['sample_id']}` ({ex['origin']}) -> prompt=`{ex['prompt_hit'] or '—'}`, "
                f"solution=`{ex['solution_hit'] or '—'}`"
            )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path
