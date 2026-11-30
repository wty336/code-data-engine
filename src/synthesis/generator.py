from __future__ import annotations

import ast
import json
import re
from typing import Any

from src.curation.cleaning_funnel import extract_python_code
from src.synthesis.taxonomy_planner import SynthesisSlot

PROBLEM_TEST_SYSTEM_PROMPT = (
    "You are an expert Python algorithmic and software engineering problem author for verifiable LLM training. "
    "Design a self-contained, deterministic Python function specification and a thorough unit test suite. "
    "The problem MUST be solvable using only Python 3.10 standard library (no network, no filesystem writes, no randomness). "
    "For input validation tasks, specify deterministic return values (e.g. None, False, empty collection, or error tuple) instead of raising exceptions. "
    "In unit_tests, write ONLY standalone top-level `assert <entry_point>(...) ...` statements: "
    "do NOT use pytest, unittest, try/except blocks, or helper intermediate variables. "
    "Return ONLY valid JSON with exact keys: "
    '{"problem_statement": "<clear specification with exact signature, input/output types, edge cases>", '
    '"entry_point": "<valid_python_function_name>", '
    '"unit_tests": "<at least 6 standalone Python assert statements calling entry_point directly on normal, boundary, empty, and tricky cases>"}.'
)

BLIND_SOLUTION_SYSTEM_PROMPT = (
    "You are a senior Python engineer writing clean, efficient, self-contained reference solutions. "
    "Implement the exact requested function using only Python 3.10 standard library. "
    "Respond with a concise 1-3 sentence approach explanation followed by a single ```python ... ``` code block. "
    "Do NOT include example prints, main blocks, or top-level self-test assert statements inside the code block."
)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def build_problem_test_prompt(slot: SynthesisSlot) -> str:
    if slot.mode == "naive_baseline":
        return (
            f"Create one original {slot.difficulty}-difficulty Python programming problem with a clear function signature "
            "and at least 6 standalone deterministic `assert <entry_point>(...)` unit tests (no pytest, no try/except, no helper variables). "
            "Output ONLY the required JSON object."
        )
    mix_clause = f"\n- Cross-branch engineering twist: `{slot.mix_tag}`" if slot.mix_tag else ""
    domain_clause = (
        f"\n- Application domain scenario: `{slot.domain_context}` (frame the problem naturally in this domain with realistic entities/inputs)"
        if slot.domain_context
        else ""
    )
    return (
        f"Synthesize one original, self-contained Python coding task:\n"
        f"- Taxonomy topic: `{slot.taxonomy_path}`{domain_clause}{mix_clause}\n"
        f"- Target difficulty: `{slot.difficulty}`\n"
        f"- Requirements:\n"
        f"  1. Specify the exact function name (`entry_point`), typed parameters, return type, and deterministic edge-case return contract.\n"
        f"  2. Write 6 to 10 standalone `assert <entry_point>(...) ...` statements in `unit_tests` (no pytest, no try/except, no intermediate variables, no I/O).\n"
        f"  3. Ensure every expected output in `unit_tests` is 100% mathematically verified against `problem_statement`.\n"
        f"Output ONLY the required JSON object."
    )


def build_blind_solution_prompt(problem_statement: str, entry_point: str) -> str:
    """Build Call 2 prompt strictly without unit_tests to eliminate consistent hallucination."""
    return (
        f"Solve the following Python problem by implementing `{entry_point}`.\n\n"
        f"Problem:\n{problem_statement}\n\n"
        f"Provide a brief explanation followed by one ```python``` code block defining `{entry_point}`."
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    if not raw_text:
        return None
    candidates: list[str] = []
    fenced = JSON_FENCE_RE.findall(raw_text)
    candidates.extend(fenced)
    m = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if m:
        candidates.append(m.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_problem_and_tests(raw_text: str | None) -> dict[str, str] | None:
    if not raw_text:
        return None
    obj = _extract_json_object(raw_text)
    if obj is None:
        return None
    stmt = str(obj.get("problem_statement") or "").strip()
    ep = str(obj.get("entry_point") or "").strip()
    tests = str(obj.get("unit_tests") or "").strip()
    if not stmt or not ep or not tests or not IDENT_RE.match(ep):
        return None
    return {"problem_statement": stmt, "entry_point": ep, "unit_tests": tests}


def strip_trailing_asserts(code: str) -> str:
    """Remove ONLY top-level assert statements while preserving indented asserts inside function bodies."""
    lines = code.splitlines()
    try:
        tree = ast.parse(code)
    except SyntaxError:
        kept = [ln for ln in lines if not re.match(r"^assert\b", ln)]
        return "\n".join(kept).strip()

    drop_line_nos: set[int] = set()
    for node in tree.body:
        if isinstance(node, ast.Assert):
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            drop_line_nos.update(range(node.lineno, end_ln + 1))

    kept = [ln for idx, ln in enumerate(lines, start=1) if idx not in drop_line_nos]
    return "\n".join(kept).strip()


def parse_blind_solution_response(raw_text: str | None) -> dict[str, str] | None:
    if not raw_text or not raw_text.strip():
        return None
    code = extract_python_code(raw_text)
    if not code:
        return None
    cleaned_code = strip_trailing_asserts(code)
    if not cleaned_code:
        return None
    return {"reference_response": raw_text.strip(), "reference_solution": cleaned_code}
