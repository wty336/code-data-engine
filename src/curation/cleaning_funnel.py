from __future__ import annotations

import ast
import random
import re
from dataclasses import dataclass, field
from typing import Any

from src.common.schemas import CodeSample
from src.common.token_utils import TokenCounter

NON_PY_FENCE_RE = re.compile(
    r"```(javascript|js|jsx|typescript|ts|tsx|cpp|c\+\+|c#|csharp|cs|c|java|go|rust|sql|html|css|bash|sh|php|ruby|swift|kotlin|scala|perl|dart|matlab)\b",
    re.IGNORECASE,
)
PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
NON_PY_BARE_SIGNALS_RE = re.compile(
    r"(?:^\s*import\s+[^\n]+\s+from\s+['\"]|^\s*(?:using\s+System|namespace\s+\w+|public\s+class|private\s+\w+|function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=)|^\s*class\s+\w+[^{]*\{|console\.log\(|System\.out\.|Console\.WriteLine\()",
    re.MULTILINE,
)
REFUSAL_PATTERNS = (
    "as an ai",
    "as a language model",
    "i cannot fulfill",
    "i cannot write",
    "sorry, i can't",
    "作为一个ai",
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SECRET_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")


@dataclass
class CleaningConfig:
    min_prompt_tokens: int = 10
    min_response_tokens: int = 20
    max_total_tokens: int = 2048
    min_effective_code_lines: int = 3
    max_line_5gram_dup_ratio: float = 0.35
    audit_samples_per_rule: int = 10


@dataclass
class FunnelStepStat:
    rule_name: str
    input_count: int
    kept_count: int
    dropped_count: int
    drop_rate: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class CleaningResult:
    kept: list[CodeSample]
    python_dirty_pool: list[CodeSample]
    funnel_steps: list[FunnelStepStat]
    dropped_audit: list[dict[str, Any]]


def extract_python_code(response: str) -> str | None:
    if NON_PY_FENCE_RE.search(response) and not re.search(r"```(?:python|py)\b", response, re.IGNORECASE):
        return None
    explicit_py = re.findall(r"```(?:python|py)\s*\n(.*?)```", response, re.DOTALL | re.IGNORECASE)
    explicit_py = [m.strip() for m in explicit_py if m.strip()]
    if explicit_py:
        return max(explicit_py, key=len)
    matches = [m.strip() for m in PY_FENCE_RE.findall(response) if m.strip()]
    if matches:
        candidate = max(matches, key=len)
        return None if NON_PY_BARE_SIGNALS_RE.search(candidate) else candidate
    if re.search(r"^\s*(def |class |import |from )", response, re.MULTILINE) and not NON_PY_BARE_SIGNALS_RE.search(response):
        return response.strip()
    return None


def is_stub_code(code: str) -> bool:
    if "# todo" in code.lower() and effective_code_lines(code) <= 2:
        return True
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for fn in funcs:
        body = [
            stmt
            for stmt in fn.body
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
        ]
        if not body:
            return True
        if all(
            isinstance(st, ast.Pass)
            or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis)
            or (isinstance(st, ast.Raise) and "NotImplementedError" in ast.unparse(st))
            for st in body
        ):
            return True
    return False


def line_5gram_dup_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 6:
        return 0.0
    grams = [tuple(lines[i : i + 5]) for i in range(len(lines) - 4)]
    return 1.0 - (len(set(grams)) / len(grams))


def effective_code_lines(code: str) -> int:
    return sum(1 for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def redact_pii(text: str) -> tuple[str, int]:
    hits = 0
    for regex, repl in ((EMAIL_RE, "<EMAIL>"), (SECRET_RE, "<SECRET_KEY>"), (IPV4_RE, "<IP_ADDR>")):
        text, n = regex.subn(repl, text)
        hits += n
    return text, hits


def run_cleaning_funnel(
    samples: list[CodeSample],
    config: CleaningConfig,
    token_counter: TokenCounter,
    seed: int = 42,
) -> CleaningResult:
    rng = random.Random(seed)
    current = list(samples)
    steps: list[FunnelStepStat] = []
    audit: list[dict[str, Any]] = []

    def _record(
        rule_name: str,
        kept: list[CodeSample],
        dropped: list[CodeSample],
        extra: dict[str, Any] | None = None,
    ) -> list[CodeSample]:
        n_in = len(kept) + len(dropped)
        n_drop = len(dropped)
        steps.append(FunnelStepStat(rule_name, n_in, len(kept), n_drop, (n_drop / n_in) if n_in else 0.0, extra or {}))
        if dropped:
            for s in rng.sample(dropped, min(config.audit_samples_per_rule, len(dropped))):
                audit.append(
                    {
                        "rule_name": rule_name,
                        "id": s.id,
                        "source": s.source,
                        "instruction_preview": s.instruction[:200],
                        "response_preview": s.response[:300],
                    }
                )
        return kept

    kept, dropped = [], []
    for s in current:
        code = extract_python_code(s.response)
        if code:
            s.extracted_code = code
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("1_python_code_extraction", kept, dropped)
    # Deep-copy snapshot right after Step 1 so Exp 1 / Exp 1' dirty Python baselines are untouched by downstream PII redaction
    python_dirty_pool = [s.model_copy(deep=True) for s in current]

    kept, dropped = [], []
    for s in current:
        try:
            ast.parse(s.extracted_code)
            s.meta["ast_valid"] = True
            kept.append(s)
        except SyntaxError:
            s.meta["ast_valid"] = False
            dropped.append(s)
    current = _record("2_ast_syntax_valid", kept, dropped)

    kept, dropped = [], []
    for s in current:
        if any(p in s.response.lower() for p in REFUSAL_PATTERNS) or is_stub_code(s.extracted_code):
            dropped.append(s)
        else:
            kept.append(s)
    current = _record("3_stub_and_refusal_filter", kept, dropped)

    kept, dropped = [], []
    for s in current:
        s.prompt_tokens = token_counter.count(s.instruction)
        s.response_tokens = token_counter.count(s.response)
        if (
            s.prompt_tokens >= config.min_prompt_tokens
            and s.response_tokens >= config.min_response_tokens
            and (s.prompt_tokens + s.response_tokens) <= config.max_total_tokens
        ):
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("4_qwen_token_length_filter", kept, dropped)

    kept, dropped = [], []
    for s in current:
        if (
            effective_code_lines(s.extracted_code) >= config.min_effective_code_lines
            and line_5gram_dup_ratio(s.response) <= config.max_line_5gram_dup_ratio
        ):
            kept.append(s)
        else:
            dropped.append(s)
    current = _record("5_completeness_and_repetition_filter", kept, dropped)

    total_hits, redacted_cnt = 0, 0
    for s in current:
        s.response, h1 = redact_pii(s.response)
        s.extracted_code, h2 = redact_pii(s.extracted_code)
        s.instruction, h3 = redact_pii(s.instruction)
        if (h := h1 + h2 + h3) > 0:
            s.meta["pii_redacted_hits"] = h
            total_hits += h
            redacted_cnt += 1
    current = _record(
        "6_pii_and_secret_redaction",
        current,
        [],
        extra={"redacted_samples": redacted_cnt, "total_pii_hits": total_hits},
    )
    return CleaningResult(kept=current, python_dirty_pool=python_dirty_pool, funnel_steps=steps, dropped_audit=audit)
