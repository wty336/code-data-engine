"""Stage 1 六级清洗漏斗（设计规范 §3.3 R1–R6）。

漏斗顺序即规范顺序，**顺序不可调整**：便宜的规则先跑，昂贵的语法解析只在活下来的
文档上跑；脱敏（R6）最后执行，因为它会改写 `content` 并改变指纹。

======  ==========================================  ==================
级别    规则                                        动作
======  ==========================================  ==================
R1      路径与许可证                                淘汰
R2      分语言行长与形态                            淘汰
R3      编码健康度                                  淘汰
R4      Tree-sitter 语法校验                        淘汰
R5      精确重复与 5-gram 重复度                    淘汰
R6      密钥 / PII                                  保留 + 脱敏
======  ==========================================  ==================

三条设计约束
------------
1. **R6 只脱敏不淘汰**。命中密钥/PII 的文档仍是有价值的训练数据，整条删掉既丢数据
   又偏离设计。`decision` 因此有第三种取值 `keep_redacted`。
2. **精确去重（`exact_duplicate`）默认关闭**。它与处理顺序强耦合：一旦 Stage 1 支持
   续跑（跳过已完成分片），进程内的去重表就看不到被跳过的分片，同一份内容会在两次
   运行里得到不同判决，输出不再可复现。规范把 L1 全局精确去重放在 **Stage 2 的
   PySpark**，这里只在单进程冒烟与单测中通过 `gate` 显式开启。
3. **脱敏必须走 `CodeFileRecord.with_content`**，否则 `size_bytes` / `content_sha256`
   与内容脱节，L1 去重会静默失效（见 M1 完成记录 §9）。

误杀审计
--------
每条规则挂一个 :class:`ExclusionSink` 蓄水池采样器，按规则各留固定条数。采样用固定
种子，因此「同一份输入 → 同一份审计清单」，报告里的人工误杀率可复现。采样保存的
摘录**先过一遍脱敏正则**，避免审计清单本身成为密钥泄露渠道。
"""

from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.scale.schemas import CodeFileRecord, hash_content
from src.scale.tree_sitter_utils import (
    AstMetrics,
    analyze_source,
    tree_sitter_available,
)

# --------------------------------------------------------------------------- #
# 级别与规则
# --------------------------------------------------------------------------- #
LEVEL_R1 = "R1"
LEVEL_R2 = "R2"
LEVEL_R3 = "R3"
LEVEL_R4 = "R4"
LEVEL_R5 = "R5"
LEVEL_R6 = "R6"

ALL_LEVELS: tuple[str, ...] = (
    LEVEL_R1,
    LEVEL_R2,
    LEVEL_R3,
    LEVEL_R4,
    LEVEL_R5,
    LEVEL_R6,
)

#: 规则 → 所属级别。与 M0 fixture 的标签词表一一对应。
RULE_LEVELS: dict[str, str] = {
    # R1 路径与许可证
    "generated_marker": LEVEL_R1,
    "vendor_path": LEVEL_R1,
    "license_not_whitelisted": LEVEL_R1,
    # R2 分语言行长与形态
    "minified_single_line": LEVEL_R2,
    "max_line_len": LEVEL_R2,
    "avg_line_len": LEVEL_R2,
    "alpha_frac": LEVEL_R2,
    "py_stub_only": LEVEL_R2,
    "py_too_short": LEVEL_R2,
    "py_no_effective_code": LEVEL_R2,
    "py_data_dump": LEVEL_R2,
    "cpp_macro_only": LEVEL_R2,
    "cpp_copyright_only": LEVEL_R2,
    # R3 编码健康度
    "size_too_small": LEVEL_R3,
    "invalid_utf8": LEVEL_R3,
    "base64_heavy": LEVEL_R3,
    "hex_dump_heavy": LEVEL_R3,
    # R4 语法
    "tree_sitter_error_ratio": LEVEL_R4,
    # R5 重复度
    "exact_duplicate": LEVEL_R5,
    "dup_5gram_ratio": LEVEL_R5,
    # R6 密钥与 PII（不淘汰）
    "redact_email": LEVEL_R6,
    "redact_ipv4": LEVEL_R6,
    "redact_aws_key": LEVEL_R6,
    "redact_github_token": LEVEL_R6,
    "redact_openai_key": LEVEL_R6,
    "redact_private_key": LEVEL_R6,
    "redact_jwt": LEVEL_R6,
    "redact_webhook_url": LEVEL_R6,
}

DECISION_KEEP = "keep"
DECISION_KEEP_REDACTED = "keep_redacted"
DECISION_DROP = "drop"

# --------------------------------------------------------------------------- #
# 许可证
# --------------------------------------------------------------------------- #
#: 允许的宽松协议（SPDX 写法，小写）。GPL/AGPL/MPL/EPL 等 copyleft 一律不放行。
PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "mit",
        "mit-0",
        "apache-2.0",
        "bsd-2-clause",
        "bsd-3-clause",
        "bsd-3-clause-clear",
        "isc",
        "zlib",
        "unlicense",
        "0bsd",
        "cc0-1.0",
        "python-2.0",
        "postgresql",
        "wtfpl",
        "ncsa",
    }
)

#: 明确禁止的 copyleft 协议（用于报告，不参与判定）。
COPYLEFT_LICENSES: frozenset[str] = frozenset(
    {
        "gpl-2.0",
        "gpl-3.0",
        "gpl-2.0-only",
        "gpl-3.0-only",
        "gpl-2.0-or-later",
        "gpl-3.0-or-later",
        "agpl-3.0",
        "agpl-3.0-only",
        "agpl-3.0-or-later",
        "lgpl-2.1",
        "lgpl-3.0",
        "mpl-2.0",
        "epl-2.0",
        "eupl-1.2",
        "osl-3.0",
    }
)

#: 协议字段为空时的处置策略。
LICENSE_MISSING_ALLOW = "allow"
LICENSE_MISSING_DROP = "drop"


# --------------------------------------------------------------------------- #
# 阈值
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LanguageThresholds:
    """一种语言的规则阈值。

    D4 要求「Python 深做、JS/C++ 浅做」，因此阈值按语言分级：JS 代码普遍单行较长
    （链式调用、内联对象），行长上限比 C++ 更紧；C++ 的模板代码常有超长声明，
    因此放宽。
    """

    max_line_len: int = 1_000
    max_avg_line_len: float = 120.0
    min_alpha_frac: float = 0.25
    min_size_bytes: int = 100
    max_size_bytes: int = 500_000
    max_base64_frac: float = 0.30
    max_hex_dump_frac: float = 0.30
    #: 5-gram 重复度上限。原值 0.35 在真实语料上误杀 42.5%（多为测试文件 / 骨架代码），
    #: 2026-12-03 按 40 条定向审计把阈值校准到 0.55：误杀率降至 0%，
    #: 仍能拦住最极端的模板膨胀（>0.55 的样本占 20%）。
    max_dup_5gram_ratio: float = 0.55
    max_error_node_ratio: float = 0.05
    max_error_byte_ratio: float = 0.05
    #: 少于这么多「有效行」判为过短（仅 Python 使用）。
    min_effective_lines: int = 3
    #: 只含注释/文档字符串时判为无有效代码（仅 Python 使用）。
    max_comment_frac_for_copyright: float = 0.60


PYTHON_THRESHOLDS = LanguageThresholds(
    max_line_len=1_200,
    max_avg_line_len=120.0,
    min_alpha_frac=0.25,
    # Python 的 Stub / 超短脚本是重灾区，判定更紧。
    min_size_bytes=100,
    max_size_bytes=500_000,
    min_effective_lines=3,
)

JAVASCRIPT_THRESHOLDS = LanguageThresholds(
    # JS 压缩产物最多，行长上限最紧（规范 §3.3：「JS 严 max_line_len≤1000」）。
    max_line_len=1_000,
    max_avg_line_len=100.0,
    min_alpha_frac=0.25,
    min_size_bytes=100,
    max_size_bytes=500_000,
)

CPP_THRESHOLDS = LanguageThresholds(
    # C++ 模板与常量表常有超长声明，放宽到 1,500（规范 §3.3）。
    max_line_len=1_500,
    max_avg_line_len=160.0,
    min_alpha_frac=0.25,
    min_size_bytes=100,
    max_size_bytes=500_000,
)

DEFAULT_THRESHOLDS: dict[str, LanguageThresholds] = {
    "python": PYTHON_THRESHOLDS,
    "javascript": JAVASCRIPT_THRESHOLDS,
    "cpp": CPP_THRESHOLDS,
}


@dataclass
class CleanerConfig:
    """清洗器配置。默认值即生产取值。"""

    thresholds: dict[str, LanguageThresholds] = field(
        default_factory=lambda: dict(DEFAULT_THRESHOLDS)
    )
    permissive_licenses: frozenset[str] = PERMISSIVE_LICENSES
    license_missing_policy: str = LICENSE_MISSING_ALLOW
    #: 是否启用 tree-sitter 语法校验。缺依赖时自动降级为 False。
    enable_syntax_check: bool = True
    #: R4 是否**淘汰**超阈文档。默认 **False（只记录不淘汰）**。
    #:
    #: 依据：2026-12-03 的 40 条定向审计里，R4 的误杀率是 **75%**（95% CI 60–86%），
    #: 且阈值扫描显示"ratio 越高 → 误杀率越高"（0.05 → 74%，0.90 → 92%），
    #: 说明该指标在真实语料上测的是"语法是否冷门"而非"代码是否损坏"。
    #: 因此把它降级为**质量特征**（仍写进 `ast_metrics_json`，供 Stage 3B 分类器使用），
    #: 不再据此丢弃文档。真正损坏的内容由 R2/R3 的字符健康度规则拦截。
    syntax_reject: bool = False
    #: 是否启用精确去重。默认关闭，原因见模块文档第 2 条。
    enable_exact_dedup: bool = False
    #: 5-gram 重复度判定的 shingle 宽度。
    dup_ngram: int = 5
    #: 审计摘录的最大字符数。
    excerpt_chars: int = 240

    def thresholds_for(self, lang: str) -> LanguageThresholds:
        """Return the thresholds for ``lang``, falling back to the JS defaults."""
        return self.thresholds.get(lang, JAVASCRIPT_THRESHOLDS)


#: 生产默认配置。
DEFAULT_CONFIG = CleanerConfig()


# --------------------------------------------------------------------------- #
# 正则：生成标记、vendor 路径、代码垃圾
# --------------------------------------------------------------------------- #
_GENERATED_MARKERS = re.compile(
    r"(?:"
    r"generated by|"
    r"auto-?generated|"
    r"autogenerated|"
    r"@generated|"
    r"do not edit|"
    r"code generated by|"
    r"this file is generated|"
    r"machine[- ]generated"
    r")",
    re.IGNORECASE,
)

#: 只在文档开头这么多个字符里找生成标记，避免正文里的「do not edit」误伤。
GENERATED_MARKER_WINDOW = 2_000

_VENDORED_SEGMENTS = (
    "node_modules/",
    "bower_components/",
    "dist/",
    "build/",
    "vendor/",
    "vendors/",
    "third_party/",
    "third-party/",
    "thirdparty/",
    "external/",
    "extern/",
    "deps/",
    ".min.",
    "-min.",
    ".bundle.",
    ".umd.",
    "site-packages/",
)

#: 归属「生成产物」的后缀，即使路径不在 vendor 段内也应淘汰。
_GENERATED_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".bundle.js",
    ".chunk.js",
    "_pb2.py",
    "_pb2_grpc.py",
    ".pb.cc",
    ".pb.h",
    ".pb.go",
    ".g.dart",
    ".designer.cs",
)

_BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")

#: 一段长字母数字串只有在含 `+` / `/` / `=` 时才认定为 base64。
#: 这条限制是为了排除 64 位十六进制摘要（SHA-256 全是 `[0-9a-f]`，不该被判成图片数据）
#: 与普通长标识符 —— 它们同样满足长度门槛，但不是二进制 blob。
_BASE64_MARKERS = frozenset("+/=")

_HEX_DUMP_LINE = re.compile(
    r"^[^\n]*?\b[0-9a-fA-F]{8}\s+(?:[0-9a-fA-F]{2}\s+){8,}",
    re.MULTILINE,
)

_LOG_LINE = re.compile(
    r"^\s*(?:"
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|"
    r"\[\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}\]|"
    r"\d{2}:\d{2}:\d{2}[.,]\d{3}"
    r")"
)

_CPP_MACRO_LINE = re.compile(
    r"^\s*#\s*(?:define|include|ifndef|ifdef|endif|pragma|undef|if|else|elif)\b"
)

_PY_COMMENT = re.compile(r"#[^\n]*")
_C_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)


# --------------------------------------------------------------------------- #
# 正则：密钥与 PII（R6）
# --------------------------------------------------------------------------- #
_REDACTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "redact_private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----.*?"
            r"-----END (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----",
            re.DOTALL,
        ),
    ),
    ("redact_aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "redact_aws_key",
        re.compile(
            r"(?i)aws_secret_access_key\s*[=:]\s*[\"']?([A-Za-z0-9/+=]{40})[\"']?"
        ),
    ),
    ("redact_github_token", re.compile(r"\bgh[pousr]_[0-9A-Za-z]{36,255}\b")),
    ("redact_openai_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    (
        "redact_webhook_url",
        re.compile(r"https://hooks\.slack\.com/services/[A-Za-z0-9/]{10,}"),
    ),
    (
        "redact_jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b"),
    ),
    ("redact_email", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("redact_ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
)

_REDACTION_TOKEN = "[REDACTED:{kind}]"


def redact_text(text: str) -> tuple[str, list[str]]:
    """Replace every secret/PII span, returning ``(redacted, sorted_rule_ids)``.

    Rules are applied in a fixed order (private key first, because it can span lines
    and would otherwise be partially eaten by the token patterns).
    """
    fired: set[str] = set()
    result = text
    for rule, pattern in _REDACTIONS:
        kind = rule.removeprefix("redact_")
        result, count = pattern.subn(_REDACTION_TOKEN.format(kind=kind), result)
        if count:
            fired.add(rule)
    return result, sorted(fired)


def mask_for_audit(text: str, limit: int = 240) -> str:
    """Return a short, **redacted** excerpt safe to store in the audit file."""
    excerpt = text[:limit]
    redacted, _ = redact_text(excerpt)
    return redacted


# --------------------------------------------------------------------------- #
# 文本统计工具
# --------------------------------------------------------------------------- #
def line_lengths(text: str) -> list[int]:
    """Return the character length of every line (newline excluded)."""
    return [len(line) for line in text.split("\n")]


def alpha_fraction(text: str) -> float:
    """Return the fraction of characters that are alphabetic (0.0 when empty)."""
    if not text:
        return 0.0
    alpha = sum(1 for char in text if char.isalpha())
    return alpha / len(text)


def comment_ratio(text: str, lang: str) -> float:
    """Return comment bytes over total bytes using a language-appropriate regex.

    Deliberately regex based rather than tree-sitter based: R2 runs on every document
    and must stay cheap, while tree-sitter only runs at R4 on survivors.
    """
    if not text:
        return 0.0
    pattern = _PY_COMMENT if lang == "python" else _C_COMMENT
    comment_bytes = sum(match.end() - match.start() for match in pattern.finditer(text))
    return min(comment_bytes / len(text), 1.0)


def base64_fraction(text: str) -> float:
    """Return the fraction of characters inside long base64-like runs.

    A run must also contain at least one of ``+ / =`` — without that guard a 64
    character hex digest (a SHA-256, extremely common in code) would be counted as
    an embedded image and the file wrongly dropped.
    """
    if not text:
        return 0.0
    total = 0
    for match in _BASE64_RUN.finditer(text):
        run = match.group(0)
        if _BASE64_MARKERS.intersection(run):
            total += match.end() - match.start()
    return min(total / len(text), 1.0)


def hex_dump_fraction(text: str) -> float:
    """Return the fraction of bytes on hex-dump shaped lines."""
    if not text:
        return 0.0
    total = sum(match.end() - match.start() for match in _HEX_DUMP_LINE.finditer(text))
    return min(total / len(text), 1.0)


def log_line_fraction(text: str) -> float:
    """Return the fraction of non-blank lines that look like application log lines."""
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines:
        return 0.0
    return sum(1 for line in lines if _LOG_LINE.match(line)) / len(lines)


def dup_ngram_ratio(text: str, n: int = 5) -> float:
    """Return ``1 - unique_ngrams / total_ngrams`` over whitespace-normalised lines.

    Measures *template bloat*: a file where forty consecutive lines are identical
    scores near 1.0, while ordinary code scores near 0. Files with fewer than ``n``
    non-blank lines fall back to a duplicate-line ratio so short files are still
    covered.
    """
    lines = [line.strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    if len(lines) < 2:
        return 0.0
    if len(lines) < n:
        total = len(lines)
        return 1.0 - (len(set(lines)) / total)
    shingles = [tuple(lines[index : index + n]) for index in range(len(lines) - n + 1)]
    if not shingles:
        return 0.0
    return 1.0 - (len(set(shingles)) / len(shingles))


def _is_docstring_statement(stmt: ast.stmt) -> bool:
    """Return True when ``stmt`` is a bare string literal (a docstring)."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _functions_are_all_stubs(functions: list[ast.AST]) -> bool:
    """Return True when every given function body is pass / ... / NotImplementedError."""
    if not functions:
        return False
    for function in functions:
        body = list(getattr(function, "body", []))
        if body and _is_docstring_statement(body[0]):
            body = body[1:]  # 跳过 docstring
        if len(body) != 1:
            return False
        statement = body[0]
        if isinstance(statement, ast.Pass):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            if statement.value.value is Ellipsis:
                continue
            return False
        if isinstance(statement, ast.Raise):
            exc = statement.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            if isinstance(exc, ast.Name) and exc.id == "NotImplementedError":
                continue
            return False
        return False
    return True


def python_structure(text: str) -> tuple[int, bool]:
    """Return ``(effective_lines, functions_are_all_stubs)`` from a **single** ``ast.parse``.

    R2 需要同时知道"有多少有效行"和"是不是纯 stub 模块"，二者都要遍历 AST。
    分开调用就会解析两遍 —— 在 5 万条文档上是可测的开销，因此合并到这里。
    源码无法解析时退化为按行启发式，并认为"不是 stub"（交由 R4 处理语法问题）。
    """
    lines = text.split("\n")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        effective = sum(
            1 for line in lines if line.strip() and not line.strip().startswith("#")
        )
        return effective, False

    docstring_lines: set[int] = set()
    functions: list[ast.AST] = []
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            body = getattr(node, "body", [])
            if body and _is_docstring_statement(body[0]):
                first = body[0]
                start_line = first.lineno - 1
                end_line = (first.end_lineno or first.lineno) - 1
                docstring_lines.update(range(start_line, end_line + 1))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node)

    effective = 0
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        if index in docstring_lines:
            continue
        if line.strip().startswith("#"):
            continue
        effective += 1
    return effective, _functions_are_all_stubs(functions)


def effective_python_lines(text: str) -> int:
    """Return the number of lines holding executable Python (not blanks/comments/docstrings)."""
    return python_structure(text)[0]


def python_functions_are_stubs(text: str) -> bool:
    """Return True when every function body is ``pass`` / ``...`` / ``NotImplementedError``."""
    return python_structure(text)[1]


def cpp_macro_only(text: str) -> bool:
    """Return True when the file is essentially preprocessor directives only."""
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) < 3 or len(lines) > 200:
        return False
    macro_lines = sum(1 for line in lines if _CPP_MACRO_LINE.match(line))
    return macro_lines / len(lines) >= 0.80


# --------------------------------------------------------------------------- #
# 误杀审计采样
# --------------------------------------------------------------------------- #
class ExclusionSink:
    """Per-rule reservoir sampling of excluded documents for manual audit.

    Deterministic: the same input order and seed always yield the same samples, so the
    reported false-positive rate is reproducible. Excerpts are redacted before storage.
    """

    def __init__(self, per_rule: int = 20, seed: int = 42, excerpt_chars: int = 240):
        if per_rule < 0:
            raise ValueError(f"per_rule must be non-negative, got {per_rule}")
        self.per_rule = per_rule
        self.excerpt_chars = excerpt_chars
        self._rng = random.Random(seed)
        self._seen: Counter = Counter()
        self._samples: dict[str, list[dict[str, Any]]] = {}

    def record(
        self,
        rule: str,
        *,
        doc_id: str,
        lang: str,
        repo_path: str,
        content: str,
        detail: str = "",
    ) -> None:
        """Offer one excluded document to the reservoir for ``rule``."""
        if self.per_rule == 0:
            return
        self._seen[rule] += 1
        bucket = self._samples.setdefault(rule, [])
        entry = {
            "doc_id": doc_id,
            "lang": lang,
            "repo_path": repo_path,
            "detail": detail,
            "excerpt": mask_for_audit(content, self.excerpt_chars),
        }
        if len(bucket) < self.per_rule:
            bucket.append(entry)
            return
        index = self._rng.randint(0, self._seen[rule] - 1)
        if index < self.per_rule:
            bucket[index] = entry

    def counts(self) -> dict[str, int]:
        """Return how many documents were excluded per rule."""
        return dict(self._seen)

    def samples(self) -> dict[str, list[dict[str, Any]]]:
        """Return the sampled audit entries per rule."""
        return {rule: list(items) for rule, items in self._samples.items()}

    def write_jsonl(self, path: Path) -> int:
        """Write the sampled entries as JSON Lines, returning the count."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for rule in sorted(self._samples):
                level = RULE_LEVELS.get(rule, "")
                for entry in self._samples[rule]:
                    payload = {"rule": rule, "level": level, **entry}
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    written += 1
        return written


# --------------------------------------------------------------------------- #
# 精确去重闸门
# --------------------------------------------------------------------------- #
class DuplicateGate(Protocol):
    """Decides whether a content fingerprint was already accepted."""

    def is_duplicate(self, fingerprint: str) -> bool:
        """Return True when ``fingerprint`` was seen before; otherwise register it."""
        ...


class InMemoryDuplicateGate:
    """A set-backed gate for single-process smoke runs and unit tests.

    Not used in production: global exact dedup belongs to Stage 2's Spark job, because
    a process-local set cannot survive resume and would make output order dependent.
    """

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_duplicate(self, fingerprint: str) -> bool:
        """Return True when ``fingerprint`` was seen before; otherwise register it."""
        if fingerprint in self._seen:
            return True
        self._seen.add(fingerprint)
        return False

    def __len__(self) -> int:
        return len(self._seen)


# --------------------------------------------------------------------------- #
# 清洗结果
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CleanResult:
    """Outcome of cleaning one document."""

    doc_id: str
    lang: str
    decision: str
    rules: tuple[str, ...] = ()
    level: str | None = None
    record: CodeFileRecord | None = None
    metrics: AstMetrics | None = None
    detail: str = ""
    #: 命中的"只记录不淘汰"标记（如 `tree_sitter_error_ratio`），供漏斗表单独统计。
    flags: tuple[str, ...] = ()

    @property
    def kept(self) -> bool:
        """True when the document survives (with or without redaction)."""
        return self.decision != DECISION_DROP

    @property
    def redacted(self) -> bool:
        """True when PII / secrets were removed."""
        return self.decision == DECISION_KEEP_REDACTED

    def rule_string(self) -> str:
        """Return the fired rules joined for reporting."""
        return ",".join(self.rules)


def _drop(
    record: CodeFileRecord, rule: str, *, detail: str = ""
) -> CleanResult:
    """Build a drop result for ``rule`` (level is derived from the rule table)."""
    return CleanResult(
        doc_id=record.doc_id,
        lang=record.lang,
        decision=DECISION_DROP,
        rules=(rule,),
        level=RULE_LEVELS.get(rule),
        detail=detail,
    )


# --------------------------------------------------------------------------- #
# 各级过滤器
# --------------------------------------------------------------------------- #
def check_path_and_license(
    record: CodeFileRecord, config: CleanerConfig
) -> CleanResult | None:
    """R1: reject generated code, vendored paths and non-permissive licences."""
    repo_path = record.repo_path or ""
    lowered = repo_path.lower().replace("\\", "/")
    if any(segment in lowered for segment in _VENDORED_SEGMENTS):
        return _drop(record, "vendor_path", detail=f"repo_path={repo_path}")
    if any(lowered.endswith(suffix) for suffix in _GENERATED_SUFFIXES):
        return _drop(record, "generated_marker", detail=f"suffix={repo_path}")

    head = record.content[:GENERATED_MARKER_WINDOW]
    match = _GENERATED_MARKERS.search(head)
    if match:
        return _drop(record, "generated_marker", detail=f"marker={match.group(0)!r}")

    licence = (record.license or "").strip().lower()
    if not licence:
        if config.license_missing_policy == LICENSE_MISSING_DROP:
            return _drop(record, "license_not_whitelisted", detail="license 缺失")
        return None
    if licence not in config.permissive_licenses:
        return _drop(record, "license_not_whitelisted", detail=f"license={licence}")
    return None


def check_line_shape(
    record: CodeFileRecord, config: CleanerConfig
) -> CleanResult | None:
    """R2: reject per-language line-shape pathologies."""
    lang = record.lang
    thresholds = config.thresholds_for(lang)
    text = record.content
    lengths = line_lengths(text)
    non_blank = [length for length in lengths if length > 0]

    if non_blank:
        longest = max(non_blank)
        if longest > thresholds.max_line_len:
            if len(non_blank) <= 3:
                return _drop(
                    record, "minified_single_line", detail=f"max_line_len={longest}"
                )
            return _drop(record, "max_line_len", detail=f"max_line_len={longest}")
        average = sum(non_blank) / len(non_blank)
        if average > thresholds.max_avg_line_len:
            return _drop(record, "avg_line_len", detail=f"avg_line_len={average:.1f}")

    if alpha_fraction(text) < thresholds.min_alpha_frac:
        return _drop(
            record, "alpha_frac", detail=f"alpha={alpha_fraction(text):.3f}"
        )

    if lang == "python":
        # 有效行数与 stub 判定共用同一次 ast.parse（两个独立函数会各解析一遍）
        effective, is_stub = python_structure(text)
        if is_stub:
            return _drop(record, "py_stub_only")
        if effective == 0:
            return _drop(record, "py_no_effective_code")
        if effective < thresholds.min_effective_lines:
            return _drop(record, "py_too_short", detail=f"effective_lines={effective}")
        if log_line_fraction(text) > 0.50:
            return _drop(record, "py_data_dump")

    if lang == "cpp":
        if cpp_macro_only(text):
            return _drop(record, "cpp_macro_only")
        ratio = comment_ratio(text, lang)
        if (
            ratio >= thresholds.max_comment_frac_for_copyright
            and effective_code_lines(text) <= 10
        ):
            return _drop(record, "cpp_copyright_only", detail=f"comment_ratio={ratio:.2f}")
    return None


def effective_code_lines(text: str) -> int:
    """Return the number of non-blank, non-comment lines (regex level, dependency free)."""
    count = 0
    for line in _C_COMMENT.sub("", text).split("\n"):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            count += 1
    return count


def check_size_bounds(
    record: CodeFileRecord, config: CleanerConfig
) -> CleanResult | None:
    """R3 (executed first): reject documents outside the usable byte range.

    Runs before R2 even though it is reported under R3. Two reasons:

    * it is O(1) — a 6 byte file must never reach AST parsing or the regex passes;
    * attribution is otherwise ambiguous. A two byte file also has an alphabetic
      fraction of 0.0 and zero effective lines, so whichever rule runs first "wins"
      and the funnel table would report a misleading cause. Size is the most specific
      and cheapest signal available, so it goes first.
    """
    thresholds = config.thresholds_for(record.lang)
    if record.size_bytes < thresholds.min_size_bytes:
        return _drop(record, "size_too_small", detail=f"size={record.size_bytes}")
    if record.size_bytes > thresholds.max_size_bytes:
        return _drop(record, "size_too_small", detail=f"oversized={record.size_bytes}")
    return None


def check_encoding_health(
    record: CodeFileRecord, config: CleanerConfig, *, raw_bytes: bytes | None = None
) -> CleanResult | None:
    """R3: reject invalid UTF-8 and base64 / hex-dump blobs (size is checked earlier)."""
    thresholds = config.thresholds_for(record.lang)
    text = record.content

    if raw_bytes is not None:
        try:
            raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return _drop(record, "invalid_utf8", detail=str(exc)[:120])

    if base64_fraction(text) > thresholds.max_base64_frac:
        return _drop(
            record,
            "base64_heavy",
            detail=f"base64={base64_fraction(text):.3f}",
        )
    if hex_dump_fraction(text) > thresholds.max_hex_dump_frac:
        return _drop(
            record, "hex_dump_heavy", detail=f"hex={hex_dump_fraction(text):.3f}"
        )
    return None


def check_blob_health(
    record: CodeFileRecord, config: CleanerConfig, *, raw_bytes: bytes | None = None
) -> CleanResult | None:
    """R3 (executed before R2): reject invalid UTF-8, base64 and hex-dump blobs.

    Ordered ahead of the line-shape rules because it is *more specific*: a hex dump
    also has an alphabetic fraction near zero, so whichever rule ran first would
    "win" and the funnel table would blame ``alpha_frac`` for what is really an
    embedded binary blob. Same reasoning as :func:`check_size_bounds`. The reported
    level stays R3 either way, so the stage report's per-level table is unaffected.
    """
    return check_encoding_health(record, config, raw_bytes=raw_bytes)


def check_syntax(
    record: CodeFileRecord, config: CleanerConfig
) -> tuple[CleanResult | None, AstMetrics, bool]:
    """R4: measure syntax health and (optionally) reject over-threshold documents.

    Returns ``(rejection, metrics, flagged)``. ``flagged`` says the document tripped the
    syntax threshold — under the default config (``syntax_reject=False``) it is still
    **kept**, and the flag is reported separately from the drop funnel.
    """
    thresholds = config.thresholds_for(record.lang)
    if not config.enable_syntax_check or not tree_sitter_available():
        # 降级：不淘汰，只给出空特征。报告需要能说明这一步被跳过了。
        return None, AstMetrics(parse_error="syntax_check_disabled"), False

    # 解析一次同时得到语法健康度与静态特征；分成两个函数调用会让同一份文档
    # 被 tree-sitter 解析两次，5 万条文档上就是分钟级的浪费。
    health, metrics = analyze_source(record.lang, record.content)
    acceptable = health.is_acceptable(
        max_error_node_ratio=thresholds.max_error_node_ratio,
        max_error_byte_ratio=thresholds.max_error_byte_ratio,
    )
    if acceptable:
        return None, metrics, False

    detail = (
        f"node_ratio={health.error_node_ratio:.4f} "
        f"byte_ratio={health.error_byte_ratio:.4f}"
    )
    if health.parse_error:
        detail = f"parse_error={health.parse_error}"
    if config.syntax_reject:
        return _drop(record, "tree_sitter_error_ratio", detail=detail), metrics, True
    # 只记录不淘汰：语法健康度已经进了 metrics，这里只留一个可统计的标记。
    return None, metrics, True


def check_repetition(
    record: CodeFileRecord,
    config: CleanerConfig,
    *,
    gate: DuplicateGate | None = None,
) -> CleanResult | None:
    """R5: reject exact duplicates (when a gate is supplied) and template bloat."""
    thresholds = config.thresholds_for(record.lang)
    if config.enable_exact_dedup and gate is not None:
        fingerprint = hash_content(record.content)
        if gate.is_duplicate(fingerprint):
            return _drop(record, "exact_duplicate", detail=f"sha256={fingerprint[:12]}")
    ratio = dup_ngram_ratio(record.content, n=config.dup_ngram)
    if ratio > thresholds.max_dup_5gram_ratio:
        return _drop(record, "dup_5gram_ratio", detail=f"dup_ratio={ratio:.3f}")
    return None


# --------------------------------------------------------------------------- #
# 主入口
# --------------------------------------------------------------------------- #
def clean_document(
    record: CodeFileRecord,
    *,
    config: CleanerConfig | None = None,
    sink: ExclusionSink | None = None,
    gate: DuplicateGate | None = None,
    raw_bytes: bytes | None = None,
) -> CleanResult:
    """Run the R1–R6 funnel over one record.

    The first failing rule wins (single-rule attribution), which keeps the funnel table
    unambiguous: every dropped document is counted exactly once.
    """
    config = config or DEFAULT_CONFIG

    def _reject(result: CleanResult) -> CleanResult:
        if sink is not None and result.rules:
            sink.record(
                result.rules[0],
                doc_id=record.doc_id,
                lang=record.lang,
                repo_path=record.repo_path,
                content=record.content,
                detail=result.detail,
            )
        return result

    for check in (
        lambda: check_path_and_license(record, config),
        lambda: check_size_bounds(record, config),
        lambda: check_blob_health(record, config, raw_bytes=raw_bytes),
        lambda: check_line_shape(record, config),
    ):
        rejection = check()
        if rejection is not None:
            return _reject(rejection)

    rejection, metrics, syntax_flagged = check_syntax(record, config)
    flags: tuple[str, ...] = ("tree_sitter_error_ratio",) if syntax_flagged else ()
    if rejection is not None:
        return _reject(rejection)

    rejection = check_repetition(record, config, gate=gate)
    if rejection is not None:
        return _reject(rejection)

    redacted_text, fired = redact_text(record.content)
    if fired:
        updated = record.with_content(redacted_text)
        return CleanResult(
            doc_id=updated.doc_id,
            lang=updated.lang,
            decision=DECISION_KEEP_REDACTED,
            rules=tuple(fired),
            level=LEVEL_R6,
            record=updated.model_copy(
                update={"ast_metrics_json": metrics.to_json()}
            ),
            metrics=metrics,
            flags=flags,
        )

    return CleanResult(
        doc_id=record.doc_id,
        lang=record.lang,
        decision=DECISION_KEEP,
        record=record.model_copy(update={"ast_metrics_json": metrics.to_json()}),
        metrics=metrics,
        flags=flags,
    )


def clean_batch(
    records: Iterable[CodeFileRecord],
    *,
    config: CleanerConfig | None = None,
    sink: ExclusionSink | None = None,
    gate: DuplicateGate | None = None,
) -> Iterator[CleanResult]:
    """Clean ``records`` lazily, yielding one result per input record."""
    for record in records:
        yield clean_document(record, config=config, sink=sink, gate=gate)


def summarise(results: Iterable[CleanResult]) -> dict[str, Any]:
    """Build the funnel table: per-rule, per-level and per-language counts."""
    per_rule: Counter = Counter()
    per_level: Counter = Counter()
    per_lang_keep: Counter = Counter()
    per_lang_drop: Counter = Counter()
    decisions: Counter = Counter()
    total = 0
    for result in results:
        total += 1
        decisions[result.decision] += 1
        if result.decision == DECISION_DROP:
            per_lang_drop[result.lang] += 1
            for rule in result.rules:
                per_rule[rule] += 1
                level = RULE_LEVELS.get(rule)
                if level:
                    per_level[level] += 1
        else:
            per_lang_keep[result.lang] += 1
    kept = decisions[DECISION_KEEP] + decisions[DECISION_KEEP_REDACTED]
    return {
        "rows_in": total,
        "rows_kept": kept,
        "rows_dropped": decisions[DECISION_DROP],
        "retention": round(kept / total, 6) if total else 0.0,
        "decisions": dict(decisions),
        "per_rule": dict(per_rule),
        "per_level": {level: per_level[level] for level in ALL_LEVELS},
        "per_lang_kept": dict(per_lang_keep),
        "per_lang_dropped": dict(per_lang_drop),
    }


__all__ = [
    "ALL_LEVELS",
    "COPYLEFT_LICENSES",
    "CPP_THRESHOLDS",
    "DECISION_DROP",
    "DECISION_KEEP",
    "DECISION_KEEP_REDACTED",
    "DEFAULT_CONFIG",
    "DEFAULT_THRESHOLDS",
    "JAVASCRIPT_THRESHOLDS",
    "LICENSE_MISSING_ALLOW",
    "LICENSE_MISSING_DROP",
    "PERMISSIVE_LICENSES",
    "PYTHON_THRESHOLDS",
    "RULE_LEVELS",
    "CleanResult",
    "CleanerConfig",
    "DuplicateGate",
    "ExclusionSink",
    "InMemoryDuplicateGate",
    "LanguageThresholds",
    "alpha_fraction",
    "base64_fraction",
    "check_encoding_health",
    "check_line_shape",
    "check_path_and_license",
    "check_repetition",
    "check_size_bounds",
    "check_syntax",
    "clean_batch",
    "clean_document",
    "comment_ratio",
    "cpp_macro_only",
    "dup_ngram_ratio",
    "effective_code_lines",
    "effective_python_lines",
    "hex_dump_fraction",
    "line_lengths",
    "log_line_fraction",
    "mask_for_audit",
    "python_functions_are_stubs",
    "redact_text",
    "summarise",
]
