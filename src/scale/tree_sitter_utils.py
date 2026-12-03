"""三语言语法解析、语法健康度与静态特征提取（设计规范 §3.3 R4）。

职责
----
本模块是 Stage 1 唯一的语法层实现，对外提供四类能力：

1. **语法健康度**：`error_node_ratio` / `error_byte_ratio`，供 R4 判定「轻微方言放行、
   残缺乱码拦下」；
2. **静态特征**：函数/类/分支/注释/标识符统计，序列化进 `ast_metrics_json`，
   **M3 的质量分类器会直接消费这些特征**（规范 §3.3 与 §3.5），所以字段一旦发布
   就要保持兼容；
3. **标识符归一化**：为 L2 外存 MinHash 提供「同结构不同命名视为同一份」的文本；
4. **耗时归因**：`ast_metrics_json` 里同时记录是否解析失败，使 R4 的淘汰可以解释。

三条硬约束
----------
* **懒加载**：`tree_sitter` 与 `tree_sitter_language_pack` 在函数内部 import。
  CI 只装 `.[dev]`，模块顶层 import 会让整套 CI 直接红（见 M1 完成记录 §9）。
* **绝不抛异常**：解析崩溃、编码损坏、深度爆炸一律落成 `{"parse_error": "..."}`
  写进特征 JSON（§8 第 5 条）。R4 的判定依据是「错误占比」，不是「是否抛异常」——
  Stage 1 的分片不能因为一个畸形文件而中断。
* **解析器线程内复用**：`tree_sitter.Parser` 不是线程安全的，用 thread-local 缓存，
  避免在 DataTrove 多 worker 场景下出现难以复现的串扰。

关于「为什么同时给两个错误占比」
--------------------------------
只给节点级占比会被一种情况骗过：tree-sitter 的错误恢复经常把**半个文件**塞进一个
`ERROR` 节点里，于是 `error_nodes / total_nodes` 只有 0.0001（一个节点除以一万个节点），
但实际大半个文件都解析失败了。字节覆盖率（`error_byte_ratio`）不会被骗，因此两个
指标都算、都进特征，R4 的判定默认「任一超标即淘汰」。
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

# --------------------------------------------------------------------------- #
# 语言规格
# --------------------------------------------------------------------------- #
#: 语言 → tree_sitter_language_pack 的 grammar 名。三者同名，但显式列出以免上游改名。
GRAMMAR_NAMES: dict[str, str] = {
    "python": "python",
    "javascript": "javascript",
    "cpp": "cpp",
}

SUPPORTED_LANGUAGES: tuple[str, ...] = ("python", "javascript", "cpp")

#: 超过这个字节数的文本不解析（防御畸形超大输入导致解析器长时间占用）。
MAX_PARSE_BYTES = 4 * 1024 * 1024

#: R4 默认阈值（规范 §3.3：「≤0.05，放轻微方言、拦残缺乱码」）。
DEFAULT_MAX_ERROR_NODE_RATIO = 0.05
DEFAULT_MAX_ERROR_BYTE_RATIO = 0.05

#: 标识符归一化时使用的占位前缀。选 `_V` 是为了不与常见命名冲突。
PLACEHOLDER_PREFIX = "_V"


@dataclass(frozen=True)
class LanguageSpec:
    """一种语言的节点类型词表。

    节点类型名来自对应 grammar 的 `node-types.json`。词表集中在此，是为了让
    「C++ 的 `struct_specifier` 也算类」这类语言知识只有一处定义，而不是散落在
    统计代码的 if-else 里。
    """

    lang: str
    functions: frozenset[str]
    classes: frozenset[str]
    imports: frozenset[str]
    branches: frozenset[str]
    comments: frozenset[str]
    strings: frozenset[str]
    identifiers: frozenset[str]
    #: 归一化时替换的标识符节点类型（通常等于 identifiers，但 C++ 需要额外排除类型名）。
    normalize_targets: frozenset[str]


PYTHON_SPEC = LanguageSpec(
    lang="python",
    functions=frozenset({"function_definition", "lambda"}),
    classes=frozenset({"class_definition"}),
    imports=frozenset(
        {"import_statement", "import_from_statement", "future_import_statement"}
    ),
    branches=frozenset(
        {
            "if_statement",
            "elif_clause",
            "else_clause",
            "for_statement",
            "while_statement",
            "try_statement",
            "except_clause",
            "with_statement",
            "match_statement",
            "case_clause",
            "conditional_expression",
            "boolean_operator",
            # 推导式的条件与循环同样构成判定路径
            "list_comprehension",
            "set_comprehension",
            "dictionary_comprehension",
            "generator_expression",
            "if_clause",
            "for_in_clause",
        }
    ),
    comments=frozenset({"comment"}),
    strings=frozenset({"string", "concatenated_string"}),
    identifiers=frozenset({"identifier"}),
    normalize_targets=frozenset({"identifier"}),
)

JAVASCRIPT_SPEC = LanguageSpec(
    lang="javascript",
    functions=frozenset(
        {
            "function_declaration",
            "function_expression",
            "arrow_function",
            "generator_function_declaration",
            "generator_function",
            "method_definition",
        }
    ),
    classes=frozenset({"class_declaration", "class"}),
    imports=frozenset({"import_statement"}),
    branches=frozenset(
        {
            "if_statement",
            "else_clause",
            "for_statement",
            "for_in_statement",
            "while_statement",
            "do_statement",
            "switch_statement",
            "switch_case",
            "switch_default",
            "try_statement",
            "catch_clause",
            "conditional_expression",
        }
    ),
    comments=frozenset({"comment", "html_comment"}),
    strings=frozenset({"string", "template_string"}),
    identifiers=frozenset(
        {
            "identifier",
            "property_identifier",
            "shorthand_property_identifier",
            "shorthand_property_identifier_pattern",
            "private_property_identifier",
        }
    ),
    normalize_targets=frozenset(
        {
            "identifier",
            "property_identifier",
            "shorthand_property_identifier",
            "shorthand_property_identifier_pattern",
            "private_property_identifier",
        }
    ),
)

CPP_SPEC = LanguageSpec(
    lang="cpp",
    functions=frozenset({"function_definition", "lambda_expression"}),
    classes=frozenset({"class_specifier", "struct_specifier"}),
    imports=frozenset({"preproc_include"}),
    branches=frozenset(
        {
            "if_statement",
            "else_clause",
            "for_statement",
            "for_range_loop",
            "while_statement",
            "do_statement",
            "switch_statement",
            "case_statement",
            "try_statement",
            "catch_clause",
            "conditional_expression",
        }
    ),
    comments=frozenset({"comment"}),
    strings=frozenset({"string_literal", "raw_string_literal", "char_literal"}),
    identifiers=frozenset(
        {
            "identifier",
            "field_identifier",
            "namespace_identifier",
            "type_identifier",
            "destructor_name",
            "operator_name",
        }
    ),
    # 类型名（`type_identifier`）不参与归一化：把 `int` 与自定义类型都抹平会让
    # MinHash 把语义不同的 C++ 代码判为重复。
    normalize_targets=frozenset(
        {
            "identifier",
            "field_identifier",
            "namespace_identifier",
            "destructor_name",
        }
    ),
)

LANGUAGE_SPECS: dict[str, LanguageSpec] = {
    "python": PYTHON_SPEC,
    "javascript": JAVASCRIPT_SPEC,
    "cpp": CPP_SPEC,
}

_ERROR_NODE_TYPES = frozenset({"ERROR"})


def get_spec(lang: str) -> LanguageSpec:
    """Return the :class:`LanguageSpec` for ``lang``, raising on unknown languages."""
    try:
        return LANGUAGE_SPECS[lang]
    except KeyError:
        raise ValueError(
            f"unsupported language {lang!r}, expected one of {SUPPORTED_LANGUAGES}"
        ) from None


# --------------------------------------------------------------------------- #
# 懒加载的解析器缓存
# --------------------------------------------------------------------------- #
_LOCAL = threading.local()


#: 单语言 grammar wheel 的模块名。这些 wheel **自带 grammar 二进制**，不需要联网。
#: 云端实测踩到过坑：`tree_sitter_language_pack` 在 Linux 上首次调用 `get_language`
#: 会尝试从 GitHub 下载语法包，受限网络下会**无限期挂死**（Windows 的 wheel 恰好内置，
#: 所以本机复现不出来）。因此优先用单语言 wheel，language pack 只作兜底。
PER_LANGUAGE_MODULES: dict[str, str] = {
    "python": "tree_sitter_python",
    "javascript": "tree_sitter_javascript",
    "cpp": "tree_sitter_cpp",
}


def _per_language_modules_present() -> bool:
    """Return True when every per-language grammar module is importable."""
    return all(
        importlib.util.find_spec(name) is not None
        for name in PER_LANGUAGE_MODULES.values()
    )


def tree_sitter_available() -> bool:
    """Return True when ``tree_sitter`` plus a usable grammar backend is importable.

    Lets callers skip grammar-dependent work (and tests skip) on a machine that has
    only the core dependencies installed, e.g. CI.
    """
    try:
        import tree_sitter  # noqa: F401 - 可用性探测就是懒加载本身
    except ImportError:
        return False
    if _per_language_modules_present():
        return True
    try:
        import tree_sitter_language_pack  # noqa: F401
    except ImportError:
        return False
    return True


def _load_language(lang: str) -> Any:
    """Import the grammar for ``lang`` lazily and return a ``Language`` object.

    Prefers the per-language wheel (offline, no download); falls back to the
    language pack, which may need network on first use.
    """
    module_name = PER_LANGUAGE_MODULES.get(lang)
    if module_name:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            module = None
        if module is not None:
            from tree_sitter import Language

            return Language(module.language())

    try:
        from tree_sitter_language_pack import get_language
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖时触发
        raise RuntimeError(
            "tree-sitter 语法后端缺失。Stage 1 的语法级清洗需要 "
            "`pip install -e \".[scale]\"`（含 tree-sitter-python/javascript/cpp）；"
            "若只想跑离线单测，请保持 importorskip。"
        ) from exc
    return get_language(GRAMMAR_NAMES[lang])


def get_parser(lang: str) -> Any:
    """Return a thread-local ``Parser`` configured for ``lang``.

    Parsers are cached per (thread, language): constructing one costs a few hundred
    microseconds and Stage 1 parses millions of documents, but a single Parser
    instance must not be shared across threads.
    """
    get_spec(lang)  # 校验语言，未知语言在此抛错
    cache: dict[str, Any] = getattr(_LOCAL, "parsers", None)
    if cache is None:
        cache = {}
        _LOCAL.parsers = cache
    parser = cache.get(lang)
    if parser is None:
        from tree_sitter import Parser

        parser = Parser(_load_language(lang))
        cache[lang] = parser
    return parser


def clear_parser_cache() -> None:
    """Drop this thread's cached parsers (used by tests to prove lazy loading)."""
    _LOCAL.parsers = {}


# --------------------------------------------------------------------------- #
# 遍历
# --------------------------------------------------------------------------- #
def iter_nodes(root: Any) -> Iterator[tuple[Any, int]]:
    """Yield ``(node, depth)`` for ``root`` and all descendants, iteratively.

    Iterative on purpose: hand written code can nest thousands of levels deep
    (generated expression trees, long `else if` chains) and recursion would raise
    ``RecursionError`` on exactly the pathological files that need filtering.
    """
    stack: list[tuple[Any, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        yield node, depth
        for index in range(node.child_count - 1, -1, -1):
            stack.append((node.children[index], depth + 1))


# --------------------------------------------------------------------------- #
# 语法健康度
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SyntaxHealth:
    """Outcome of parsing one document."""

    parsed: bool
    error_node_count: int = 0
    node_count: int = 0
    error_byte_count: int = 0
    total_bytes: int = 0
    depth: int = 0
    error_node_ratio: float = 0.0
    error_byte_ratio: float = 0.0
    parse_error: str | None = None

    @property
    def clean(self) -> bool:
        """True when the document parsed with no syntax errors at all."""
        return self.parsed and self.error_node_count == 0

    def is_acceptable(
        self,
        *,
        max_error_node_ratio: float = DEFAULT_MAX_ERROR_NODE_RATIO,
        max_error_byte_ratio: float = DEFAULT_MAX_ERROR_BYTE_RATIO,
    ) -> bool:
        """Return True when the document passes R4 (任一占比超标即淘汰)."""
        if not self.parsed:
            return False
        return (
            self.error_node_ratio <= max_error_node_ratio
            and self.error_byte_ratio <= max_error_byte_ratio
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view (used inside ``ast_metrics_json``)."""
        return {
            "parsed": self.parsed,
            "error_node_count": self.error_node_count,
            "node_count": self.node_count,
            "error_byte_count": self.error_byte_count,
            "total_bytes": self.total_bytes,
            "depth": self.depth,
            "error_node_ratio": self.error_node_ratio,
            "error_byte_ratio": self.error_byte_ratio,
            "parse_error": self.parse_error,
        }


def _ratio(numerator: int, denominator: int) -> float:
    """Return ``numerator / denominator`` rounded, treating ``0/0`` as ``0.0``."""
    if denominator <= 0:
        return 0.0
    return round(numerator / denominator, 6)


#: 上游数据集在脱敏时插入的占位符（`bigcode/starcoderdata` 的 `content` 里就有）。
#:
#: 2026-12-03 实测：**python 14.3% / javascript 8.0% / cpp 21.9%** 的文档含有这类标记，
#: 加权约 **14%**。它们替换的不只是字符串里的秘密，有时连**标识符**一起替换，例如::
#:
#:     password: <PASSWORD>.<PASSWORD>Sync("<PASSWORD>")   # 原文是 bcrypt.hashSync(...)
#:
#: 于是整份文件在 JS 里无法解析 —— 这不是代码本身损坏，而是上游脱敏的副产物。
#: 解析前把占位符换成中性标识符，语法信号才能反映"代码是否真的坏了"。
#:
#: ⚠️ 只列**确认存在的占位符名**，不能用 `<[A-Z_]+>` 这种通配 —— 会误伤 C++ 模板参数
#: （`<T>`、`<NAME>` 作为模板形参是合法代码）。
PLACEHOLDER_NAMES: frozenset[str] = frozenset(
    {
        "KEY",
        "PASSWORD",
        "PASSWD",
        "PWD",
        "NAME",
        "EMAIL",
        "IP",
        "IPV4",
        "SECRET",
        "TOKEN",
        "URL",
        "API_KEY",
        "AUTH",
        "BEARER",
        "CREDENTIAL",
        "CREDENTIALS",
        "USERNAME",
        "PRIVATE_KEY",
        "AWS_KEY",
        "GITHUB_TOKEN",
        "JWT",
        "PHONE",
        "ADDRESS",
    }
)

#: 归一化后的替代标识符（在 python / javascript / cpp 里都是合法标识符）。
PLACEHOLDER_REPLACEMENT = "PLACEHOLDER"

_PLACEHOLDER_RE = re.compile(
    r"<(?:" + "|".join(sorted(PLACEHOLDER_NAMES)) + r")>",
)


def normalise_placeholders(text: str) -> tuple[str, int]:
    """Replace upstream redaction placeholders with a neutral identifier.

    Returns ``(normalised_text, replacement_count)``. Only used for **parsing**; the
    stored content keeps the upstream placeholders (they are a privacy measure — writing
    real credentials back would be wrong).
    """
    if not text or "<" not in text:
        return text, 0
    normalised, count = _PLACEHOLDER_RE.subn(PLACEHOLDER_REPLACEMENT, text)
    return normalised, count


def analyze_source(
    lang: str, text: str, *, max_bytes: int = MAX_PARSE_BYTES
) -> tuple[SyntaxHealth, AstMetrics]:
    """Parse ``text`` **once** and return both its health and its static features.

    This is the entry point the cleaner should use. Calling :func:`syntax_health` and
    :func:`extract_ast_metrics` separately would parse the same document twice (and walk
    the tree twice), which at 50k documents costs minutes — a real slowdown observed on
    the cloud run before this function existed.

    Never raises for bad *input*; raises only for an unsupported ``lang``.
    """
    get_spec(lang)
    payload = text.encode("utf-8", errors="replace")
    total_bytes = len(payload)
    n_lines = text.count("\n") + 1 if text else 0

    def _unparsed(reason: str) -> tuple[SyntaxHealth, AstMetrics]:
        health = SyntaxHealth(parsed=False, total_bytes=total_bytes, parse_error=reason)
        metrics = AstMetrics(parse_error=reason, n_lines=n_lines, n_bytes=total_bytes)
        return health, metrics

    if total_bytes > max_bytes:
        return _unparsed(f"input_too_large: {total_bytes} > {max_bytes} bytes")
    if not text.strip():
        # 空文档不解析：没有错误节点，但也没有任何可用结构。
        return _unparsed("empty")

    # 占位符归一化只影响解析，不改动 metrics 里的字节数（total_bytes 仍按原文计）。
    parse_payload, _placeholders = normalise_placeholders(text)
    try:
        tree = get_parser(lang).parse(parse_payload.encode("utf-8", errors="replace"))
    except Exception as exc:  # noqa: BLE001 - 解析器任何异常都不允许外泄
        return _unparsed(f"{type(exc).__name__}: {exc}")

    spec = get_spec(lang)
    error_nodes = 0
    error_bytes = 0
    node_count = 0
    max_depth = 0
    comment_bytes = 0
    n_functions = 0
    n_classes = 0
    n_imports = 0
    n_branches = 0
    n_strings = 0
    function_spans: list[int] = []
    identifiers: list[str] = []

    for node, depth in iter_nodes(tree.root_node):
        node_count += 1
        max_depth = max(max_depth, depth)
        node_type = node.type

        # 错误统计与特征统计在同一次遍历里完成
        if node_type in _ERROR_NODE_TYPES:
            error_nodes += 1
            error_bytes += node.end_byte - node.start_byte
        elif node.is_missing:
            # MISSING 节点是解析器补插的零宽 token：没有字节，但确实是语法错误。
            error_nodes += 1

        if node_type in spec.comments:
            comment_bytes += node.end_byte - node.start_byte
        elif node_type in spec.functions:
            n_functions += 1
            function_spans.append(node.end_point[0] - node.start_point[0] + 1)
        elif node_type in spec.classes:
            n_classes += 1
        elif node_type in spec.imports:
            n_imports += 1
        elif node_type in spec.branches:
            n_branches += 1
        elif node_type in spec.strings:
            n_strings += 1
        elif node_type in spec.identifiers:
            identifiers.append(node.text.decode("utf-8", errors="replace"))

    clamped_error_bytes = min(error_bytes, total_bytes)
    health = SyntaxHealth(
        parsed=True,
        error_node_count=error_nodes,
        node_count=node_count,
        error_byte_count=clamped_error_bytes,
        total_bytes=total_bytes,
        depth=max_depth,
        error_node_ratio=_ratio(error_nodes, node_count),
        error_byte_ratio=_ratio(clamped_error_bytes, total_bytes),
    )
    metrics = AstMetrics(
        parse_error=None,
        error_node_ratio=health.error_node_ratio,
        error_byte_ratio=health.error_byte_ratio,
        node_count=node_count,
        depth=max_depth,
        n_lines=n_lines,
        n_bytes=total_bytes,
        comment_ratio=_ratio(comment_bytes, total_bytes),
        n_functions=n_functions,
        n_classes=n_classes,
        n_imports=n_imports,
        n_branches=n_branches,
        n_identifiers=len(identifiers),
        n_unique_identifiers=len(set(identifiers)),
        n_strings=n_strings,
        max_function_lines=max(function_spans, default=0),
        mean_function_lines=round(sum(function_spans) / len(function_spans), 2)
        if function_spans
        else 0.0,
    )
    return health, metrics


def syntax_health(lang: str, text: str, *, max_bytes: int = MAX_PARSE_BYTES) -> SyntaxHealth:
    """Parse ``text`` and report its syntax health.

    Convenience wrapper over :func:`analyze_source`; prefer that when the static
    features are needed too, so the document is parsed only once.
    """
    return analyze_source(lang, text, max_bytes=max_bytes)[0]


def is_syntax_acceptable(
    lang: str,
    text: str,
    *,
    max_error_node_ratio: float = DEFAULT_MAX_ERROR_NODE_RATIO,
    max_error_byte_ratio: float = DEFAULT_MAX_ERROR_BYTE_RATIO,
) -> bool:
    """Return True when ``text`` passes R4 for ``lang``."""
    health = syntax_health(lang, text)
    return health.is_acceptable(
        max_error_node_ratio=max_error_node_ratio,
        max_error_byte_ratio=max_error_byte_ratio,
    )


# --------------------------------------------------------------------------- #
# 静态特征（供 M3 质量分类器消费）
# --------------------------------------------------------------------------- #
#: 特征 JSON 的字段集合。新增字段只允许追加，不允许改名或删除 —— M3 的模型
#: 训练依赖这份键集合，改名会让历史特征与新特征无法拼接。
AST_METRIC_KEYS: tuple[str, ...] = (
    "parse_error",
    "error_node_ratio",
    "error_byte_ratio",
    "node_count",
    "depth",
    "n_lines",
    "n_bytes",
    "comment_ratio",
    "n_functions",
    "n_classes",
    "n_imports",
    "n_branches",
    "n_identifiers",
    "n_unique_identifiers",
    "n_strings",
    "max_function_lines",
    "mean_function_lines",
)


@dataclass(frozen=True)
class AstMetrics:
    """静态特征集合，序列化进 `CodeFileRecord.ast_metrics_json`。"""

    parse_error: str | None = None
    error_node_ratio: float = 0.0
    error_byte_ratio: float = 0.0
    node_count: int = 0
    depth: int = 0
    n_lines: int = 0
    n_bytes: int = 0
    comment_ratio: float = 0.0
    n_functions: int = 0
    n_classes: int = 0
    n_imports: int = 0
    n_branches: int = 0
    n_identifiers: int = 0
    n_unique_identifiers: int = 0
    n_strings: int = 0
    max_function_lines: int = 0
    mean_function_lines: float = 0.0

    #: 键顺序固定，便于人读与 diff。
    KEYS: ClassVar[tuple[str, ...]] = AST_METRIC_KEYS

    def to_dict(self) -> dict[str, Any]:
        """Return the payload with a fixed key order."""
        return {key: getattr(self, key) for key in AST_METRIC_KEYS}

    def to_json(self) -> str:
        """Serialise with sorted keys so identical features give identical bytes."""
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AstMetrics:
        """Rebuild from a parsed payload, tolerating extra keys from newer versions."""
        known = {key: payload[key] for key in AST_METRIC_KEYS if key in payload}
        return cls(**known)

    @classmethod
    def from_json(cls, payload: str) -> AstMetrics:
        """Rebuild from the stored ``ast_metrics_json`` string."""
        return cls.from_dict(json.loads(payload))

    @property
    def is_parse_error(self) -> bool:
        """True when the document could not be parsed at all."""
        return self.parse_error is not None


def _line_span(node: Any) -> int:
    """Return the line count spanned by ``node`` (at least 1)."""
    return node.end_point[0] - node.start_point[0] + 1


def extract_ast_metrics(
    lang: str, text: str, *, max_bytes: int = MAX_PARSE_BYTES
) -> AstMetrics:
    """Extract static features for ``text``; never raises for bad input.

    Convenience wrapper over :func:`analyze_source`; prefer that when the syntax
    health is needed too, so the document is parsed only once.
    """
    return analyze_source(lang, text, max_bytes=max_bytes)[1]


def metrics_json(lang: str, text: str, *, max_bytes: int = MAX_PARSE_BYTES) -> str:
    """Return ``ast_metrics_json`` for ``text``, always producing a valid JSON object.

    This is the entry point Stage 1 should call: it is total over all inputs, so a
    single malformed document can never break a shard.
    """
    try:
        return analyze_source(lang, text, max_bytes=max_bytes)[1].to_json()
    except Exception as exc:  # noqa: BLE001 - 兜底：特征提取永不让分片失败
        return AstMetrics(
            parse_error=f"{type(exc).__name__}: {exc}",
            n_lines=text.count("\n") + 1 if text else 0,
            n_bytes=len(text.encode("utf-8", errors="replace")),
        ).to_json()


# --------------------------------------------------------------------------- #
# 标识符归一化（供 L2 外键 MinHash）
# --------------------------------------------------------------------------- #
def identifier_spans(lang: str, text: str) -> list[tuple[int, int]]:
    """Return sorted ``(start_byte, end_byte)`` spans of normalisable identifiers."""
    payload = text.encode("utf-8", errors="replace")
    if not payload.strip():
        return []
    spec = get_spec(lang)
    tree = get_parser(lang).parse(payload)
    spans: list[tuple[int, int]] = []
    for node, _depth in iter_nodes(tree.root_node):
        if node.type in spec.normalize_targets:
            spans.append((node.start_byte, node.end_byte))
    spans.sort()
    return spans


def normalise_identifiers(lang: str, text: str) -> str:
    """Replace every identifier with a stable placeholder, preserving structure.

    ``foo(x)`` and ``bar(y)`` both become ``_V0(_V1)``, so the L2 MinHash stage sees
    them as the same template (规范 §3.4 的「标识符归一化」). Placeholders are
    assigned in order of first appearance, which keeps the mapping deterministic and
    therefore keeps the resulting hash — and any dedup decision — reproducible.

    Keywords are untouched because tree-sitter does not lex them as identifiers.

    The function is **total**: input that is not valid UTF-8 is decoded with
    replacement characters rather than raising, because Stage 1 must never lose a
    shard to one bad document. Stage 0 already guarantees valid UTF-8 upstream.
    """
    plain = text.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    spans = identifier_spans(lang, plain)
    if not spans:
        return plain

    payload = plain.encode("utf-8")
    pieces: list[bytes] = []
    placeholder_of: dict[str, str] = {}
    cursor = 0
    for start, end in spans:
        if start < cursor:  # 理论上不会重叠；防御式跳过
            continue
        pieces.append(payload[cursor:start])
        name = payload[start:end].decode("utf-8", errors="replace")
        placeholder = placeholder_of.get(name)
        if placeholder is None:
            placeholder = f"{PLACEHOLDER_PREFIX}{len(placeholder_of)}"
            placeholder_of[name] = placeholder
        pieces.append(placeholder.encode("utf-8"))
        cursor = end
    pieces.append(payload[cursor:])
    return b"".join(pieces).decode("utf-8")


def identifier_names(lang: str, text: str) -> list[str]:
    """Return every identifier occurrence in source order (duplicates preserved)."""
    payload = text.encode("utf-8", errors="replace")
    if not payload.strip():
        return []
    spec = get_spec(lang)
    tree = get_parser(lang).parse(payload)
    names: list[str] = []
    for node, _depth in iter_nodes(tree.root_node):
        if node.type in spec.identifiers:
            names.append(node.text.decode("utf-8", errors="replace"))
    return names


__all__ = [
    "AST_METRIC_KEYS",
    "CPP_SPEC",
    "DEFAULT_MAX_ERROR_BYTE_RATIO",
    "DEFAULT_MAX_ERROR_NODE_RATIO",
    "GRAMMAR_NAMES",
    "JAVASCRIPT_SPEC",
    "LANGUAGE_SPECS",
    "MAX_PARSE_BYTES",
    "PLACEHOLDER_NAMES",
    "PLACEHOLDER_REPLACEMENT",
    "PYTHON_SPEC",
    "SUPPORTED_LANGUAGES",
    "AstMetrics",
    "LanguageSpec",
    "SyntaxHealth",
    "clear_parser_cache",
    "extract_ast_metrics",
    "get_parser",
    "get_spec",
    "identifier_names",
    "identifier_spans",
    "is_syntax_acceptable",
    "iter_nodes",
    "metrics_json",
    "normalise_identifiers",
    "normalise_placeholders",
    "syntax_health",
    "tree_sitter_available",
]
