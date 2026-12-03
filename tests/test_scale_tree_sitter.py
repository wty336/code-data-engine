"""语法解析与静态特征的单测（M1 R4）。

依赖 `[scale]` 里的 tree-sitter：CI 只装 `.[dev]`，因此整份模块用
``pytest.importorskip`` 跳过，而不是让整套 CI 红掉。
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest


def _backend_present() -> bool:
    """True when至少一个 grammar 后端可用（单语言 wheel 优先）。"""
    import importlib.util

    per_language = ("tree_sitter_python", "tree_sitter_javascript", "tree_sitter_cpp")
    if all(importlib.util.find_spec(name) for name in per_language):
        return True
    return importlib.util.find_spec("tree_sitter_language_pack") is not None


pytest.importorskip("tree_sitter")
# 语法后端：优先单语言 wheel（离线），缺失时 language pack 兜底；
# 两者都没有才跳过，避免整份模块因可选依赖缺席而静默不跑。
if not _backend_present():
    pytest.skip("no tree-sitter grammar backend installed", allow_module_level=True)

from src.scale.tree_sitter_utils import (
    AST_METRIC_KEYS,
    DEFAULT_MAX_ERROR_BYTE_RATIO,
    LANGUAGE_SPECS,
    SUPPORTED_LANGUAGES,
    AstMetrics,
    clear_parser_cache,
    extract_ast_metrics,
    get_parser,
    get_spec,
    identifier_names,
    identifier_spans,
    is_syntax_acceptable,
    metrics_json,
    normalise_identifiers,
    syntax_health,
    tree_sitter_available,
)

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "scale_sample"

CLEAN_SAMPLES = {
    "python": 'def add(a, b):\n    """Add two numbers."""\n    return a + b\n',
    "javascript": 'function add(a, b) {\n  return a + b;\n}\n',
    "cpp": "int add(int a, int b) {\n  return a + b;\n}\n",
}

GARBLED_SAMPLES = {
    "python": 'def f(:\n    return {1, 2,\n',
    "javascript": 'const a = [1, 2,\n  { b: "unterminated },\n',
    "cpp": "int main() { return {1, 2,\n",
}

DIALECT_SAMPLES = {
    # 每条都是合法方言，R4 必须放行 —— 与 M0 fixture 的防误杀样本对应。
    "python": (
        '"""Structural pattern matching and the walrus operator."""\n\n\n'
        "def describe(event):\n"
        "    match event:\n"
        '        case {"kind": "build", "status": "ok"}:\n'
        '            return "ok"\n'
        "        case _:\n"
        '            return "other"\n\n\n'
        "def first_nonempty(lines):\n"
        "    while chunk := next(lines, None):\n"
        "        return chunk\n"
        "    return None\n"
    ),
    "javascript": (
        "export default function Badge({ label }) {\n"
        "  return <span className=\"badge\">{label}</span>;\n"
        "}\n"
    ),
    "cpp": (
        "template <typename T>\n"
        "concept Addable = requires(T a, T b) { a + b; };\n\n"
        "template <Addable T>\n"
        "T add(T a, T b) { return a + b; }\n"
    ),
}


# --------------------------------------------------------------------------- #
# 可用性与语言规格
# --------------------------------------------------------------------------- #
def test_availability_probe_reports_true_here() -> None:
    assert tree_sitter_available() is True


def test_all_three_languages_have_a_spec_and_a_parser() -> None:
    clear_parser_cache()
    for lang in SUPPORTED_LANGUAGES:
        assert get_spec(lang).lang == lang
        assert get_parser(lang) is not None
    assert tuple(LANGUAGE_SPECS) == SUPPORTED_LANGUAGES


def test_unknown_language_is_rejected() -> None:
    with pytest.raises(ValueError):
        get_spec("rust")
    with pytest.raises(ValueError):
        syntax_health("rust", "fn main() {}")


def test_parser_is_cached_per_language() -> None:
    clear_parser_cache()
    first = get_parser("python")
    assert get_parser("python") is first
    clear_parser_cache()
    assert get_parser("python") is not first


# --------------------------------------------------------------------------- #
# 语法健康度
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_clean_code_has_no_syntax_errors(lang: str) -> None:
    health = syntax_health(lang, CLEAN_SAMPLES[lang])
    assert health.parsed is True
    assert health.error_node_count == 0
    assert health.error_node_ratio == 0.0
    assert health.error_byte_ratio == 0.0
    assert health.clean is True
    assert health.is_acceptable() is True


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_garbled_code_is_rejected(lang: str) -> None:
    health = syntax_health(lang, GARBLED_SAMPLES[lang])
    assert health.parsed is True
    assert health.is_acceptable() is False


@pytest.mark.parametrize("lang", SUPPORTED_LANGUAGES)
def test_dialects_are_not_false_positives(lang: str) -> None:
    """合法方言必须放行；这是 R4 最重要的反向断言。"""
    health = syntax_health(lang, DIALECT_SAMPLES[lang])
    assert health.error_node_count == 0, f"{lang}: 方言被误判为语法错误"
    assert health.is_acceptable() is True


def test_empty_and_whitespace_documents_are_unparsed() -> None:
    for text in ("", "   \n\t\n"):
        health = syntax_health("python", text)
        assert health.parsed is False
        assert health.parse_error == "empty"
        assert health.is_acceptable() is False


def test_oversized_input_is_refused_without_parsing() -> None:
    health = syntax_health("python", "x = 1\n", max_bytes=4)
    assert health.parsed is False
    assert health.parse_error is not None
    assert "input_too_large" in health.parse_error


def test_byte_ratio_catches_what_node_ratio_misses() -> None:
    """截断文件：错误节点只占 1.9%，但错误字节覆盖 60% —— 必须被字节率拦下。"""
    truncated = (
        '"""Configuration defaults that were only half written."""\n\n\n'
        "DEFAULTS = {\n"
        '    "shard_size": 50_000,\n'
        '    "compression": "zstd",\n'
        '    "max_line_len": 1_000,\n'
    )
    health = syntax_health("python", truncated)
    assert health.error_node_ratio < DEFAULT_MAX_ERROR_BYTE_RATIO
    assert health.error_byte_ratio > DEFAULT_MAX_ERROR_BYTE_RATIO
    assert health.is_acceptable() is False


def test_thresholds_are_configurable() -> None:
    health = syntax_health("python", GARBLED_SAMPLES["python"])
    assert health.is_acceptable(max_error_byte_ratio=1.0, max_error_node_ratio=1.0) is True


# --------------------------------------------------------------------------- #
# 静态特征
# --------------------------------------------------------------------------- #
def test_metric_keys_are_stable() -> None:
    assert AST_METRIC_KEYS == tuple(AstMetrics.KEYS)
    assert set(AstMetrics().to_dict()) == set(AST_METRIC_KEYS)


def test_extract_metrics_counts_structures() -> None:
    source = (
        '"""Module docstring."""\n'
        "import os\n\n\n"
        "class Widget:\n"
        "    def method(self):\n"
        "        if os.name:\n"
        "            return 'posix'\n"
        "        return 'other'\n\n\n"
        "def helper(value):\n"
        "    return [item for item in value if item]\n"
    )
    metrics = extract_ast_metrics("python", source)
    assert metrics.parse_error is None
    assert metrics.n_functions == 2
    assert metrics.n_classes == 1
    assert metrics.n_imports == 1
    assert metrics.n_branches >= 2
    assert metrics.n_identifiers > 0
    assert metrics.depth > 0
    assert metrics.n_lines == source.count("\n") + 1
    assert metrics.n_bytes == len(source.encode("utf-8"))


def test_comment_ratio_is_computed() -> None:
    commented = "# one\n# two\n# three\nx = 1\n"
    bare = "x = 1\ny = 2\nz = 3\nw = 4\n"
    assert extract_ast_metrics("python", commented).comment_ratio > (
        extract_ast_metrics("python", bare).comment_ratio
    )


def test_function_lengths_are_reported() -> None:
    source = "def long_one():\n" + "".join(f"    x{i} = {i}\n" for i in range(10))
    metrics = extract_ast_metrics("python", source)
    assert metrics.n_functions == 1
    assert metrics.max_function_lines >= 10
    assert metrics.mean_function_lines >= 10


def test_metrics_json_never_raises_and_is_valid_json() -> None:
    payloads = [
        ("python", ""),
        ("python", "\x00\x01\x02 binary-ish"),
        ("javascript", "function (,,,){{{"),
        ("cpp", "#define"),
        ("python", "x = ['unterminated"),
    ]
    for lang, text in payloads:
        raw = metrics_json(lang, text)
        parsed = json.loads(raw)
        assert set(parsed) == set(AST_METRIC_KEYS)


def test_metrics_json_records_parse_error_for_empty_document() -> None:
    parsed = json.loads(metrics_json("python", ""))
    assert parsed["parse_error"] == "empty"


def test_ast_metrics_round_trips_through_json() -> None:
    metrics = extract_ast_metrics("cpp", "int f() { return 1; }\n")
    restored = AstMetrics.from_json(metrics.to_json())
    assert restored.to_dict() == metrics.to_dict()


def test_ast_metrics_tolerates_extra_keys_from_newer_versions() -> None:
    payload = {"n_lines": 3, "n_bytes": 10, "future_field": 1}
    restored = AstMetrics.from_dict(payload)
    assert restored.n_lines == 3
    assert restored.n_bytes == 10


def test_extract_metrics_is_unparsed_for_garbage() -> None:
    metrics = extract_ast_metrics("python", GARBLED_SAMPLES["python"])
    # 仍能解析（tree-sitter 容错），但错误覆盖率很高
    assert metrics.parse_error is None
    assert metrics.error_byte_ratio > 0.0


# --------------------------------------------------------------------------- #
# 标识符归一化
# --------------------------------------------------------------------------- #
def test_normalisation_maps_different_names_to_the_same_template() -> None:
    left = "def compute(alpha, beta):\n    return alpha + beta\n"
    right = "def merge(gamma, delta):\n    return gamma + delta\n"
    assert normalise_identifiers("python", left) == normalise_identifiers(
        "python", right
    )


def test_normalisation_keeps_structure_differences() -> None:
    left = "def f(a):\n    return a\n"
    right = "def f(a):\n    return a + 1\n"
    assert normalise_identifiers("python", left) != normalise_identifiers(
        "python", right
    )


def test_normalisation_preserves_keywords_and_literals() -> None:
    normalised = normalise_identifiers("python", "def f(value):\n    return value\n")
    assert "def" in normalised
    assert "return" in normalised
    assert "value" not in normalised


def test_normalisation_is_idempotent_on_placeholders() -> None:
    once = normalise_identifiers("python", "a = b\n")
    twice = normalise_identifiers("python", once)
    assert once == twice


def test_normalisation_leaves_non_utf8_input_total() -> None:
    assert isinstance(normalise_identifiers("python", "x = '\ud800'\n"), str)


def test_identifier_spans_are_sorted_and_non_overlapping() -> None:
    spans = identifier_spans("javascript", "const alpha = beta + gamma;\n")
    assert spans == sorted(spans)
    for (_, end), (start, _) in itertools.pairwise(spans):
        assert end <= start


def test_identifier_names_preserves_order_and_duplicates() -> None:
    names = identifier_names("python", "a = b\nb = a + a\n")
    assert names.count("a") >= 2
    assert names[0] == "a"


def test_identifier_names_empty_document() -> None:
    assert identifier_names("python", "   \n") == []
    assert identifier_spans("python", "   \n") == []


# --------------------------------------------------------------------------- #
# 稳健性
# --------------------------------------------------------------------------- #
def test_deeply_nested_input_does_not_blow_the_stack() -> None:
    depth = 500
    text = "x = " + "(" * depth + "1" + ")" * depth + "\n"
    health = syntax_health("python", text)
    assert health.parsed is True
    assert health.depth > 10


def test_iterative_walk_handles_wide_trees() -> None:
    text = "values = [" + ", ".join(str(index) for index in range(2_000)) + "]\n"
    metrics = extract_ast_metrics("python", text)
    assert metrics.parse_error is None
    assert metrics.node_count > 2_000


def test_convenience_wrapper_agrees_with_health() -> None:
    for lang, text in CLEAN_SAMPLES.items():
        assert is_syntax_acceptable(lang, text) is True
    for lang, text in GARBLED_SAMPLES.items():
        assert is_syntax_acceptable(lang, text) is False


# --------------------------------------------------------------------------- #
# 与 M0 fixture 的集成
# --------------------------------------------------------------------------- #
def _fixture_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in (FIXTURE_ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_every_r4_labelled_fixture_sample_is_rejected() -> None:
    rows = [
        row
        for row in _fixture_rows()
        if "tree_sitter_error_ratio" in row["expected"]["rules"]
    ]
    assert len(rows) == 4, "M0 fixture 应有 4 条 R4 样本（含 js_029 的 TS-in-JS）"
    for row in rows:
        text = (FIXTURE_ROOT / row["path"]).read_bytes().decode("utf-8", errors="replace")
        assert is_syntax_acceptable(row["lang"], text) is False, row["sample_id"]


def test_kept_fixture_samples_survive_r4() -> None:
    """除 R4 样本外，keep / keep_redacted 样本一条都不许被语法级误杀。"""
    for row in _fixture_rows():
        if row["expected"]["decision"] == "drop":
            continue
        text = (FIXTURE_ROOT / row["path"]).read_bytes().decode("utf-8", errors="replace")
        assert is_syntax_acceptable(row["lang"], text) is True, (
            f"{row['sample_id']}: keep 样本被 R4 误杀"
        )


# --------------------------------------------------------------------------- #
# 上游脱敏占位符（2026-12-03：python 14.3% / js 8.0% / cpp 21.9% 的文档含占位符）
# --------------------------------------------------------------------------- #
def test_placeholders_are_normalised_for_parsing() -> None:
    from src.scale.tree_sitter_utils import normalise_placeholders

    source = 'password: <PASSWORD>.<PASSWORD>Sync("<PASSWORD>")\n'
    normalised, count = normalise_placeholders(source)
    assert count == 3
    assert "<PASSWORD>" not in normalised
    assert "PLACEHOLDER.PLACEHOLDERSync" in normalised


def test_placeholder_normalisation_does_not_touch_cpp_templates() -> None:
    from src.scale.tree_sitter_utils import normalise_placeholders

    source = "template <typename T> struct F { T v; };\n"
    normalised, count = normalise_placeholders(source)
    assert count == 0
    assert normalised == source


def test_js_with_placeholder_identifiers_still_parses() -> None:
    """占位符替换掉标识符会让 JS 整篇报错；归一化后应当解析通过。"""
    pytest.importorskip("tree_sitter")
    from src.scale.tree_sitter_utils import analyze_source

    source = (
        "exports.seed = function(knex) {\n"
        "  return knex(\"user\").insert([\n"
        '    { password: <PASSWORD>.<PASSWORD>Sync("<PASSWORD>"), name: "<NAME>" },\n'
        "  ]);\n"
        "};\n"
    )
    health, _ = analyze_source("javascript", source)
    assert health.error_byte_ratio < 0.05, "归一化后不应再整篇报错"


def test_placeholder_free_code_is_unaffected() -> None:
    pytest.importorskip("tree_sitter")
    from src.scale.tree_sitter_utils import analyze_source

    source = "def total(values):\n    return sum(values)\n"
    health, _ = analyze_source("python", source)
    assert health.error_byte_ratio == 0.0
