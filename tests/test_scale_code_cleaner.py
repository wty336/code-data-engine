"""Stage 1 六级清洗漏斗的单测（M1 R1–R6）。

两条主线：

1. **fixture 端到端**：把 M0 的 90 条样本逐条喂进漏斗，断言每条样本的判决与
   「触发了哪条规则」都与 manifest 声明一致。这是 R1–R6 联合正确性的唯一验收。
2. **各规则单点**：脱敏、重复度、许可证策略、审计采样等局部行为。

语法级（R4）依赖 tree-sitter，用 ``pytest.importorskip`` 保护；其余规则纯标准库。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.scale.code_cleaner import (
    ALL_LEVELS,
    DECISION_DROP,
    DECISION_KEEP,
    DECISION_KEEP_REDACTED,
    DEFAULT_CONFIG,
    PERMISSIVE_LICENSES,
    RULE_LEVELS,
    CleanerConfig,
    ExclusionSink,
    InMemoryDuplicateGate,
    LanguageThresholds,
    alpha_fraction,
    base64_fraction,
    check_path_and_license,
    check_size_bounds,
    clean_document,
    comment_ratio,
    cpp_macro_only,
    dup_ngram_ratio,
    effective_code_lines,
    effective_python_lines,
    hex_dump_fraction,
    log_line_fraction,
    mask_for_audit,
    python_functions_are_stubs,
    redact_text,
    summarise,
)
from src.scale.schemas import CodeFileRecord

FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "scale_sample"


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _make_record(
    content: str,
    *,
    lang: str = "python",
    doc_id: str = "python_00000_000000",
    repo_name: str = "acme/demo",
    repo_path: str = "src/mod.py",
    license: str = "mit",
) -> CodeFileRecord:
    return CodeFileRecord.from_content(
        doc_id=doc_id,
        lang=lang,
        content=content,
        repo_name=repo_name,
        repo_path=repo_path,
        license=license,
    )


#: 一段真实的、能通过所有规则的模块源码。测试里凡是要验证「保留」或「R5/R6 行为」
#: 的用例都基于它，避免手写几行短代码先被 size / alpha / dup 规则拦下。
_CLEAN_MODULE = (
    '"""Utilities for reconciling warehouse ledgers."""\n'
    "from __future__ import annotations\n\n"
    "from decimal import Decimal\n\n\n"
    "def total(values):\n"
    '    """Sum the values into a decimal."""\n'
    "    running = Decimal(0)\n"
    "    for value in values:\n"
    "        running += Decimal(str(value))\n"
    "    return running\n\n\n"
    "def summarise(orders):\n"
    '    """Aggregate totals keyed by order reference."""\n'
    "    result = {}\n"
    "    for reference, values in orders.items():\n"
    "        result[reference] = total(values)\n"
    "    return result\n"
)


def _with_trailing_space(text: str) -> str:
    """Append trailing spaces to every non-blank line (keeps content semantically equal)."""
    return "\n".join(
        line + "   " if line.strip() else line for line in text.split("\n")
    )


def _fixture_rows() -> list[dict]:
    return [
        json.loads(line)
        for line in (FIXTURE_ROOT / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# --------------------------------------------------------------------------- #
# 关键验收：90 条 fixture 的判决必须与 manifest 一致
# --------------------------------------------------------------------------- #
def test_every_fixture_sample_matches_its_declared_decision() -> None:
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_language_pack")
    # 夹具的 expected 是按**旧语义**（R4 淘汰超阈文档）编写的，因此这里显式开启
    # `syntax_reject` —— 生产默认已改为只标记不淘汰（见 code_cleaner 的 config 注释），
    # 该开关仍需被测试覆盖，否则这条能力会悄悄失效。
    config = CleanerConfig(enable_exact_dedup=True, syntax_reject=True)
    gate = InMemoryDuplicateGate()
    mismatches: list[str] = []

    for row in _fixture_rows():
        raw = (FIXTURE_ROOT / row["path"]).read_bytes()
        text = raw.decode("utf-8", errors="replace")
        record = _make_record(
            text,
            lang=row["lang"],
            doc_id=row["sample_id"],
            repo_name=row["repo_name"],
            repo_path=row["repo_path"],
            license=row["license"],
        )
        result = clean_document(record, config=config, gate=gate, raw_bytes=raw)
        expected = row["expected"]
        declared = expected["decision"]
        rules = expected["rules"]

        if declared == DECISION_DROP:
            if result.decision != DECISION_DROP:
                mismatches.append(f"{row['sample_id']}: 应淘汰却保留 ({result.decision})")
            elif not set(result.rules) <= set(rules):
                mismatches.append(
                    f"{row['sample_id']}: 触发 {result.rules} 不在声明 {rules} 内"
                )
        elif declared == DECISION_KEEP_REDACTED:
            if result.decision != DECISION_KEEP_REDACTED:
                mismatches.append(
                    f"{row['sample_id']}: 应脱敏却得到 {result.decision}"
                    f" ({result.rules or '无规则'})"
                )
            elif set(result.rules) != set(rules):
                mismatches.append(
                    f"{row['sample_id']}: 脱敏规则 {result.rules} != 声明 {rules}"
                )
        else:  # keep
            if result.decision != DECISION_KEEP:
                mismatches.append(
                    f"{row['sample_id']}: 应保留却得到 {result.decision}"
                    f" ({result.rules})"
                )

    assert not mismatches, "fixture 判决不一致:\n" + "\n".join(mismatches)


def test_fixture_funnel_conserves_rows() -> None:
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_language_pack")
    config = CleanerConfig(enable_exact_dedup=True, syntax_reject=True)
    gate = InMemoryDuplicateGate()
    results = []
    for row in _fixture_rows():
        raw = (FIXTURE_ROOT / row["path"]).read_bytes()
        text = raw.decode("utf-8", errors="replace")
        record = _make_record(
            text,
            lang=row["lang"],
            doc_id=row["sample_id"],
            repo_name=row["repo_name"],
            repo_path=row["repo_path"],
            license=row["license"],
        )
        results.append(clean_document(record, config=config, gate=gate, raw_bytes=raw))

    summary = summarise(results)
    assert summary["rows_in"] == len(results) == 90
    assert summary["rows_in"] == summary["rows_kept"] + summary["rows_dropped"]
    assert summary["decisions"][DECISION_KEEP] == 26
    assert summary["decisions"][DECISION_KEEP_REDACTED] == 16
    assert summary["decisions"][DECISION_DROP] == 48
    assert set(summary["per_level"]) == set(ALL_LEVELS)


def test_every_dropped_fixture_document_is_attributed_to_exactly_one_rule() -> None:
    """单规则归因：漏斗表里每份被淘汰文档只计一次，否则留存率无法解释。"""
    config = CleanerConfig(enable_exact_dedup=True)
    gate = InMemoryDuplicateGate()
    for row in _fixture_rows():
        raw = (FIXTURE_ROOT / row["path"]).read_bytes()
        text = raw.decode("utf-8", errors="replace")
        record = _make_record(
            text,
            lang=row["lang"],
            doc_id=row["sample_id"],
            repo_name=row["repo_name"],
            repo_path=row["repo_path"],
            license=row["license"],
        )
        result = clean_document(record, config=config, gate=gate, raw_bytes=raw)
        if result.decision == DECISION_DROP:
            assert len(result.rules) == 1, f"{row['sample_id']}: 多规则归因 {result.rules}"
            assert result.level == RULE_LEVELS[result.rules[0]]


# --------------------------------------------------------------------------- #
# R1：路径与许可证
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "repo_path",
    [
        "node_modules/left-pad/index.js",
        "third_party/zlib/inflate.c",
        "vendor/lib/x.py",
        "dist/bundle.js",
        "build/out.cc",
        "static/js/analytics.min.js",
        "src/proto/message.pb.cc",
    ],
)
def test_vendored_paths_are_rejected(repo_path: str) -> None:
    record = _make_record("x = 1\n" * 40, repo_path=repo_path)
    result = check_path_and_license(record, DEFAULT_CONFIG)
    assert result is not None
    assert result.rules[0] in {"vendor_path", "generated_marker"}


def test_generated_marker_in_head_is_rejected() -> None:
    record = _make_record("# Generated by protoc-gen 1.2. DO NOT EDIT.\n" + "x = 1\n" * 40)
    result = check_path_and_license(record, DEFAULT_CONFIG)
    assert result is not None and result.rules[0] == "generated_marker"


def test_generated_marker_deep_in_body_is_ignored() -> None:
    """正文深处的 'do not edit' 是文档说明，不该淘汰整份文件。

    标记只在文件头 ``GENERATED_MARKER_WINDOW`` 个字符内生效，因此这里先把正文
    撑过该窗口，再把标记放到窗口之后。
    """
    filler = "".join(f"value_{index} = compute({index})\n" for index in range(120))
    body = "def helper():\n    return 1\n\n\n" + filler + "# do not edit the line above\n"
    assert len(body) > 2_000
    record = _make_record(body)
    assert check_path_and_license(record, DEFAULT_CONFIG) is None


@pytest.mark.parametrize("license_id", ["gpl-3.0", "agpl-3.0", "mpl-2.0", "lgpl-2.1"])
def test_copyleft_licences_are_rejected(license_id: str) -> None:
    record = _make_record("x = 1\n" * 40, license=license_id)
    result = check_path_and_license(record, DEFAULT_CONFIG)
    assert result is not None and result.rules[0] == "license_not_whitelisted"


@pytest.mark.parametrize("license_id", sorted(PERMISSIVE_LICENSES))
def test_permissive_licences_pass(license_id: str) -> None:
    record = _make_record("x = 1\n" * 40, license=license_id)
    assert check_path_and_license(record, DEFAULT_CONFIG) is None


def test_missing_licence_policy_is_configurable() -> None:
    record = _make_record("x = 1\n" * 40, license="")
    assert check_path_and_license(record, DEFAULT_CONFIG) is None
    strict = CleanerConfig(license_missing_policy="drop")
    result = check_path_and_license(record, strict)
    assert result is not None and result.rules[0] == "license_not_whitelisted"


# --------------------------------------------------------------------------- #
# R2：行长与形态
# --------------------------------------------------------------------------- #
def test_single_long_line_is_minified() -> None:
    record = _make_record("x = " + "1 + " * 500 + "1\n", lang="python")
    result = clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert result.decision == DECISION_DROP
    assert result.rules[0] == "minified_single_line"


def test_long_line_among_many_is_max_line_len() -> None:
    body = "x = 1\n" * 10 + "y = " + "1 + " * 500 + "1\n"
    record = _make_record(body)
    result = clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert result.decision == DECISION_DROP
    assert result.rules[0] == "max_line_len"


def test_symbol_soup_fails_alpha_fraction() -> None:
    """多行符号汤：行长正常、字母占比极低，应只由 alpha_frac 命中。"""
    line = "(([[]])){{{}}}@@@@###***"
    record = _make_record((line + "\n") * 30, lang="javascript")
    assert alpha_fraction(record.content) < 0.25
    result = clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert result.decision == DECISION_DROP
    assert result.rules[0] == "alpha_frac"


def test_python_stub_module_is_detected() -> None:
    stub = (
        "def a():\n    ...\n\n\n"
        "def b():\n    pass\n\n\n"
        "def c():\n    raise NotImplementedError\n"
    )
    assert python_functions_are_stubs(stub) is True
    assert python_functions_are_stubs("def a():\n    return 1\n") is False
    assert python_functions_are_stubs("x = 1\n") is False


def test_python_effective_lines_ignores_comments_and_docstrings() -> None:
    source = '"""Docstring."""\n# comment\nimport os\n\nx = 1\n'
    assert effective_python_lines(source) == 2


def test_python_comments_only_is_no_effective_code() -> None:
    source = '"""Only prose here."""\n\n# and a comment\n# and another\n'
    assert effective_python_lines(source) == 0


def test_python_log_dump_is_detected() -> None:
    body = "".join(
        f"2026-11-30T04:{minute:02d}:00.000Z INFO ingest shard={minute}\n"
        for minute in range(40)
    )
    assert log_line_fraction(body) > 0.5
    result = clean_document(_make_record(body), config=CleanerConfig(enable_syntax_check=False))
    assert result.rules[0] == "py_data_dump"


def test_cpp_macro_only_is_detected() -> None:
    body = "#ifndef X_H_\n#define X_H_\n" + "".join(
        f"#define FLAG_{index} 1\n" for index in range(10)
    ) + "#endif\n"
    assert cpp_macro_only(body) is True
    result = clean_document(
        _make_record(body, lang="cpp"), config=CleanerConfig(enable_syntax_check=False)
    )
    assert result.rules[0] == "cpp_macro_only"


def test_cpp_copyright_boilerplate_is_detected() -> None:
    banner = "/*\n" + "".join(
        " * Copyright (c) 2009 Acme Corporation. All rights reserved.\n" for _ in range(20)
    ) + " */\n"
    body = banner + '#include "x.h"\n\nconst char* V() { return "1.0"; }\n'
    assert comment_ratio(body, "cpp") > 0.6
    assert effective_code_lines(body) <= 10


# --------------------------------------------------------------------------- #
# R3：编码健康度
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("size", [0, 1, 99])
def test_files_under_the_byte_floor_are_rejected(size: int) -> None:
    record = _make_record("x" * size)
    result = check_size_bounds(record, DEFAULT_CONFIG)
    assert result is not None and result.rules[0] == "size_too_small"


def test_oversized_files_are_rejected() -> None:
    big = _make_record("x = 1\n" * 200_000)
    result = check_size_bounds(big, DEFAULT_CONFIG)
    assert result is not None and result.rules[0] == "size_too_small"
    assert "oversized" in result.detail


def test_invalid_utf8_bytes_are_rejected_with_raw_bytes() -> None:
    raw = (
        b'"""Loader for legacy shards."""\n\n\n'
        b"def load(path):\n"
        b"    # caf\xe9 \xff\xfe garbled comment from the vendor drop\n"
        b'    with open(path, "rb") as handle:\n'
        b"        return handle.read()\n"
    )
    text = raw.decode("utf-8", errors="replace")
    result = clean_document(_make_record(text), raw_bytes=raw)
    assert result.decision == DECISION_DROP
    assert result.rules[0] == "invalid_utf8"


def test_base64_blobs_are_rejected() -> None:
    blob = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
    body = '"Doc."\n' * 5 + 'DATA = "' + blob * 6 + '"\n'
    assert base64_fraction(body) > 0.3
    result = clean_document(_make_record(body), config=CleanerConfig(enable_syntax_check=False))
    assert result.rules[0] == "base64_heavy"


def test_hex_dump_is_rejected() -> None:
    body = "".join(
        f"# {offset:08x}  " + " ".join(f"{step:02x}" for step in range(16)) + "\n"
        for offset in range(0, 1024, 16)
    )
    assert hex_dump_fraction(body) > 0.3
    result = clean_document(_make_record(body), config=CleanerConfig(enable_syntax_check=False))
    assert result.rules[0] == "hex_dump_heavy"


# --------------------------------------------------------------------------- #
# R5：重复度
# --------------------------------------------------------------------------- #
def test_five_gram_ratio_flags_template_bloat() -> None:
    bloated = "".join('LOGGER.info("draining item %s", item)\n' for _ in range(40))
    varied = "".join(f"value_{index} = compute({index})\n" for index in range(40))
    assert dup_ngram_ratio(bloated) > 0.35
    assert dup_ngram_ratio(varied) < 0.35


def test_whitespace_only_duplicates_are_caught_by_the_gate() -> None:
    """重复对只差行尾空白：哈希归一化后相同，因此能被 L1 闸门识别。"""
    config = CleanerConfig(enable_exact_dedup=True)
    gate = InMemoryDuplicateGate()
    first = _make_record(_CLEAN_MODULE, doc_id="a")
    second = _make_record(_with_trailing_space(_CLEAN_MODULE), doc_id="b")
    assert clean_document(first, config=config, gate=gate).kept is True
    result = clean_document(second, config=config, gate=gate)
    assert result.decision == DECISION_DROP
    assert result.rules[0] == "exact_duplicate"


def test_gate_is_off_by_default() -> None:
    config = CleanerConfig()
    assert config.enable_exact_dedup is False
    gate = InMemoryDuplicateGate()
    first = _make_record(_CLEAN_MODULE, doc_id="a")
    second = _make_record(_CLEAN_MODULE, doc_id="b")
    assert clean_document(first, config=config, gate=gate).kept is True
    assert clean_document(second, config=config, gate=gate).kept is True


# --------------------------------------------------------------------------- #
# R6：脱敏
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "rule"),
    [
        ("KEY = 'AKIAIOSFODNN7EXAMPLE'\n", "redact_aws_key"),
        ("TOKEN = 'ghp_16C7e42F292c6912E7710c838347Ae178B4a'\n", "redact_github_token"),
        ("KEY = 'sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4'\n", "redact_openai_key"),
        ("MAIL = 'j.rivera@acme-corp.io'\n", "redact_email"),
        ("HOST = '10.42.7.19'\n", "redact_ipv4"),
        (
            "T = 'eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk'\n",
            "redact_jwt",
        ),
        (
            "HOOK = 'https://hooks.slack.com/services/T0000/B0000/DUMMYTOKEN0000'\n",
            "redact_webhook_url",
        ),
        (
            'PK = """\n-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA0Z3VS5JJ\n-----END RSA PRIVATE KEY-----\n"""\n',
            "redact_private_key",
        ),
    ],
)
def test_each_secret_pattern_is_redacted(text: str, rule: str) -> None:
    redacted, fired = redact_text(text)
    assert rule in fired
    assert redacted != text
    assert "REDACTED" in redacted


def test_redaction_leaves_no_secret_behind() -> None:
    text = (
        "a = 'AKIAIOSFODNN7EXAMPLE'\n"
        "b = 'j.rivera@acme-corp.io'\n"
        "c = 'ghp_16C7e42F292c6912E7710c838347Ae178B4a'\n"
    )
    redacted, fired = redact_text(text)
    assert len(fired) == 3
    for secret in ("AKIAIOSFODNN7EXAMPLE", "j.rivera@acme-corp.io", "ghp_16C7e42"):
        assert secret not in redacted


def test_redacted_document_keeps_valid_metadata() -> None:
    record = _make_record(
        'OPERATOR = "j.rivera@acme-corp.io"\n\n\n' + _CLEAN_MODULE.split("\n\n\n", 1)[1]
    )
    result = clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert result.decision == DECISION_KEEP_REDACTED
    assert result.record is not None
    assert "j.rivera@acme-corp.io" not in result.record.content
    result.record.verify_consistency()


def test_clean_document_never_mutates_the_input_record() -> None:
    record = _make_record('MAIL = "a@b.co"\n' + "x = 1\n" * 30)
    before = record.content
    clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert record.content == before
    record.verify_consistency()


def test_mask_for_audit_removes_secrets() -> None:
    excerpt = mask_for_audit("KEY = 'AKIAIOSFODNN7EXAMPLE' " + "x" * 400)
    assert "AKIAIOSFODNN7EXAMPLE" not in excerpt
    assert len(excerpt) <= 240


# --------------------------------------------------------------------------- #
# 审计采样
# --------------------------------------------------------------------------- #
def test_exclusion_sink_is_deterministic() -> None:
    def run() -> list[dict]:
        sink = ExclusionSink(per_rule=3, seed=7)
        for index in range(20):
            sink.record(
                "max_line_len",
                doc_id=f"d{index}",
                lang="python",
                repo_path="a.py",
                content="x" * 300,
                detail="test",
            )
        return sink.samples()["max_line_len"]

    assert run() == run()


def test_exclusion_sink_caps_samples_per_rule() -> None:
    sink = ExclusionSink(per_rule=2)
    for index in range(50):
        sink.record(
            "alpha_frac", doc_id=f"d{index}", lang="cpp", repo_path="a.cc", content="!!!"
        )
    assert len(sink.samples()["alpha_frac"]) == 2
    assert sink.counts()["alpha_frac"] == 50


def test_exclusion_sink_redacts_excerpts() -> None:
    sink = ExclusionSink(per_rule=1)
    sink.record(
        "max_line_len",
        doc_id="d0",
        lang="python",
        repo_path="a.py",
        content="AKIAIOSFODNN7EXAMPLE " + "x" * 300,
    )
    excerpt = sink.samples()["max_line_len"][0]["excerpt"]
    assert "AKIAIOSFODNN7EXAMPLE" not in excerpt


def test_exclusion_sink_writes_jsonl(tmp_path: Path) -> None:
    sink = ExclusionSink(per_rule=1)
    sink.record("alpha_frac", doc_id="d0", lang="cpp", repo_path="a.cc", content="!!!")
    path = tmp_path / "audit.jsonl"
    assert sink.write_jsonl(path) == 1
    payload = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert payload["rule"] == "alpha_frac"
    assert payload["level"] == "R2"
    assert payload["doc_id"] == "d0"


def test_clean_document_reports_to_the_sink() -> None:
    sink = ExclusionSink(per_rule=5)
    record = _make_record("!!!" * 200, lang="cpp")
    clean_document(record, config=CleanerConfig(enable_syntax_check=False), sink=sink)
    assert sum(sink.counts().values()) == 1


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def test_summarise_reports_retention_and_levels() -> None:
    records = [_make_record(_CLEAN_MODULE, doc_id=f"k{index}") for index in range(3)]
    records.append(_make_record("!!! " * 60, lang="cpp", doc_id="bad"))
    results = [
        clean_document(record, config=CleanerConfig(enable_syntax_check=False))
        for record in records
    ]
    summary = summarise(results)
    assert summary["rows_in"] == 4
    assert summary["rows_kept"] == 3
    assert summary["rows_dropped"] == 1
    assert summary["retention"] == 0.75
    assert summary["per_level"]["R2"] == 1


def test_summarise_on_empty_input() -> None:
    summary = summarise([])
    assert summary["rows_in"] == 0
    assert summary["retention"] == 0.0


# --------------------------------------------------------------------------- #
# 阈值可配置性
# --------------------------------------------------------------------------- #
def test_per_language_thresholds_are_used() -> None:
    body = "x = " + "1 + " * 400 + "1\n"
    strict = CleanerConfig(
        thresholds={"cpp": LanguageThresholds(max_line_len=10)},
        enable_syntax_check=False,
    )
    record = _make_record(body, lang="cpp")
    result = clean_document(record, config=strict)
    assert result.decision == DECISION_DROP
    assert result.rules[0] in {"minified_single_line", "max_line_len"}


def test_unknown_language_falls_back_to_javascript_thresholds() -> None:
    thresholds = CleanerConfig().thresholds_for("rust")
    assert thresholds.max_line_len == 1000


def test_syntax_check_can_be_disabled() -> None:
    """关掉 R4 后，语法残缺的文档应能存活（其余规则仍然生效）。"""
    pytest.importorskip("tree_sitter")
    pytest.importorskip("tree_sitter_language_pack")
    garbled = (
        "#include <vector>\n\n"
        "// Weight table used by the sampler; the file was truncated mid initialiser.\n"
        "namespace demo {\n\n"
        "static const int kWeights[] = {1, 2, 4, 8, 16, 32, 64, 128,\n"
    )
    record = _make_record(garbled, lang="cpp")
    disabled = clean_document(record, config=CleanerConfig(enable_syntax_check=False))
    assert disabled.kept is True

    # 默认配置：语法超阈**只标记不淘汰**（2026-12-03 审计：R4 误杀率 75%）。
    default = clean_document(record, config=CleanerConfig())
    assert default.kept is True
    assert default.flags == ("tree_sitter_error_ratio",)

    # 显式开启淘汰时，行为回到旧语义（保留该能力供需要时使用）。
    enabled = clean_document(record, config=CleanerConfig(syntax_reject=True))
    assert enabled.decision == DECISION_DROP
    assert enabled.rules[0] == "tree_sitter_error_ratio"


def test_default_config_records_syntax_without_dropping() -> None:
    """R4 默认不淘汰：超阈文档保留，但被打上 flag（2026-12-03 审计后改）。"""
    pytest.importorskip("tree_sitter")
    from src.scale.code_cleaner import CleanerConfig, clean_document

    # 必须超过 100 B，否则会先被 R3 的 size_too_small 拦下，测不到 R4。
    garbled = (
        "#include <vector>\n\n"
        "// Weight table used by the sampler; truncated mid initialiser.\n"
        "namespace demo {\n\n"
        "static const int kWeights[] = {1, 2, 4, 8, 16, 32, 64, 128,\n"
    )
    record = _make_record(garbled, lang="cpp")
    result = clean_document(record, config=CleanerConfig())
    assert result.kept is True
    assert result.flags == ("tree_sitter_error_ratio",)
    assert result.record is not None
    assert "error_byte_ratio" in result.record.ast_metrics_json


def test_dup_5gram_threshold_is_calibrated_to_055() -> None:
    """阈值按 40 条定向审计校准：0.35 误杀 42.5%，0.55 降至 0%。"""
    from src.scale.code_cleaner import (
        DEFAULT_CONFIG,
        JAVASCRIPT_THRESHOLDS,
        PYTHON_THRESHOLDS,
    )

    for thresholds in (JAVASCRIPT_THRESHOLDS, PYTHON_THRESHOLDS, DEFAULT_CONFIG.thresholds["cpp"]):
        assert thresholds.max_dup_5gram_ratio == 0.55
