"""误杀审计工具的单测（M2 的 T6 素材准备）。

纯标准库，无外部依赖：这里验证的是"合并 → 分层抽样 → 出表 → 回收判定"这条链路
本身是否可靠 —— 因为最终判读要人工做，工具错了会直接污染报告 01 的误杀率。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.scale.audit import (
    DEFAULT_PER_LANGUAGE,
    AuditSample,
    _preview,
    aggregate_audit,
    apply_verdicts,
    collect_previews,
    load_audit,
    load_exclusions,
    main,
    parse_verdicts,
    render_markdown,
    render_summary_markdown,
    render_verbose_markdown,
    resolve_lang_shards,
    select_audit_samples,
    select_audit_samples_by_rule,
    write_audit,
)


# --------------------------------------------------------------------------- #
# 辅助
# --------------------------------------------------------------------------- #
def _row(
    lang: str, rule: str, doc_id: str, *, level: str = "R2", excerpt: str = "code"
) -> dict:
    return {
        "rule": rule,
        "level": level,
        "doc_id": doc_id,
        "lang": lang,
        "repo_path": f"src/{doc_id}.py",
        "detail": "detail",
        "excerpt": excerpt,
    }


def _write_exclusions(directory: Path, name: str, rows: list[dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- #
# 合并
# --------------------------------------------------------------------------- #
def test_load_exclusions_is_recursive(tmp_path: Path) -> None:
    _write_exclusions(tmp_path / "_audit", "exclusions-00000.jsonl", [_row("python", "a", "p0")])
    _write_exclusions(
        tmp_path / "part-00001" / "_audit",
        "exclusions-00001.jsonl",
        [_row("cpp", "b", "c0")],
    )
    rows = load_exclusions(tmp_path)
    assert len(rows) == 2


def test_load_exclusions_skips_broken_lines(tmp_path: Path) -> None:
    path = tmp_path / "exclusions-00000.jsonl"
    path.write_text(
        json.dumps(_row("python", "a", "p0")) + "\n{broken json\n", encoding="utf-8"
    )
    rows = load_exclusions(tmp_path)
    assert len(rows) == 1


def test_load_exclusions_on_missing_dir(tmp_path: Path) -> None:
    assert load_exclusions(tmp_path / "nope") == []


# --------------------------------------------------------------------------- #
# 分层采样
# --------------------------------------------------------------------------- #
def _pool() -> list[dict]:
    rows: list[dict] = []
    for lang in ("python", "javascript", "cpp"):
        for rule in ("alpha_frac", "vendor_path", "py_stub_only"):
            rows.extend(_row(lang, rule, f"{lang}-{rule}-{index}") for index in range(15))
    return rows


def test_select_takes_per_language_quota() -> None:
    samples = select_audit_samples(_pool(), per_language=20)
    counts = {lang: sum(1 for s in samples if s.lang == lang) for lang in ("python", "javascript", "cpp")}
    assert counts == {"python": 20, "javascript": 20, "cpp": 20}
    assert len(samples) == 60 == 3 * DEFAULT_PER_LANGUAGE


def test_select_rotates_across_rules() -> None:
    """不能出现"20 条全是同一规则"的样本 —— 那样审计没有信息量。"""
    samples = select_audit_samples(_pool(), per_language=20)
    python_rules = [s.rule for s in samples if s.lang == "python"]
    assert set(python_rules) == {"alpha_frac", "vendor_path", "py_stub_only"}
    assert max(python_rules.count(rule) for rule in set(python_rules)) <= 8


def test_select_is_deterministic() -> None:
    first = select_audit_samples(_pool(), per_language=10, seed=7)
    second = select_audit_samples(_pool(), per_language=10, seed=7)
    assert [s.doc_id for s in first] == [s.doc_id for s in second]


def test_select_differs_with_other_seed_order_but_same_set() -> None:
    first = select_audit_samples(_pool(), per_language=10, seed=1)
    second = select_audit_samples(_pool(), per_language=10, seed=2)
    assert {s.doc_id for s in first} == {s.doc_id for s in second}


def test_select_handles_language_shortage() -> None:
    rows = [_row("cpp", "a", f"c{index}") for index in range(5)]
    samples = select_audit_samples(rows, per_language=20)
    assert len(samples) == 5, "供给不足时取全部，而不是报错或补空"


def test_select_ids_are_sequential() -> None:
    samples = select_audit_samples(_pool(), per_language=3)
    assert [s.sample_id for s in samples] == [f"A{index:03d}" for index in range(1, len(samples) + 1)]


def test_select_rejects_non_positive_quota() -> None:
    with pytest.raises(ValueError):
        select_audit_samples(_pool(), per_language=0)


def test_select_on_empty_input() -> None:
    assert select_audit_samples([]) == []


# --------------------------------------------------------------------------- #
# 出表
# --------------------------------------------------------------------------- #
def test_render_markdown_has_header_and_rows() -> None:
    samples = select_audit_samples(_pool(), per_language=2)
    markdown = render_markdown(samples)
    assert markdown.startswith("# Stage 1 误杀审计")
    assert "| # | 语言 | 级别 | 规则 |" in markdown
    assert markdown.count("\n| A") >= len(samples)
    assert f"共 {len(samples)} 条" in markdown


def test_render_markdown_escapes_pipes_and_newlines() -> None:
    sample = AuditSample(
        sample_id="A001",
        lang="python",
        level="R2",
        rule="alpha_frac",
        doc_id="d1",
        repo_path="a|b.py",
        detail="x|y",
        excerpt="line1\nline2 | pipe",
    )
    markdown = render_markdown([sample])
    row = next(line for line in markdown.splitlines() if line.startswith("| A001"))
    assert "line1 line2" in row
    assert "a\\|b.py" in row


def test_write_audit_creates_both_files(tmp_path: Path) -> None:
    samples = select_audit_samples(_pool(), per_language=2)
    md_path, jsonl_path = write_audit(samples, tmp_path)
    assert md_path.is_file() and jsonl_path.is_file()
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == len(samples)
    assert rows[0]["verdict"] == ""


def test_load_audit_round_trips(tmp_path: Path) -> None:
    samples = select_audit_samples(_pool(), per_language=2)
    samples[0].verdict = "fp"
    samples[0].note = "其实有用"
    _, jsonl_path = write_audit(samples, tmp_path)
    restored = load_audit(jsonl_path)
    assert restored[0].verdict == "fp"
    assert restored[0].note == "其实有用"
    assert restored[0].doc_id == samples[0].doc_id


def test_audit_sample_ignores_unknown_keys() -> None:
    sample = AuditSample.from_dict({"doc_id": "d", "lang": "cpp", "future_field": 1})
    assert sample.doc_id == "d"
    assert sample.lang == "cpp"


# --------------------------------------------------------------------------- #
# 回收判定
# --------------------------------------------------------------------------- #
def _judged(verdicts: list[tuple[str, str, str]]) -> list[AuditSample]:
    """Build samples from ``(lang, rule, verdict)`` triples."""
    return [
        AuditSample(
            sample_id=f"A{index:03d}",
            lang=lang,
            level="R2",
            rule=rule,
            doc_id=f"d{index}",
            verdict=verdict,
        )
        for index, (lang, rule, verdict) in enumerate(verdicts, start=1)
    ]


def test_aggregate_computes_false_positive_rate() -> None:
    samples = _judged(
        [("python", "a", "fp"), ("python", "a", "ok"), ("cpp", "b", "ok"), ("cpp", "b", "ok")]
    )
    summary = aggregate_audit(samples)
    assert summary.total == 4
    assert summary.judged == 4
    assert summary.false_positives == 1
    assert summary.false_positive_rate == 0.25
    assert summary.by_lang["python"]["fp"] == 1
    assert summary.by_lang["cpp"]["fp"] == 0


def test_aggregate_ignores_unjudged_rows() -> None:
    samples = _judged([("python", "a", "ok"), ("python", "a", ""), ("python", "a", "")])
    summary = aggregate_audit(samples)
    assert summary.total == 3
    assert summary.judged == 1, "未填写的样本不计入分母"
    assert summary.false_positive_rate == 0.0


def test_aggregate_flags_invalid_verdicts() -> None:
    samples = _judged([("python", "a", "maybe")])
    summary = aggregate_audit(samples)
    assert summary.judged == 0
    assert summary.invalid_verdicts == ["A001:maybe"]


def test_aggregate_on_empty_input() -> None:
    summary = aggregate_audit([])
    assert summary.total == 0
    assert summary.false_positive_rate == 0.0


def test_render_summary_mentions_pending_state() -> None:
    markdown = render_summary_markdown(aggregate_audit(_judged([("python", "a", "")])))
    assert "还没有任何判读记录" in markdown


def test_render_summary_reports_rates() -> None:
    summary = aggregate_audit(_judged([("python", "a", "fp"), ("cpp", "b", "ok")]))
    markdown = render_summary_markdown(summary)
    assert "误杀率：50.00%" in markdown
    assert "## 分语言" in markdown and "## 分规则" in markdown


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_build_then_aggregate(tmp_path: Path) -> None:
    _write_exclusions(tmp_path / "run" / "_audit", "exclusions-00000.jsonl", _pool()[:40])
    out = tmp_path / "audit"
    assert main(["build", str(tmp_path / "run"), "--out-dir", str(out), "--per-language", "5"]) == 0
    jsonl = out / "misclassification_audit.jsonl"
    assert jsonl.is_file()

    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
    for index, row in enumerate(rows):
        row["verdict"] = "fp" if index % 4 == 0 else "ok"
    jsonl.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )

    result = tmp_path / "result.md"
    assert main(["aggregate", str(jsonl), "--out", str(result)]) == 0
    assert "误杀率" in result.read_text(encoding="utf-8")


def test_cli_build_without_samples_exits_2(tmp_path: Path) -> None:
    assert main(["build", str(tmp_path), "--out-dir", str(tmp_path / "out")]) == 2


# --------------------------------------------------------------------------- #
# 判读版（带代码预览）与判定回填
# --------------------------------------------------------------------------- #
def _sample(sample_id: str, *, lang: str = "python", doc_id: str | None = None) -> AuditSample:
    return AuditSample(
        sample_id=sample_id,
        lang=lang,
        level="R2",
        rule="alpha_frac",
        doc_id=doc_id or f"python_00000_00000{sample_id[-1]}",
        repo_path="a/b.py",
        detail="alpha=0.1",
    )


def test_preview_limits_lines_and_chars() -> None:
    text = "\n".join(f"line{index}" for index in range(100))
    by_lines = _preview(text, max_lines=10, max_chars=10000)
    assert by_lines.count("\n") == 10  # 10 行 + 截断提示
    assert "仅显示前 10 行" in by_lines

    by_chars = _preview("x" * 500, max_lines=10, max_chars=50)
    assert "截断" in by_chars
    assert len(by_chars) < 120


def test_verbose_markdown_contains_section_and_verdict_lines() -> None:
    samples = [_sample("A001"), _sample("A002", lang="cpp")]
    markdown = render_verbose_markdown(samples, {"A001": "def f():\n    return 1"})
    assert "## A001 · python · R2 · alpha_frac" in markdown
    assert "```python" in markdown and "def f():" in markdown
    # 表头说明里也提到 `- 判定:`，所以只数模板行（行首即判定）
    assert markdown.count("\n- 判定: ") == 2
    assert "预览缺失" in markdown, "缺预览时要明确提示，而不是静默留空"


def test_parse_verdicts_accepts_ok_and_fp_with_noise() -> None:
    markdown = """
## A001 · python · R2 · alpha_frac
- 判定: OK
## A002 · cpp · R1 · vendor_path
- 判定: `fp`
- 备注: 这个文件其实有用
## A003 · python · R2 · alpha_frac
- 判定: 也许
"""
    parsed = parse_verdicts(markdown)
    assert parsed["A001"] == ("ok", "")
    assert parsed["A002"] == ("fp", "这个文件其实有用")
    assert parsed["A003"][0] == "", "非法判定值归空，不算已判读"


def test_parse_verdicts_before_any_section_is_ignored() -> None:
    assert parse_verdicts("- 判定: ok\n") == {}


def test_apply_verdicts_updates_and_counts() -> None:
    samples = [_sample("A001"), _sample("A002"), _sample("A003")]
    updated = apply_verdicts(samples, {"A001": ("fp", "note"), "A003": ("ok", "")})
    assert updated == 2
    assert samples[0].verdict == "fp" and samples[0].note == "note"
    assert samples[1].verdict == ""
    assert samples[2].verdict == "ok"


def test_collect_previews_locates_docs_by_doc_id(tmp_path: Path) -> None:
    from src.scale.schemas import hash_content
    from src.scale.sharded_io import commit_shard

    rows = []
    for index, body in enumerate(("def a():\n    return 1\n", "def b():\n    return 2\n")):
        rows.append(
            {
                "doc_id": f"python_00000_{index:06d}",
                "lang": "python",
                "content": body,
                "repo_name": "acme/r",
                "repo_path": f"src/m{index}.py",
                "license": "mit",
                "size_bytes": len(body.encode()),
                "content_sha256": hash_content(body),
                "ast_metrics_json": "{}",
                "quality_score": float("nan"),
                "cluster_id": None,
            }
        )
    commit_shard(tmp_path, 0, rows)

    samples = [
        _sample("A001", doc_id="python_00000_000000"),
        _sample("A002", doc_id="python_00000_000001"),
        _sample("A003", doc_id="python_00007_000000"),  # 不存在的分片
    ]
    previews = collect_previews(tmp_path, samples)
    assert "def a()" in previews["A001"]
    assert "def b()" in previews["A002"]
    assert "A003" not in previews


def test_cli_expand_then_apply_verdicts(tmp_path: Path) -> None:
    from src.scale.schemas import hash_content
    from src.scale.sharded_io import commit_shard

    body = "def a():\n    return 1\n"
    commit_shard(
        tmp_path / "stage0",
        0,
        [
            {
                "doc_id": f"python_00000_{index:06d}",
                "lang": "python",
                "content": body,
                "repo_name": "acme/r",
                "repo_path": f"src/m{index}.py",
                "license": "mit",
                "size_bytes": len(body.encode()),
                "content_sha256": hash_content(body),
                "ast_metrics_json": "{}",
                "quality_score": float("nan"),
                "cluster_id": None,
            }
            for index in range(2)
        ],
    )
    samples = [
        _sample("A001", doc_id="python_00000_000000"),
        _sample("A002", doc_id="python_00000_000001"),
    ]
    _, jsonl = write_audit(samples, tmp_path / "audit")

    verbose = tmp_path / "verbose.md"
    assert (
        main(
            [
                "expand",
                str(tmp_path / "stage0"),
                str(jsonl),
                "--out",
                str(verbose),
                "--max-lines",
                "10",
            ]
        )
        == 0
    )
    text = verbose.read_text(encoding="utf-8")
    assert "def a()" in text

    filled = text.replace("## A001", "## A001").replace(
        "- 判定: \n- 备注: \n", "- 判定: fp\n- 备注: 误杀\n", 1
    )
    verbose.write_text(filled, encoding="utf-8")

    assert main(["apply-verdicts", str(verbose), str(jsonl)]) == 0
    restored = load_audit(jsonl)
    assert restored[0].verdict == "fp"
    assert restored[0].note == "误杀"
    assert restored[1].verdict == ""


def test_cli_aggregate_after_apply_reports_rate(tmp_path: Path) -> None:
    samples = [_sample("A001"), _sample("A002")]
    _, jsonl = write_audit(samples, tmp_path)
    for index, row in enumerate(load_audit(jsonl)):
        row.verdict = "fp" if index == 0 else "ok"
        samples[index] = row
    _, jsonl = write_audit(samples, tmp_path)
    out = tmp_path / "summary.md"
    assert main(["aggregate", str(jsonl), "--out", str(out)]) == 0
    assert "误杀率：50.00%" in out.read_text(encoding="utf-8")


def test_resolve_lang_shards_handles_per_language_numbering(tmp_path: Path) -> None:
    """doc_id 的分片号按语言计，全局文件按语言顺序编号 —— 必须能对上。"""
    from src.scale.schemas import hash_content
    from src.scale.sharded_io import commit_shard

    def rows(lang: str) -> list[dict]:
        body = f"def f_{lang}():\n    return 1\n"
        return [
            {
                "doc_id": f"{lang}_00000_00000{index}",
                "lang": lang,
                "content": body,
                "repo_name": "acme/r",
                "repo_path": f"src/{lang}{index}.py",
                "license": "mit",
                "size_bytes": len(body.encode()),
                "content_sha256": hash_content(body),
                "ast_metrics_json": "{}",
                "quality_score": float("nan"),
                "cluster_id": None,
            }
            for index in range(2)
        ]

    commit_shard(tmp_path, 0, rows("python"))   # 全局 0
    commit_shard(tmp_path, 1, rows("python"))   # 全局 1
    commit_shard(tmp_path, 2, rows("cpp"))      # 全局 2，但语义上是 cpp 的第 0 片

    mapping = resolve_lang_shards(tmp_path)
    assert mapping[("python", 0)].name == "shard_00000.parquet"
    assert mapping[("python", 1)].name == "shard_00001.parquet"
    assert mapping[("cpp", 0)].name == "shard_00002.parquet", "cpp 的第 0 片是全局第 2 片"

    sample = _sample("A001", lang="cpp", doc_id="cpp_00000_000000")
    previews = collect_previews(tmp_path, [sample])
    assert "f_cpp" in previews["A001"], "不能读到别的语言的文档"


def test_verbose_markdown_escapes_inner_backticks() -> None:
    """预览里含三反引号时，围栏必须加长，否则 Markdown 结构会被提前闭合。"""
    samples = [_sample("A001")]
    markdown = render_verbose_markdown(samples, {"A001": 'doc = """```py\nx\n```"""'})
    assert "````python" in markdown, "应使用更长的围栏"
    assert markdown.count("````python") == 1


def test_parse_verdicts_ignores_lines_inside_fenced_code() -> None:
    """代码块里的 `## A999` / `- 判定:` 不是判读指令，必须被跳过。"""
    fence = "`" * 3
    markdown = (
        "\n## A001 · python · R2 · alpha_frac\n\n"
        f"{fence}python\n"
        "## A999 looks like a heading\n"
        "- 判定: fp\n"
        f"{fence}\n\n"
        "- 判定: ok\n"
    )
    parsed = parse_verdicts(markdown)
    assert parsed["A001"] == ("ok", ""), "围栏内的判定不能覆盖真实判定"
    assert "A999" not in parsed


# --------------------------------------------------------------------------- #
# 按规则分层采样（用于调阈值）
# --------------------------------------------------------------------------- #
def test_by_rule_takes_quota_per_rule() -> None:
    rows: list[dict] = []
    for rule in ("r_syntax", "r_dup", "r_vendor"):
        for lang in ("python", "cpp"):
            rows.extend(
                _row(lang, rule, f"{lang}-{rule}-{index}") for index in range(30)
            )
    samples = select_audit_samples_by_rule(rows, per_rule=10)
    from collections import Counter

    counts = Counter(sample.rule for sample in samples)
    assert counts == {"r_syntax": 10, "r_dup": 10, "r_vendor": 10}


def test_by_rule_rotates_languages() -> None:
    rows = [_row("python", "r1", f"p{index}") for index in range(20)]
    rows += [_row("cpp", "r1", f"c{index}") for index in range(20)]
    samples = select_audit_samples_by_rule(rows, per_rule=10)
    langs = [sample.lang for sample in samples]
    assert langs.count("python") == 5
    assert langs.count("cpp") == 5


def test_by_rule_filters_requested_rules() -> None:
    rows = [_row("python", "keep", "a"), _row("python", "drop", "b")]
    samples = select_audit_samples_by_rule(rows, per_rule=5, rules=["keep"])
    assert {sample.rule for sample in samples} == {"keep"}


def test_by_rule_handles_short_supply_and_ids() -> None:
    rows = [_row("python", "r1", "a"), _row("python", "r1", "b")]
    samples = select_audit_samples_by_rule(rows, per_rule=10)
    assert len(samples) == 2
    assert [s.sample_id for s in samples] == ["B001", "B002"]


def test_by_rule_is_deterministic_and_rejects_bad_quota() -> None:
    rows = [_row("python", "r1", f"d{index}") for index in range(20)]
    first = select_audit_samples_by_rule(rows, per_rule=5, seed=3)
    second = select_audit_samples_by_rule(rows, per_rule=5, seed=3)
    assert [s.doc_id for s in first] == [s.doc_id for s in second]
    with pytest.raises(ValueError):
        select_audit_samples_by_rule(rows, per_rule=0)


def test_cli_build_per_rule(tmp_path: Path) -> None:
    _write_exclusions(
        tmp_path / "run",
        "exclusions-00000.jsonl",
        [_row("python", "r_syntax", f"s{index}") for index in range(5)]
        + [_row("cpp", "r_dup", f"d{index}") for index in range(5)],
    )
    out = tmp_path / "out"
    assert (
        main(
            [
                "build",
                str(tmp_path / "run"),
                "--out-dir",
                str(out),
                "--per-rule",
                "3",
            ]
        )
        == 0
    )
    rows = [json.loads(line) for line in (out / "misclassification_audit.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 6, "两条规则各 3 条"
    assert {row["rule"] for row in rows} == {"r_syntax", "r_dup"}


def test_parse_verdicts_accepts_other_id_prefixes() -> None:
    """按规则定向采样用的是 B001 前缀，解析器不能只认 A。"""
    markdown = """
## B001 · cpp · R5 · dup_5gram_ratio
- 判定: fp
## B002 · python · R4 · tree_sitter_error_ratio
- 判定: ok
"""
    parsed = parse_verdicts(markdown)
    assert parsed["B001"] == ("fp", "")
    assert parsed["B002"] == ("ok", "")
