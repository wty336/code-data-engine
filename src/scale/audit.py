"""误杀审计：把 Stage 1 的淘汰样本整理成可人工判读的表（规范 §1.2 验收项 2 末句）。

为什么需要它
------------
规范的验收要求是「**60 条（每语言 20 条）人工抽检误杀率报告**」。`ExclusionSink`
已经按规则做了蓄水池采样，但它**每个 rank 写一个文件**（`exclusions-00000.jsonl` …），
而且不保证跨语言、跨规则的配额 —— 直接拿去判读会得到"20 条全是 vendor_path"这种
没有信息量的样本。

本模块做三件事：

1. **合并**：递归收集所有 `exclusions-*.jsonl`；
2. **分层采样**：按语言各取 20 条，且在语言内部**按规则轮转**取，保证覆盖多种淘汰原因
   （同一规则最多连续出现一次，避免单一规则刷屏）；
3. **出表**：生成 Markdown 判读表 + 可机读的 JSONL；人工填完 `verdict` 后，`aggregate`
   算出分语言/分规则的误杀率。

判定口径
--------
判读时只需回答一个问题：**这份文档"应该"被淘汰吗？**

* ``verdict = "ok"``  —— 淘汰正确（确实是垃圾/重复/含密钥）
* ``verdict = "fp"``  —— **误杀**（这份代码其实是有价值的训练数据）

误杀率 = ``fp / (ok + fp)``。未填写的样本不计入分母，所以可以分批判读。
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: 每种语言要抽的条数（规范要求 20 → 三语言共 60）。
DEFAULT_PER_LANGUAGE = 20

#: 可接受的判定值。
VERDICT_OK = "ok"
VERDICT_FALSE_POSITIVE = "fp"
VALID_VERDICTS: frozenset[str] = frozenset({VERDICT_OK, VERDICT_FALSE_POSITIVE})

EXCLUSION_GLOB = "exclusions-*.jsonl"

#: 判读表里每条样本携带的字段（顺序即 Markdown 列序）。
SAMPLE_FIELDS: tuple[str, ...] = (
    "sample_id",
    "lang",
    "level",
    "rule",
    "doc_id",
    "repo_path",
    "detail",
    "excerpt",
    "verdict",
    "note",
)


@dataclass
class AuditSample:
    """One excluded document offered for manual judgement."""

    sample_id: str
    lang: str
    level: str
    rule: str
    doc_id: str
    repo_path: str = ""
    detail: str = ""
    excerpt: str = ""
    verdict: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON-safe row (``SAMPLE_FIELDS`` order)."""
        return {name: getattr(self, name) for name in SAMPLE_FIELDS}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AuditSample:
        """Rebuild from a JSONL row, ignoring unknown keys."""
        known = {name: payload.get(name, "") for name in SAMPLE_FIELDS}
        for name in ("lang", "level", "rule", "doc_id", "repo_path", "detail", "excerpt"):
            known[name] = str(known[name] or "")
        known["verdict"] = str(known["verdict"] or "").strip().lower()
        known["note"] = str(known["note"] or "")
        return cls(**known)


# --------------------------------------------------------------------------- #
# 合并
# --------------------------------------------------------------------------- #
def load_exclusions(*roots: Path) -> list[dict[str, Any]]:
    """Collect every ``exclusions-*.jsonl`` row under ``roots``.

    递归查找，因此既可以传 Stage 1 的输出目录（内含 `_audit/`），也可以直接传
    审计目录。解析失败的行跳过 —— 判读素材不值得因为一行坏 JSON 整体失败。
    """
    rows: list[dict[str, Any]] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob(EXCLUSION_GLOB)):
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rows.append(json.loads(line))
                        except json.JSONDecodeError:
                            continue
            except OSError:
                continue
    return rows


# --------------------------------------------------------------------------- #
# 分层采样
# --------------------------------------------------------------------------- #
def select_audit_samples(
    rows: Iterable[dict[str, Any]],
    *,
    per_language: int = DEFAULT_PER_LANGUAGE,
    seed: int = 42,
) -> list[AuditSample]:
    """Pick ``per_language`` samples per language, rotating across rules.

    语言内部按规则轮转而不是随机抽：随机抽在长尾规则上会欠采样，而误杀往往正是
    集中在少数"看起来该淘汰"的规则上（例如 `py_stub_only`、`cpp_copyright_only`）。
    轮转保证每种规则都有机会出现，同时用固定种子让结果可复现。
    """
    if per_language <= 0:
        raise ValueError(f"per_language must be positive, got {per_language}")

    by_lang: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        lang = str(row.get("lang") or "unknown")
        rule = str(row.get("rule") or "unknown")
        by_lang[lang][rule].append(row)

    rng = random.Random(seed)
    picked: list[AuditSample] = []
    for lang in sorted(by_lang):
        buckets = by_lang[lang]
        for rule in buckets:
            buckets[rule].sort(key=lambda item: str(item.get("doc_id", "")))
        ordered_rules = sorted(buckets)
        positions = dict.fromkeys(ordered_rules, 0)
        group: list[AuditSample] = []
        while len(group) < per_language:
            progress = False
            for rule in ordered_rules:
                if len(group) >= per_language:
                    break
                position = positions[rule]
                if position >= len(buckets[rule]):
                    continue
                row = buckets[rule][position]
                positions[rule] = position + 1
                progress = True
                group.append(
                    AuditSample(
                        sample_id="",
                        lang=lang,
                        level=str(row.get("level") or ""),
                        rule=rule,
                        doc_id=str(row.get("doc_id") or ""),
                        repo_path=str(row.get("repo_path") or ""),
                        detail=str(row.get("detail") or ""),
                        excerpt=str(row.get("excerpt") or ""),
                    )
                )
            if not progress:
                break
        # 同一语言内部打散，避免判读者按规则顺序产生预期偏差；种子固定 -> 可复现
        rng.shuffle(group)
        picked.extend(group)

    # 重新编号，保证输出稳定且与语言无关
    for index, sample in enumerate(picked, start=1):
        sample.sample_id = f"A{index:03d}"
    return picked


def select_audit_samples_by_rule(
    rows: Iterable[dict[str, Any]],
    *,
    per_rule: int = 40,
    rules: Iterable[str] | None = None,
    seed: int = 42,
) -> list[AuditSample]:
    """Pick ``per_rule`` samples for each requested rule, rotating across languages.

    语言分层（:func:`select_audit_samples`）适合回答「整体误杀率」；要判断**某条规则的
    阈值是否合理**时，必须按规则定向采样 —— 否则一条低频规则可能在 60 条里只出现 2 次，
    据此调阈值等于拍脑袋。

    规则内部按语言轮转，避免某条规则的样本全来自单一语言。
    """
    if per_rule <= 0:
        raise ValueError(f"per_rule must be positive, got {per_rule}")
    wanted = {rule for rule in rules} if rules is not None else None

    by_rule: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        rule = str(row.get("rule") or "unknown")
        if wanted is not None and rule not in wanted:
            continue
        by_rule[rule][str(row.get("lang") or "unknown")].append(row)

    rng = random.Random(seed)
    picked: list[AuditSample] = []
    for rule in sorted(by_rule):
        buckets = by_rule[rule]
        for lang in buckets:
            buckets[lang].sort(key=lambda item: str(item.get("doc_id", "")))
        ordered_langs = sorted(buckets)
        positions = dict.fromkeys(ordered_langs, 0)
        group: list[AuditSample] = []
        while len(group) < per_rule:
            progress = False
            for lang in ordered_langs:
                if len(group) >= per_rule:
                    break
                position = positions[lang]
                if position >= len(buckets[lang]):
                    continue
                row = buckets[lang][position]
                positions[lang] = position + 1
                progress = True
                group.append(
                    AuditSample(
                        sample_id="",
                        lang=lang,
                        level=str(row.get("level") or ""),
                        rule=rule,
                        doc_id=str(row.get("doc_id") or ""),
                        repo_path=str(row.get("repo_path") or ""),
                        detail=str(row.get("detail") or ""),
                        excerpt=str(row.get("excerpt") or ""),
                    )
                )
            if not progress:
                break
        rng.shuffle(group)
        picked.extend(group)

    for index, sample in enumerate(picked, start=1):
        sample.sample_id = f"B{index:03d}"
    return picked


# --------------------------------------------------------------------------- #
# 出表
# --------------------------------------------------------------------------- #
def render_markdown(samples: list[AuditSample], *, title: str = "Stage 1 误杀审计") -> str:
    """Render a human-judgeable Markdown table.

    摘录经过 `ExclusionSink` 的脱敏处理，且这里再把换行/竖线转义，避免撑破表格。
    """
    lines = [
        f"# {title}",
        "",
        "判读口径：这份文档**应该**被淘汰吗？`ok` = 淘汰正确，`fp` = **误杀**。",
        "填完后运行 `python -m src.scale.audit aggregate <本文件对应的 .jsonl>` 算误杀率。",
        "",
        "| # | 语言 | 级别 | 规则 | doc_id | repo_path | 触发详情 | 摘录 | 判定 | 备注 |",
        "| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |",
    ]
    for sample in samples:
        excerpt = (
            sample.excerpt.replace("\n", " ").replace("|", "\\|").strip()[:110]
        )
        detail = (sample.detail or "").replace("|", "\\|")[:60]
        repo_path = (sample.repo_path or "").replace("|", "\\|")
        lines.append(
            "| {sid} | {lang} | {level} | {rule} | {doc} | {path} | {detail} | {excerpt} | {verdict} | {note} |".format(
                sid=sample.sample_id,
                lang=sample.lang,
                level=sample.level,
                rule=sample.rule,
                doc=sample.doc_id,
                path=repo_path,
                detail=detail,
                excerpt=excerpt,
                verdict=sample.verdict or " ",
                note=sample.note or " ",
            )
        )
    lines.append("")
    lines.append(f"共 {len(samples)} 条。")
    return "\n".join(lines) + "\n"


def write_audit(
    samples: list[AuditSample],
    output_dir: Path,
    *,
    markdown_name: str = "misclassification_audit.md",
    jsonl_name: str = "misclassification_audit.jsonl",
) -> tuple[Path, Path]:
    """Write both the Markdown table and the machine-readable JSONL."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / markdown_name
    jsonl_path = output_dir / jsonl_name
    md_path.write_text(render_markdown(samples), encoding="utf-8")
    jsonl_path.write_text(
        "\n".join(json.dumps(sample.as_dict(), ensure_ascii=False) for sample in samples)
        + ("\n" if samples else ""),
        encoding="utf-8",
    )
    return md_path, jsonl_path


def load_audit(path: Path) -> list[AuditSample]:
    """Read an audit JSONL back (verdicts included)."""
    samples: list[AuditSample] = []
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                samples.append(AuditSample.from_dict(json.loads(line)))
    return samples


# --------------------------------------------------------------------------- #
# 回收判定
# --------------------------------------------------------------------------- #
@dataclass
class AuditSummary:
    """Aggregated false-positive statistics."""

    total: int = 0
    judged: int = 0
    false_positives: int = 0
    by_lang: dict[str, dict[str, int]] = field(default_factory=dict)
    by_rule: dict[str, dict[str, int]] = field(default_factory=dict)
    by_level: dict[str, dict[str, int]] = field(default_factory=dict)
    invalid_verdicts: list[str] = field(default_factory=list)

    @property
    def false_positive_rate(self) -> float:
        """``fp / judged`` (0.0 when nothing has been judged yet)."""
        return round(self.false_positives / self.judged, 6) if self.judged else 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-safe view for report 01."""
        return {
            "total": self.total,
            "judged": self.judged,
            "false_positives": self.false_positives,
            "false_positive_rate": self.false_positive_rate,
            "by_lang": self.by_lang,
            "by_rule": self.by_rule,
            "by_level": self.by_level,
            "invalid_verdicts": self.invalid_verdicts,
        }


def _bump(bucket: dict[str, dict[str, int]], key: str, verdict: str) -> None:
    entry = bucket.setdefault(key, {"judged": 0, "fp": 0, "ok": 0})
    entry["judged"] += 1
    entry[verdict] += 1


def aggregate_audit(samples: Iterable[AuditSample]) -> AuditSummary:
    """Compute overall / per-language / per-rule / per-level false-positive rates.

    Rows whose ``verdict`` is neither ``ok`` nor ``fp`` are counted in ``total`` but
    excluded from ``judged`` — so a half-finished audit still yields a valid rate over
    the part that *was* judged.
    """
    summary = AuditSummary()
    by_lang: dict[str, dict[str, int]] = {}
    by_rule: dict[str, dict[str, int]] = {}
    by_level: dict[str, dict[str, int]] = {}

    for sample in samples:
        summary.total += 1
        verdict = (sample.verdict or "").strip().lower()
        if verdict not in VALID_VERDICTS:
            if verdict:
                summary.invalid_verdicts.append(f"{sample.sample_id}:{verdict}")
            continue
        summary.judged += 1
        if verdict == VERDICT_FALSE_POSITIVE:
            summary.false_positives += 1
        _bump(by_lang, sample.lang, verdict)
        _bump(by_rule, sample.rule, verdict)
        _bump(by_level, sample.level, verdict)

    summary.by_lang = by_lang
    summary.by_rule = by_rule
    summary.by_level = by_level
    return summary


def _rates(bucket: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    """Attach a ``fp_rate`` to every bucket entry for reporting."""
    return {
        key: {**entry, "fp_rate": round(entry["fp"] / entry["judged"], 6) if entry["judged"] else 0.0}
        for key, entry in bucket.items()
    }


def render_summary_markdown(summary: AuditSummary) -> str:
    """Render the false-positive report as Markdown (report 01 的一段)."""
    lines = [
        "# 误杀审计结果",
        "",
        f"- 样本总数：**{summary.total}**",
        f"- 已判读：**{summary.judged}**",
        f"- 误杀：**{summary.false_positives}**",
        f"- **误杀率：{summary.false_positive_rate:.2%}**",
        "",
    ]
    if summary.judged == 0:
        lines.append("> 还没有任何判读记录：填完表格的 `verdict` 列（`ok` / `fp`）后再聚合。")
        return "\n".join(lines) + "\n"

    for title, bucket in (
        ("分语言", summary.by_lang),
        ("分规则", summary.by_rule),
        ("分级别", summary.by_level),
    ):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| 键 | 已判读 | 误杀 | 误杀率 |")
        lines.append("| :-- | --: | --: | --: |")
        for key, entry in _rates(bucket).items():
            lines.append(
                f"| {key} | {entry['judged']} | {entry['fp']} | {entry['fp_rate']:.2%} |"
            )
        lines.append("")
    if summary.invalid_verdicts:
        lines.append(f"> ⚠️ 有 {len(summary.invalid_verdicts)} 条判定值非法（只接受 `ok` / `fp`）：")
        lines.append("")
        for item in summary.invalid_verdicts[:20]:
            lines.append(f"> - {item}")
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 判读版：带完整代码预览 + 可回填判定
# --------------------------------------------------------------------------- #
#: `doc_id` 的形态是 ``{lang}_{shard:05d}_{row:06d}``，据此可直接定位到 stage0 分片。
_DOC_ID_RE = re.compile(r"^(?P<lang>[A-Za-z+]+)_(?P<shard>\d{5})_(?P<row>\d{6})$")

#: 预览默认保留的行数与字符上限。
DEFAULT_PREVIEW_LINES = 60
DEFAULT_PREVIEW_CHARS = 6000


def _preview(text: str, *, max_lines: int, max_chars: int) -> str:
    """Return a leading slice of ``text`` suitable for human judgement."""
    lines = text.splitlines()[:max_lines]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[:max_chars] + "\n... (截断)"
    elif len(text.splitlines()) > max_lines:
        joined += f"\n... (仅显示前 {max_lines} 行)"
    return joined


def resolve_lang_shards(input_dir: Path) -> dict[tuple[str, int], Path]:
    """Map ``(lang, per-language shard index)`` → the actual shard file.

    ``doc_id`` 里的分片号是**按语言**计的（`cpp_00000_...` 指 cpp 的第 0 片），而输出目录
    里的文件是**全局**编号（python 0–23、javascript 24–43、cpp 44–59）。直接拿 doc_id 的
    分片号当全局下标会读到**别的语言**的文档 —— 实测踩到：cpp 样本预览出 Django 代码。

    这里按文件顺序扫描每个分片的首行 `lang` 值，为每种语言独立计数，得到真实映射。
    只读 `lang` 一列（字典编码，开销极小）。
    """
    import pyarrow.parquet as pq

    mapping: dict[tuple[str, int], Path] = {}
    counters: dict[str, int] = defaultdict(int)
    for path in sorted(Path(input_dir).glob("shard_*.parquet")):
        column = pq.read_table(path, columns=["lang"]).column("lang")
        if len(column) == 0:
            continue
        lang = str(column[0].as_py())
        mapping[(lang, counters[lang])] = path
        counters[lang] += 1
    return mapping


def collect_previews(
    input_dir: Path,
    samples: Iterable[AuditSample],
    *,
    max_lines: int = DEFAULT_PREVIEW_LINES,
    max_chars: int = DEFAULT_PREVIEW_CHARS,
) -> dict[str, str]:
    """Fetch a code preview for each sample from the **Stage 0** (pre-clean) shards.

    判读必须看**原始文档**：被淘汰的文档在 Stage 1 输出里不存在，只有 Stage 0 还留着它。
    利用 ``doc_id`` 里的 ``(lang, shard, row)`` 直接定位分片，按需只读被引用到的分片，
    而不是扫全量。
    """
    import pyarrow.parquet as pq


    wanted: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for sample in samples:
        match = _DOC_ID_RE.match(sample.doc_id)
        if match is None:
            continue
        wanted[(match.group("lang"), int(match.group("shard")))].append(
            (int(match.group("row")), sample.sample_id)
        )

    shard_map = resolve_lang_shards(Path(input_dir))
    previews: dict[str, str] = {}
    for key, items in sorted(wanted.items()):
        path = shard_map.get(key)
        if path is None or not path.is_file():
            continue
        column = pq.read_table(path, columns=["content"]).column("content")
        for row, sample_id in items:
            if 0 <= row < len(column):
                previews[sample_id] = _preview(
                    column[row].as_py(), max_lines=max_lines, max_chars=max_chars
                )
    return previews


def render_verbose_markdown(
    samples: Iterable[AuditSample],
    previews: dict[str, str],
    *,
    title: str = "Stage 1 误杀审计（判读版）",
) -> str:
    """Render one section per sample with a full code preview and a verdict line.

    表格版（`render_markdown`）只适合快速浏览；真正判读需要看到代码本体，因此这里给出
    每条样本的独立小节与围栏代码块，并把判定写成**可回填的一行**
    （``- 判定: ok`` / ``- 判定: fp``），供 :func:`parse_verdicts` 二次解析。
    """
    lines = [
        f"# {title}",
        "",
        "判读口径：**这份文档应该被淘汰吗？**",
        "",
        "- `ok` —— 淘汰正确（确实是垃圾 / 重复 / 含密钥 / 无有效代码）",
        "- `fp` —— **误杀**（这份代码其实是有价值的训练数据）",
        "",
        "填写方式：把每条下面的 `- 判定:` 改成 `- 判定: ok` 或 `- 判定: fp`（可选 `- 备注:`）。",
        "全部填完后运行：",
        "",
        "```bash",
        "python -m src.scale.audit apply-verdicts <本文件> <对应的 .jsonl>",
        "python -m src.scale.audit aggregate <对应的 .jsonl>",
        "```",
        "",
        "---",
        "",
    ]
    for sample in samples:
        preview = previews.get(sample.sample_id, "（预览缺失：找不到对应分片）")
        # 预览里若含三反引号（例如代码字符串里嵌了 markdown），会提前闭合围栏，
        # 因此按需要加长围栏（markdown 允许 4 个及以上反引号）。
        fence = "```"
        while fence in preview:
            fence += "`"
        lines.extend(
            [
                f"## {sample.sample_id} · {sample.lang} · {sample.level} · {sample.rule}",
                "",
                f"- doc_id: `{sample.doc_id}`",
                f"- repo_path: `{sample.repo_path}`",
                f"- 触发详情: `{sample.detail}`",
                "",
                f"{fence}{sample.lang}",
                preview,
                fence,
                "",
                "- 判定: ",
                "- 备注: ",
                "",
                "---",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


_VERDICT_LINE_RE = re.compile(r"^\s*-\s*判定\s*[:：]\s*(?P<value>.*)$")
_NOTE_LINE_RE = re.compile(r"^\s*-\s*备注\s*[:：]\s*(?P<value>.*)$")
_SECTION_RE = re.compile(r"^##\s+(?P<sid>[A-Za-z]\d{3})\s*·")


def parse_verdicts(markdown: str) -> dict[str, tuple[str, str]]:
    """Parse a filled-in verbose markdown; return ``{sample_id: (verdict, note)}``.

    只接受 ``ok`` / ``fp``（大小写、反引号、空白都容错）。判读时顺手写的其它文字会被
    忽略而不是报错 —— 人工填表不该因为多打一个句号就整体失败。
    """
    current: str | None = None
    found: dict[str, tuple[str, str]] = {}
    in_code = False
    for line in markdown.splitlines():
        # 围栏代码块内的内容一律不解析：代码里可能出现 `- 判定:` 或 `## A123`，
        # 它们不是判读指令。
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        section = _SECTION_RE.match(line)
        if section:
            current = section.group("sid")
            continue
        if current is None:
            continue
        verdict_match = _VERDICT_LINE_RE.match(line)
        if verdict_match:
            value = verdict_match.group("value").strip().strip("`").strip().lower()
            note = found.get(current, ("", ""))[1]
            found[current] = (value if value in VALID_VERDICTS else "", note)
            continue
        note_match = _NOTE_LINE_RE.match(line)
        if note_match:
            verdict = found.get(current, ("", ""))[0]
            found[current] = (verdict, note_match.group("value").strip())
    return found


def apply_verdicts(samples: list[AuditSample], verdicts: dict[str, tuple[str, str]]) -> int:
    """Write parsed verdicts back onto ``samples``; return how many were updated."""
    updated = 0
    for sample in samples:
        if sample.sample_id not in verdicts:
            continue
        verdict, note = verdicts[sample.sample_id]
        changed = False
        if verdict and verdict != sample.verdict:
            sample.verdict = verdict
            changed = True
        if note:
            sample.note = note
            changed = True
        updated += int(changed)
    return updated


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """CLI: ``build`` 从淘汰样本生成判读表，``aggregate`` 回收判定算误杀率。"""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="audit",
        description="Stage 1 误杀审计：生成人工判读表 / 汇总误杀率。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    expand = sub.add_parser("expand", help="生成带完整代码预览的判读版 Markdown")
    expand.add_argument("stage0_dir", type=Path, help="Stage 0（未清洗）分片目录")
    expand.add_argument("audit_jsonl", type=Path, help="build 生成的 .jsonl")
    expand.add_argument("--out", type=Path, required=True, help="判读版 Markdown 输出路径")
    expand.add_argument("--max-lines", type=int, default=DEFAULT_PREVIEW_LINES)
    expand.add_argument("--max-chars", type=int, default=DEFAULT_PREVIEW_CHARS)

    apply = sub.add_parser("apply-verdicts", help="把判读版里填好的判定回填进 .jsonl")
    apply.add_argument("verbose_md", type=Path)
    apply.add_argument("audit_jsonl", type=Path)

    build = sub.add_parser("build", help="从 exclusions-*.jsonl 生成判读表")
    build.add_argument("roots", nargs="+", type=Path, help="Stage 1 输出目录（可多个）")
    build.add_argument("--out-dir", type=Path, required=True, help="判读表输出目录")
    build.add_argument("--per-language", type=int, default=DEFAULT_PER_LANGUAGE)
    build.add_argument(
        "--per-rule",
        type=int,
        help="按规则分层采样：每条规则抽 N 条（给出此项时忽略 --per-language）",
    )
    build.add_argument(
        "--rules",
        help="只针对这些规则采样（逗号分隔），缺省为全部规则",
    )
    build.add_argument("--seed", type=int, default=42)

    agg = sub.add_parser("aggregate", help="汇总已填写的判定")
    agg.add_argument("audit_jsonl", type=Path)
    agg.add_argument("--out", type=Path, help="结果 Markdown 输出路径")

    args = parser.parse_args(argv)

    if args.command == "build":
        rows = load_exclusions(*args.roots)
        if not rows:
            print("没有找到任何淘汰样本（exclusions-*.jsonl 为空）", file=sys.stderr)
            return 2
        if args.per_rule:
            rules = [item.strip() for item in args.rules.split(",")] if args.rules else None
            samples = select_audit_samples_by_rule(
                rows, per_rule=args.per_rule, rules=rules, seed=args.seed
            )
        else:
            samples = select_audit_samples(
                rows, per_language=args.per_language, seed=args.seed
            )
        md_path, jsonl_path = write_audit(samples, args.out_dir)
        counts = Counter(sample.lang for sample in samples)
        print(f"淘汰样本 {len(rows)} 条 → 抽取 {len(samples)} 条 {dict(counts)}")
        print(f"判读表：{md_path}")
        print(f"机读文件：{jsonl_path}")
        return 0

    if args.command == "expand":
        samples = load_audit(args.audit_jsonl)
        previews = collect_previews(
            args.stage0_dir, samples, max_lines=args.max_lines, max_chars=args.max_chars
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            render_verbose_markdown(samples, previews), encoding="utf-8"
        )
        missing = len(samples) - len(previews)
        print(f"判读版已生成：{args.out}（{len(samples)} 条，预览缺失 {missing} 条）")
        return 0

    if args.command == "apply-verdicts":
        samples = load_audit(args.audit_jsonl)
        verdicts = parse_verdicts(args.verbose_md.read_text(encoding="utf-8"))
        updated = apply_verdicts(samples, verdicts)
        write_audit(samples, args.audit_jsonl.parent, markdown_name="misclassification_audit.md")
        filled = sum(1 for sample in samples if sample.verdict in VALID_VERDICTS)
        print(f"回填 {updated} 条；已判定 {filled}/{len(samples)}")
        return 0

    samples = load_audit(args.audit_jsonl)
    summary = aggregate_audit(samples)
    markdown = render_summary_markdown(summary)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown, encoding="utf-8")
        print(f"结果写入 {args.out}")
    else:
        print(markdown)
    return 0


__all__ = [
    "DEFAULT_PER_LANGUAGE",
    "EXCLUSION_GLOB",
    "SAMPLE_FIELDS",
    "VALID_VERDICTS",
    "VERDICT_FALSE_POSITIVE",
    "VERDICT_OK",
    "AuditSample",
    "AuditSummary",
    "aggregate_audit",
    "apply_verdicts",
    "collect_previews",
    "load_audit",
    "load_exclusions",
    "parse_verdicts",
    "render_markdown",
    "render_summary_markdown",
    "render_verbose_markdown",
    "resolve_lang_shards",
    "select_audit_samples",
    "select_audit_samples_by_rule",
    "write_audit",
]


if __name__ == "__main__":
    raise SystemExit(main())
