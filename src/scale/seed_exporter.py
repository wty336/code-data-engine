"""Stage 4B：高分 Python 种子导出，对齐 V1 `CodeSample`（规范 §3.6、约束 C3/C4）。

目标
----
从最终语料里抽出 **20,000 条**独立、完整、可读的 Python 函数/类，作为 V1 后训练引擎
（`src/curation/` → `src/synthesis/`）的种子池。字段严格对齐
[`src/common/schemas.py::CodeSample`](../../common/schemas.py)，
``meta`` 里带 `repo_name / repo_path / ast_complexity / cluster_id / decontam_max_sim`。

两条硬约束
----------
**C3（簇号）**：``scored/`` 里的 ``cluster_id`` 恒为 null，簇号只在 ``l3/*/kept_ids.jsonl``。
本模块一律通过 :mod:`src.scale.final_corpus` 读 ``final/``，``cluster_id`` 已经回填；
若为空则直接报错 —— 4B 的分层均衡采样**整个**建立在簇号上，空簇号静默退化会让
"多样化采样"变成"按行序取前 N 条"。

**C4（不许写死 4.0）**：报告 03 §7-1 已实测 —— 蒸馏预测集中在 **2.719**，
Python P90 只有 **3.28**，``quality_score >= 4.0`` 在最终池里几乎必然抽到 0 条。
所以高分池一律按**分位数**取（默认 Top 20%），阈值从实际落盘分数现算并写进 manifest。

关于 ``decontam_max_sim``
-------------------------
``decontam/<lang>/removed.jsonl`` 只记录**被移除**的文档；幸存者没有相似度分。
因此幸存者的 ``decontam_max_sim`` 恒为 ``0.0``，语义是"未命中任何评测题库"，
**不是"没算过"**。这一点必须在报告里写清，否则会被误读成缺失值。
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.common.io import save_parquet
from src.scale.final_corpus import FINAL_IDS_NAME, iter_final_rows
from src.scale.sharded_io import atomic_write_text
from src.scale.stream_decontam import DEFAULT_SEMANTIC_THRESHOLD as DECONTAM_THRESHOLD

#: 与 V1 `CodeSample.source` 的约定一致，便于下游按来源过滤。
SEED_SOURCE = "starcoderdata_scale_v2"
SEED_MANIFEST_NAME = "seed_manifest.json"
SEED_MANIFEST_SCHEMA = "scale-seed-manifest/1.0"

#: 4B 只做 Python（D4：Python 深做，JS/C++ 浅做且不做 AST 出口）。
DEFAULT_LANG = "python"

_FUNC_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.BoolOp,
    ast.IfExp,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
    ast.Assert,
)
_NEST_NODES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class SeedConfig:
    """Seed-pool selection knobs. Every threshold is recorded in the manifest."""

    #: 高分池分位点：``0.8`` = 取质量分 Top 20%（**不是**绝对分阈值，见 C4）。
    quantile: float = 0.8
    target: int = 20_000
    min_lines: int = 6
    max_lines: int = 80
    max_depth: int = 3
    #: 每篇文档最多贡献多少个候选，防止单个大文件刷满配额。
    max_units_per_doc: int = 8
    seed: int = 42
    #: 是否允许同一 ``cluster_id`` 之外的簇数不足时放宽（默认不允许，宁可少也不要假均衡）。
    min_cluster_quota: int = 1
    #: AST 解析并发进程数（``>1`` 使用 spawn 池，3M 演练单进程 18.9 ms/篇，16 核可压至分钟级）。
    workers: int = 1

    def validate(self) -> None:
        if not 0.0 < self.quantile < 1.0:
            raise ValueError("quantile 必须在 (0, 1)")
        if self.target < 1:
            raise ValueError("target 必须 ≥ 1")
        if self.min_lines < 1 or self.max_lines < self.min_lines:
            raise ValueError("行数区间非法")
        if self.max_depth < 1:
            raise ValueError("max_depth 必须 ≥ 1")
        if self.max_units_per_doc < 1:
            raise ValueError("max_units_per_doc 必须 ≥ 1")
        if self.workers < 1:
            raise ValueError("workers 必须 ≥ 1")

    def as_dict(self) -> dict[str, Any]:
        return {
            "quantile": self.quantile,
            "target": self.target,
            "min_lines": self.min_lines,
            "max_lines": self.max_lines,
            "max_depth": self.max_depth,
            "max_units_per_doc": self.max_units_per_doc,
            "seed": self.seed,
            "min_cluster_quota": self.min_cluster_quota,
            "workers": self.workers,
        }


# --------------------------------------------------------------------------- #
# 分位数阈值（C4）
# --------------------------------------------------------------------------- #
def quantile_threshold(scores: Iterable[float], quantile: float) -> float:
    """Return the ``quantile``-th value of ``scores`` (NaN excluded).

    不用 ``statistics.quantiles``：它要求至少两个点、且插值口径与 numpy 不同；
    这里跟报告 03 的 P90 口径保持 numpy 的线性插值，报告里的数字可以直接对上。
    """
    import numpy as np

    values = np.asarray([float(value) for value in scores], dtype=np.float64)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError(
            "高分池为空：final/ 里没有带 quality_score 的文档。"
            "先跑 `--stage 3 --only score` 与 `--only apply`。"
        )
    return float(np.quantile(values, quantile))


# --------------------------------------------------------------------------- #
# AST 抽取
# --------------------------------------------------------------------------- #
@dataclass
class ExtractedUnit:
    """One function/class lifted out of a source file."""

    qualname: str
    kind: str
    code: str
    lines: int
    complexity: int
    has_docstring: bool
    has_annotations: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "qualname": self.qualname,
            "kind": self.kind,
            "lines": self.lines,
            "complexity": self.complexity,
            "has_docstring": self.has_docstring,
            "has_annotations": self.has_annotations,
        }


def _node_depth(node: ast.AST) -> int:
    """Max nesting depth of control structures *inside* ``node`` (node itself = 1)."""
    best = 0

    def walk(current: ast.AST, depth: int) -> None:
        nonlocal best
        best = max(best, depth)
        for child in ast.iter_child_nodes(current):
            walk(child, depth + 1 if isinstance(child, _NEST_NODES) else depth)

    walk(node, 1)
    return best


def _complexity(node: ast.AST) -> int:
    """Rough cyclomatic complexity: 1 + number of branch-like nodes."""
    return 1 + sum(1 for child in ast.walk(node) if isinstance(child, _BRANCH_NODES))


def _has_annotations(node: ast.AST) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
        if any(arg.annotation is not None for arg in args):
            return True
        if node.args.vararg is not None and node.args.vararg.annotation is not None:
            return True
        if node.args.kwarg is not None and node.args.kwarg.annotation is not None:
            return True
        return node.returns is not None
    # ClassDef：任一被注解的类属性 / 方法签名也算
    for child in ast.walk(node):
        if isinstance(child, ast.AnnAssign):
            return True
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_annotations(child):
            return True
    return False


def _qualname(node: ast.AST) -> str:
    name = getattr(node, "name", "")
    return str(name)


#: 允许的"下划线开头但正常"的模块名。``__future__`` 是语言特性开关，不是私有依赖。
_PUBLIC_DUNDER_MODULES = frozenset({"__future__"})


def is_private_module(module: str) -> bool:
    """Whether ``module`` looks like a private/test-only dependency.

    规则（与 spec §3.6、M4 记录一致）：任一路径段以 ``_`` 开头，或模块本身是
    ``tests`` / ``tests.*``。前者是"下划线私有约定"，后者是测试夹具 —— 它们都不该
    出现在给后训练用的种子函数里。
    """
    if not module:
        return False
    if module in _PUBLIC_DUNDER_MODULES:
        return False
    if module == "tests" or module.startswith("tests."):
        return True
    return any(part.startswith("_") for part in module.split("."))


def _has_private_import(node: ast.AST) -> bool:
    """True when ``node`` (or anything inside it) imports a private/test module.

    同时覆盖 ``import a._b`` 与 ``from a._b import c``；纯相对导入（``from . import x``）
    的 ``module`` 是 ``None``，无法判定，按"不拦截"处理。
    """
    for child in ast.walk(node):
        if isinstance(child, ast.Import):
            if any(is_private_module(alias.name) for alias in child.names):
                return True
        elif (
            isinstance(child, ast.ImportFrom)
            and child.module
            and is_private_module(child.module)
        ):
            return True
    return False


def extract_units(source: str, *, config: SeedConfig) -> list[ExtractedUnit]:
    """Lift top-level functions/classes that look like teachable code.

    判定条件（全部记录在 manifest 的 ``config`` 里，便于复核）：

    * 顶层 ``def`` / ``async def`` / ``class``；
    * 行数在 ``[min_lines, max_lines]``；
    * 嵌套深度 ≤ ``max_depth``；
    * 带 docstring **或** 类型注解（两者都没有的裸片段可读性差）；
    * ``ast.get_source_segment`` 能取回原文（保证不是拼接出来的残缺片段）；
    * **不依赖私有/测试模块**：模块顶层 import 了 ``_xxx`` 或 ``tests.*`` 的文件整篇跳过，
      单元内部再 import 的也跳过该单元（否则抽出来的函数在 V1 环境里 import 就炸）。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    # 模块级私有依赖：整篇都不可用（单元无法脱离它运行）。
    if any(
        isinstance(node, (ast.Import, ast.ImportFrom)) and _has_private_import(node)
        for node in tree.body
    ):
        return []
    units: list[ExtractedUnit] = []
    for node in tree.body:
        if not isinstance(node, _FUNC_NODES):
            continue
        segment = ast.get_source_segment(source, node)
        if not segment:
            continue
        start = getattr(node, "lineno", 0)
        end = getattr(node, "end_lineno", start)
        lines = int(end - start + 1)
        if lines < config.min_lines or lines > config.max_lines:
            continue
        depth = _node_depth(node)
        if depth > config.max_depth:
            continue
        has_doc = ast.get_docstring(node) is not None
        has_ann = _has_annotations(node)
        if not has_doc and not has_ann:
            continue
        if _has_private_import(node):
            continue
        units.append(
            ExtractedUnit(
                qualname=_qualname(node),
                kind="function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "class",
                code=segment.strip("\n"),
                lines=lines,
                complexity=_complexity(node),
                has_docstring=has_doc,
                has_annotations=has_ann,
            )
        )
    return units


# --------------------------------------------------------------------------- #
# 候选池
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    """A seed candidate before sampling."""

    doc_id: str
    unit: ExtractedUnit
    quality_score: float
    cluster_id: int | None
    repo_name: str
    repo_path: str

    @property
    def cluster_key(self) -> int:
        """``None`` 归到 ``-1``（未分配簇），与 SemDeDup 的噪声簇共用同一分组语义。"""
        return -1 if self.cluster_id is None else int(self.cluster_id)

    @property
    def seed_id(self) -> str:
        safe = re.sub(r"[^0-9A-Za-z_]+", "_", self.unit.qualname) or "unit"
        return f"oss_{self.doc_id}_{safe}"


def _iter_python_rows(
    final_root: Path, scored_root: Path, lang: str
) -> Iterator[dict[str, Any]]:
    yield from iter_final_rows(
        Path(scored_root) / lang,
        Path(final_root) / lang / FINAL_IDS_NAME,
        expect_complete=True,
    )


def _extract_doc_candidates(
    payload: tuple[str, str, float, int | None, str, str, SeedConfig],
) -> list[Candidate]:
    """Pure worker helper: AST-parse one qualified doc and return top candidates."""
    doc_id, content, score_value, cluster_id, repo_name, repo_path, config = payload
    units = extract_units(content, config=config)
    if not units:
        return []
    # 单篇贡献过多时按复杂度取前 N 个：复杂度过高的碎片往往依赖上下文，
    # 这里只是在"整篇都合格"的前提下做确定性裁剪。
    units.sort(key=lambda item: (-item.complexity, item.qualname))
    return [
        Candidate(
            doc_id=doc_id,
            unit=unit,
            quality_score=score_value,
            cluster_id=cluster_id,
            repo_name=repo_name,
            repo_path=repo_path,
        )
        for unit in units[: config.max_units_per_doc]
    ]


def _qualified_payloads(
    rows: Iterable[dict[str, Any]],
    *,
    threshold: float,
    config: SeedConfig,
    progress: Callable[[str], None] | None,
) -> Iterator[tuple[str, str, float, int | None, str, str, SeedConfig]]:
    seen = 0
    for row in rows:
        seen += 1
        if progress is not None and seen % 20000 == 0:
            progress(f"   扫描 {seen:,} 篇")
        score = row.get("quality_score")
        try:
            score_value = float(score)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if math.isnan(score_value) or score_value < threshold:  # NaN 或低于阈值
            continue
        yield (
            str(row.get("doc_id")),
            str(row.get("content") or ""),
            score_value,
            row.get("cluster_id"),
            str(row.get("repo_name") or ""),
            str(row.get("repo_path") or ""),
            config,
        )


def collect_candidates(
    rows: Iterable[dict[str, Any]],
    *,
    config: SeedConfig,
    threshold: float,
    progress: Callable[[str], None] | None = None,
    counters: dict[str, int] | None = None,
) -> list[Candidate]:
    """Filter rows by the quantile threshold and extract units from each.

    ``config.workers > 1`` 时用 spawn 进程池并行 ``ast.parse``（``imap`` 保序，因此
    全局 ``sha256(code)`` 去重结果与单进程完全一致）。``counters`` 可选；给出时会写入
    ``{"duplicates": 被代码级去重跳过的单元数}``。
    """
    candidates: list[Candidate] = []
    code_hashes: set[str] = set()
    duplicates = 0
    payloads = _qualified_payloads(
        rows, threshold=threshold, config=config, progress=progress
    )

    def absorb(batch_groups: Iterable[list[Candidate]]) -> None:
        nonlocal duplicates
        for doc_candidates in batch_groups:
            for item in doc_candidates:
                # 函数级去重：同一段 helper 常被 vendored 到多个仓库，L3 只做文件级去重挡不住。
                digest = hashlib.sha256(item.unit.code.encode("utf-8")).hexdigest()
                if digest in code_hashes:
                    duplicates += 1
                    continue
                code_hashes.add(digest)
                candidates.append(item)
                if progress is not None and len(candidates) % 20000 == 0:
                    progress(f"   已收候选 {len(candidates):,} 个（去重 {duplicates:,}）")

    if config.workers <= 1:
        absorb(_extract_doc_candidates(payload) for payload in payloads)
    else:
        import multiprocessing as mp

        # PyArrow 上游可能起过线程池，显式 spawn 避免 Linux fork 继承线程锁。
        with mp.get_context("spawn").Pool(processes=config.workers) as pool:
            absorb(pool.imap(_extract_doc_candidates, payloads, chunksize=64))

    if progress is not None and duplicates:
        progress(f"   代码级去重：跳过 {duplicates:,} 个重复单元")
    if counters is not None:
        counters["duplicates"] = duplicates
    return candidates


# --------------------------------------------------------------------------- #
# 分层均衡采样（C3）
# --------------------------------------------------------------------------- #
def stratified_sample(
    candidates: list[Candidate],
    *,
    target: int,
    seed: int = 42,
    min_cluster_quota: int = 1,
) -> list[Candidate]:
    """Allocate ``target`` slots across ``cluster_id`` groups, proportional + floor 1.

    配额规则（保证**恰好** ``min(target, 可用数)`` 条，不会超额）：

    1. 每个簇先给 ``min_cluster_quota``（默认 1）；若簇数本身已经超过 ``target``，
       就改为"按 seed 确定的顺序挑 target 个簇、每簇 1 条" —— 这时无法既覆盖所有簇
       又不超额，取覆盖优先；
    2. 剩余名额按簇大小用**最大余数法**分配，并受该簇可用条数上限约束；
    3. 若还有零头（因为某些簇被上限卡住），按剩余容量从大到小补齐。

    簇内取条按 ``(quality_score 降序, seed_id)`` —— 不含随机性。早期版本先
    ``rng.shuffle`` 再按质量排序，洗牌被排序完全覆盖，是死代码；现在直接说实话：
    簇内按质量择优，确定性来自 ``seed_id`` 这个稳定 tiebreak。
    """
    import math

    if target < 1 or not candidates:
        return []
    groups: dict[int, list[Candidate]] = {}
    for item in candidates:
        groups.setdefault(item.cluster_key, []).append(item)

    total = len(candidates)
    if target >= total:
        return sorted(candidates, key=lambda item: (item.cluster_key, item.seed_id))

    def ranked(items: list[Candidate]) -> list[Candidate]:
        return sorted(items, key=lambda item: (-item.quality_score, item.seed_id))

    # 簇数 ≥ 名额：无法"每簇至少 1"又不超额，改为按 seed 挑簇、每簇 1 条。
    if len(groups) > target:
        keys = sorted(groups)
        random.Random(seed).shuffle(keys)
        return [ranked(groups[key])[0] for key in keys[:target]]

    effective_floor = min(min_cluster_quota, max(1, target // len(groups)))
    quotas = {key: min(effective_floor, len(items)) for key, items in groups.items()}
    remaining = target - sum(quotas.values())
    if remaining > 0:
        weights = {key: len(items) for key, items in groups.items()}
        total_weight = sum(weights.values())
        raw = {key: remaining * weights[key] / total_weight for key in groups}
        extra = {key: math.floor(raw[key]) for key in groups}
        left = remaining - sum(extra.values())
        # 小数部分大者优先；同分按簇号，保证确定性。
        order = sorted(groups, key=lambda key: (-(raw[key] - extra[key]), key))
        for key in order[:left]:
            extra[key] += 1
        for key, items in groups.items():
            quotas[key] += min(extra[key], len(items) - quotas[key])

    assigned = sum(quotas.values())
    if assigned < target:
        spare = sorted(groups, key=lambda key: (-(len(groups[key]) - quotas[key]), key))
        for key in spare:
            take = min(target - assigned, len(groups[key]) - quotas[key])
            quotas[key] += take
            assigned += take
            if assigned >= target:
                break

    selected: list[Candidate] = []
    for key in sorted(groups):
        selected.extend(ranked(groups[key])[: quotas[key]])
    return selected


# --------------------------------------------------------------------------- #
# 导出
# --------------------------------------------------------------------------- #
def _instruction_for(item: Candidate) -> str:
    unit = item.unit
    docstring = ""
    try:
        tree = ast.parse(unit.code)
        node = tree.body[0]
        docstring = (ast.get_docstring(node) or "").strip().splitlines()[0] if ast.get_docstring(node) else ""
    except (SyntaxError, IndexError, AttributeError):
        docstring = ""
    kind = "function" if unit.kind == "function" else "class"
    if docstring:
        return f"Write a Python {kind} `{unit.qualname}` that does the following: {docstring}"
    return (
        f"Write a Python {kind} `{unit.qualname}` that solves the task shown in the "
        f"reference solution."
    )


def to_seed_row(item: Candidate) -> dict[str, Any]:
    """Convert a candidate into a row that `CodeSample` accepts verbatim."""
    return {
        "id": item.seed_id,
        "source": SEED_SOURCE,
        "instruction": _instruction_for(item),
        "response": item.unit.code,
        "extracted_code": item.unit.code,
        "prompt_tokens": 0,
        "response_tokens": 0,
        "quality_score": item.quality_score,
        "meta": {
            "doc_id": item.doc_id,
            "repo_name": item.repo_name,
            "repo_path": item.repo_path,
            "ast_complexity": item.unit.complexity,
            "cluster_id": item.cluster_id,
            # 幸存者**不代表与题库毫无相似度**，只代表未越过 3D 的阈值。
            # 真实最大余弦只在被标记时写入 removed.jsonl；这里没有计算，故记 null，
            # 并用 flagged/threshold 表达"低于阈值"，避免把"未测"当成"完全不像"。
            "decontam_max_sim": None,
            "decontam_flagged": False,
            "decontam_threshold": DECONTAM_THRESHOLD,
            "lang": DEFAULT_LANG,
            "unit_kind": item.unit.kind,
            "unit_lines": item.unit.lines,
        },
    }


@dataclass
class SeedResult:
    out_path: Path
    manifest_path: Path
    rows: int
    threshold: float
    pool_size: int
    candidates: int
    clusters: int
    clusters_covered: int
    quality_min: float
    quality_max: float
    quality_mean: float
    elapsed_sec: float
    #: 代码级去重跳过的单元数（同一段 helper 被 vendored 到多个仓库）。
    duplicate_units: int = 0
    config: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": SEED_MANIFEST_SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "out_path": str(self.out_path),
            "rows": self.rows,
            "threshold": self.threshold,
            "threshold_rule": "quantile（禁止绝对阈值 4.0，见约束 C4）",
            "pool_size": self.pool_size,
            "candidates": self.candidates,
            "clusters": self.clusters,
            "clusters_covered": self.clusters_covered,
            "quality_min": self.quality_min,
            "quality_max": self.quality_max,
            "quality_mean": self.quality_mean,
            "duplicate_units": self.duplicate_units,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "config": self.config,
        }


def export_seeds(
    *,
    final_root: Path,
    scored_root: Path,
    out_path: Path,
    lang: str = DEFAULT_LANG,
    config: SeedConfig | None = None,
    progress: Callable[[str], None] | None = None,
) -> SeedResult:
    """Two-pass export: learn the quantile threshold, then extract + stratify + write."""
    import time

    started = time.perf_counter()
    config = config or SeedConfig()
    config.validate()

    _notify(progress, f"① 统计 {lang} 的 quality_score 分布")
    scores: list[float] = []
    for row in _iter_python_rows(Path(final_root), Path(scored_root), lang):
        value = row.get("quality_score")
        try:
            score = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if not math.isnan(score):
            scores.append(score)
    threshold = quantile_threshold(scores, config.quantile)
    _notify(
        progress,
        f"   P{config.quantile * 100:.0f} = {threshold:.4f}（{len(scores):,} 条有分数）",
    )

    _notify(progress, "② 按阈值抽候选 + AST 抽取")
    counters: dict[str, int] = {}
    candidates = collect_candidates(
        _iter_python_rows(Path(final_root), Path(scored_root), lang),
        config=config,
        threshold=threshold,
        progress=progress,
        counters=counters,
    )
    if not candidates:
        raise RuntimeError(
            f"在质量分 ≥ {threshold:.4f}（P{config.quantile * 100:.0f}）的文档里没有抽到任何函数/类。"
            "先确认 min_lines/max_lines/max_depth 是否过严，再考虑降 quantile。"
        )

    clusters = {item.cluster_key for item in candidates}
    if clusters == {-1}:
        raise RuntimeError(
            "所有候选的 cluster_id 都是空/负值 —— final/ 的簇号没有回填。"
            "先跑 `python -m src.scale.final_corpus` 重建清单（约束 C3）。"
        )

    _notify(progress, f"③ 按 {len(clusters)} 个簇分层采样 {config.target:,} 条")
    chosen = stratified_sample(
        candidates,
        target=config.target,
        seed=config.seed,
        min_cluster_quota=config.min_cluster_quota,
    )

    rows = [to_seed_row(item) for item in chosen]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_parquet(out_path, rows)

    qualities = [item.quality_score for item in chosen]
    result = SeedResult(
        out_path=out_path,
        manifest_path=out_path.with_name(SEED_MANIFEST_NAME),
        rows=len(rows),
        threshold=threshold,
        pool_size=len(scores),
        candidates=len(candidates),
        clusters=len(clusters),
        clusters_covered=len({item.cluster_key for item in chosen}),
        quality_min=round(min(qualities), 6) if qualities else 0.0,
        quality_max=round(max(qualities), 6) if qualities else 0.0,
        quality_mean=round(sum(qualities) / len(qualities), 6) if qualities else 0.0,
        duplicate_units=int(counters.get("duplicates", 0)),
        elapsed_sec=time.perf_counter() - started,
        config=config.as_dict(),
    )
    atomic_write_text(
        result.manifest_path,
        json.dumps(result.as_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    _notify(progress, f"✅ {len(rows):,} 条种子 → {out_path}")
    return result


def _notify(progress: Callable[[str], None] | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "DEFAULT_LANG",
    "SEED_MANIFEST_NAME",
    "SEED_SOURCE",
    "Candidate",
    "ExtractedUnit",
    "SeedConfig",
    "SeedResult",
    "collect_candidates",
    "export_seeds",
    "extract_units",
    "quantile_threshold",
    "stratified_sample",
    "to_seed_row",
]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="seed_exporter",
        description="Stage 4B：高分 Python 种子导出（分位数选池 + 按簇分层）",
    )
    parser.add_argument("--final-root", type=Path, default=Path("data/scale/dedup/final"))
    parser.add_argument("--scored-root", type=Path, default=Path("data/scale/dedup/scored"))
    parser.add_argument("--lang", default=DEFAULT_LANG)
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.8,
        help="高分池分位点，0.8 = Top 20%%（禁止改成绝对分数，见约束 C4）",
    )
    parser.add_argument("--target", type=int, default=20_000)
    parser.add_argument("--min-lines", type=int, default=6)
    parser.add_argument("--max-lines", type=int, default=80)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--workers", type=int, default=1, help="AST 解析并发进程数（M5 全量建议 12–16）"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/scale/exports/python_oss_seeds.parquet"),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    config = SeedConfig(
        quantile=args.quantile,
        target=args.target,
        min_lines=args.min_lines,
        max_lines=args.max_lines,
        max_depth=args.max_depth,
        seed=args.seed,
        workers=args.workers,
    )
    result = export_seeds(
        final_root=args.final_root,
        scored_root=args.scored_root,
        out_path=args.out,
        lang=args.lang,
        config=config,
        progress=print,
    )
    print(
        json.dumps(
            {
                "rows": result.rows,
                "threshold": result.threshold,
                "clusters_covered": f"{result.clusters_covered}/{result.clusters}",
                "out": str(result.out_path),
            },
            ensure_ascii=False,
        )
    )
    return 0 if result.rows > 0 else 1


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
