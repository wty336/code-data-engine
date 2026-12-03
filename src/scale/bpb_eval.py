"""Stage 3E：零训练下游信号 —— bits-per-byte（bpb）清洗前后对比。

指标定义
--------
对一段文本 ``x``，用固定因果语言模型算 ``-log2 p(x)``（比特），再除以文本的
**UTF-8 字节数**：

    bpb(x) = (Σ_t -log2 p(t_t | t_<t)) / len(x.encode("utf-8"))

用 bpb 而不是 perplexity：不同 tokenizer 的 perplexity 不可比，bpb 可以跨模型比较，
也是"每字节需要多少比特"的直观口径。

为什么必须按 repo 划分留出集
----------------------------
同一仓库的文件高度相似。若随机按文档划分，留出集里几乎都有"同仓库近亲"留在训练池，
bpb 会被拉低 —— 那时测的是记忆而不是语言建模。因此按 ``repo_name`` 的稳定哈希划分：
同一仓库的所有文件整组进或整组出。

配对抽样
--------
清洗会改变文本（去元数据前缀、归一化空白）也会删掉文档（去重/质量淘汰）。
本模块默认做**配对比较**：从清洗后语料里抽 ``per_lang`` 条留出集文档，用 ``doc_id``
回到清洗前语料取同一条正文（``doc_id`` 在 Stage 0 就固定，贯穿全流程），于是
"同一批文档、清洗前 vs 清洗后"的差值才是干净信号。bootstrap 以 **repo** 为重采样单位
（同仓库文档不独立）。

没有 ``--before`` 配对源时退化为两样本比较，并在结果里标明 ``paired=false``。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from src.scale.sharded_io import peak_rss_mb, read_shard_rows, shard_paths

#: spec D3 指定的基座（与 Stage 4 同词表家族，单卡可算）。
DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-1.5B"

#: 单条文本截断长度（token）。1,024 覆盖绝大多数代码文件的主体。
DEFAULT_MAX_LENGTH = 1024

#: 留出集比例。
DEFAULT_HOLDOUT_FRACTION = 0.1

#: bootstrap 次数。
DEFAULT_BOOTSTRAP = 1000


def holdout_repos(
    repo_names: Sequence[str],
    *,
    fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: str = "bpb-v1",
) -> set[str]:
    """Deterministic repo-level holdout split (same repo always lands on one side)."""
    # 允许 1.0：``collect_pairs`` 在测试与"全量评测"时需要把全部 repo 都算作留出集；
    # 真正的训练/留出划分用的是默认 0.1。
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"fraction 必须在 (0, 1]，收到 {fraction}")
    limit = fraction * (1 << 256)
    held: set[str] = set()
    for repo in repo_names:
        digest = hashlib.sha256(f"{seed}:{repo}".encode()).digest()
        if int.from_bytes(digest, "big") < limit:
            held.add(repo)
    return held


def bits_from_nll(nll_nats: float, text: str) -> float:
    """Convert summed NLL in nats to bits-per-byte over ``text``."""
    payload = len(text.encode("utf-8"))
    if payload == 0:
        raise ValueError("空文本没有字节数，bpb 无定义")
    return nll_nats / math.log(2) / payload


def bootstrap_ci(
    values: Sequence[float],
    *,
    groups: Sequence[str] | None = None,
    iterations: int = DEFAULT_BOOTSTRAP,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap CI of the mean, **resampling groups** (repos) when given.

    同仓库文档不独立：按文档重采样会把 CI 压得过窄。给 ``groups`` 时以组为单位重采样。
    """
    data = np.asarray(values, dtype=np.float64)
    if data.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "n_groups": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(iterations, dtype=np.float64)
    if groups is None:
        for index in range(iterations):
            sample = rng.choice(data, size=data.size, replace=True)
            means[index] = float(sample.mean())
        n_groups = 0
    else:
        if len(groups) != data.size:
            raise ValueError("groups 必须与 values 等长")
        buckets: dict[str, list[float]] = {}
        for group, value in zip(groups, data, strict=True):
            buckets.setdefault(str(group), []).append(float(value))
        keys = list(buckets)
        per_group = {key: np.asarray(buckets[key], dtype=np.float64) for key in keys}
        for index in range(iterations):
            picked = rng.choice(keys, size=len(keys), replace=True)
            means[index] = float(np.concatenate([per_group[key] for key in picked]).mean())
        n_groups = len(keys)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": round(float(data.mean()), 6),
        "lo": round(float(lo), 6),
        "hi": round(float(hi), 6),
        "n": int(data.size),
        "n_groups": n_groups,
    }


class CausalLMBits:
    """Thin wrapper over a HF causal LM that yields summed NLL (nats) per text."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL,
        *,
        device: str | None = None,
        dtype: str = "float16",
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.max_length = max_length
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        torch_dtype = getattr(torch, dtype) if self.device == "cuda" else torch.float32
        self.model = (
            AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype, trust_remote_code=True)
            .to(self.device)
            .eval()
        )
        self.model_path = model_path
        self.dtype = dtype

    def describe(self) -> dict[str, Any]:
        """Return model identity for the report (version pinning matters)."""
        import transformers

        return {
            "model_path": self.model_path,
            "device": self.device,
            "dtype": self.dtype,
            "max_length": self.max_length,
            "transformers": transformers.__version__,
            "torch": self.torch.__version__,
        }

    def nll_nats(self, texts: Sequence[str], *, batch_size: int = 8) -> list[float]:
        """Summed negative log-likelihood (nats) for each text, teacher-forced."""
        torch = self.torch
        out: list[float] = []
        for start in range(0, len(texts), batch_size):
            block = list(texts[start : start + batch_size])
            encoded = self.tokenizer(
                block,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
                add_special_tokens=False,
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention = encoded["attention_mask"].to(self.device)
            with torch.no_grad():
                logits = self.model(input_ids=input_ids, attention_mask=attention).logits
            log_probs = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
            targets = input_ids[:, 1:]
            gathered = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            mask = attention[:, 1:].bool()
            for row in range(gathered.shape[0]):
                total = float(-(gathered[row] * mask[row]).sum().item())
                out.append(total)
        return out


@dataclass
class BpbPair:
    """One document's before/after bpb pair."""

    doc_id: str
    lang: str
    repo: str
    bpb_before: float
    bpb_after: float

    @property
    def delta(self) -> float:
        """Improvement (positive means cleaned text is cheaper to encode)."""
        return self.bpb_before - self.bpb_after


@dataclass
class BpbResult:
    """Outcome of a bpb evaluation run."""

    pairs: list[BpbPair] = field(default_factory=list)
    model: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    peak_rss_mb: float | None = None

    def by_lang(self) -> dict[str, dict[str, Any]]:
        """Per-language before/after means with bootstrap CIs on the delta."""
        result: dict[str, dict[str, Any]] = {}
        for lang in sorted({pair.lang for pair in self.pairs}):
            rows = [pair for pair in self.pairs if pair.lang == lang]
            result[lang] = {
                "paired_docs": len(rows),
                "repos": len({pair.repo for pair in rows}),
                "bpb_before": bootstrap_ci([p.bpb_before for p in rows], groups=[p.repo for p in rows]),
                "bpb_after": bootstrap_ci([p.bpb_after for p in rows], groups=[p.repo for p in rows]),
                "delta": bootstrap_ci(
                    [p.delta for p in rows], groups=[p.repo for p in rows]
                ),
            }
        return result

    def overall(self) -> dict[str, Any]:
        """Pooled result across languages (same repo-level resampling)."""
        deltas = [pair.delta for pair in self.pairs]
        return bootstrap_ci(deltas, groups=[pair.repo for pair in self.pairs])

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary for report 03."""
        overall = self.overall()
        by_lang = self.by_lang()
        significant = (
            overall["lo"] is not None and overall["lo"] > 0
        )
        return {
            "stage": "stage3e_bpb",
            "model": self.model,
            "config": self.config,
            "paired_docs": len(self.pairs),
            "repos": len({pair.repo for pair in self.pairs}),
            "overall_delta": overall,
            "delta_significant": significant,
            "by_lang": by_lang,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "peak_rss_mb": self.peak_rss_mb,
            "docs_per_sec": round(len(self.pairs) * 2 / self.elapsed_sec, 2) if self.elapsed_sec else None,
            "note": (
                "delta = bpb_before - bpb_after，正数表示清洗后每字节所需比特更少；"
                "CI 以 repo 为重采样单位（同仓库文档不独立）。"
            ),
        }


def index_doc_ids(directory: Path, *, limit_shards: int | None = None) -> dict[str, tuple[Path, int]]:
    """Map every ``doc_id`` in ``directory`` to its ``(shard, row)`` location.

    2.24 M 个 doc_id 的字典约 300–400 MB —— 在 96 GB 机器上换来的是"真配对"，
    比两次独立抽样强得多（后者会把"删掉了哪些文档"混进信号里）。
    """
    directory = Path(directory)
    index: dict[str, tuple[Path, int]] = {}
    shard_index = 0
    while True:
        parquet_path, _, _ = shard_paths(directory, shard_index)
        if not parquet_path.is_file():
            break
        table = pq.read_table(parquet_path, columns=["doc_id"])
        for row, doc_id in enumerate(table.column("doc_id").to_pylist()):
            index[str(doc_id)] = (parquet_path, row)
        shard_index += 1
        if limit_shards is not None and shard_index >= limit_shards:
            break
    return index


def collect_pairs(
    after_dir: Path,
    before_dir: Path,
    *,
    per_lang: int = 200,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: str = "bpb-v1",
    limit_shards: int | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Sample holdout documents from ``after_dir`` and fetch their ``before`` rows."""
    after_dir = Path(after_dir)
    before_dir = Path(before_dir)
    before_index = index_doc_ids(before_dir, limit_shards=limit_shards)
    # 先扫一遍 after 的 repo/lang 以便做 repo 级划分
    candidates: list[dict[str, Any]] = []
    shard_index = 0
    while True:
        parquet_path, _, _ = shard_paths(after_dir, shard_index)
        if not parquet_path.is_file():
            break
        table = pq.read_table(
            parquet_path, columns=["doc_id", "lang", "repo_name", "content"]
        )
        ids = table.column("doc_id").to_pylist()
        langs = table.column("lang").to_pylist()
        repos = table.column("repo_name").to_pylist()
        contents = table.column("content").to_pylist()
        for row in range(len(ids)):
            candidates.append(
                {
                    "doc_id": str(ids[row]),
                    "lang": str(langs[row]),
                    "repo_name": str(repos[row]),
                    "content": contents[row],
                }
            )
        shard_index += 1
        if limit_shards is not None and shard_index >= limit_shards:
            break
    held = holdout_repos([row["repo_name"] for row in candidates], fraction=holdout_fraction, seed=seed)
    selected = [row for row in candidates if row["repo_name"] in held]
    rng = random.Random(seed)
    by_lang: dict[str, list[dict[str, Any]]] = {}
    for row in selected:
        by_lang.setdefault(row["lang"], []).append(row)
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    cached_path: Path | None = None
    cached_rows: list[dict[str, Any]] = []
    for lang in sorted(by_lang):
        rows = sorted(by_lang[lang], key=lambda item: item["doc_id"])
        rng.shuffle(rows)
        for row in rows[:per_lang]:
            location = before_index.get(row["doc_id"])
            if location is None:
                continue
            shard_path, row_index = location
            # 一个分片 1.4 万行，逐条重读会白扫几百遍；doc_id 与分片强相关，缓存上一片即可。
            if shard_path != cached_path:
                cached_rows = read_shard_rows(shard_path)
                cached_path = shard_path
            before_rows = cached_rows
            if row_index >= len(before_rows):
                continue
            before = before_rows[row_index]
            if str(before.get("doc_id")) != row["doc_id"]:
                continue
            pairs.append((before, row))
    return pairs


def evaluate_bpb(
    after_dir: Path,
    before_dir: Path,
    *,
    model_path: str = DEFAULT_MODEL,
    per_lang: int = 200,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    max_length: int = DEFAULT_MAX_LENGTH,
    dtype: str = "float16",
    device: str | None = None,
    limit_shards: int | None = None,
    seed: str = "bpb-v1",
    evaluator: Any = None,
) -> BpbResult:
    """Pair holdout documents, score both versions, and bootstrap the delta."""
    started = time.perf_counter()
    raw_pairs = collect_pairs(
        after_dir,
        before_dir,
        per_lang=per_lang,
        holdout_fraction=holdout_fraction,
        seed=seed,
        limit_shards=limit_shards,
    )
    if not raw_pairs:
        raise ValueError("没有配对的留出文档（检查 --before/--after 与 doc_id 是否一致）")
    model = evaluator or CausalLMBits(model_path, device=device, dtype=dtype, max_length=max_length)
    before_texts = [str(before.get("content") or "") for before, _ in raw_pairs]
    after_texts = [str(after.get("content") or "") for _, after in raw_pairs]
    before_nll = model.nll_nats(before_texts)
    after_nll = model.nll_nats(after_texts)
    pairs = [
        BpbPair(
            doc_id=str(after["doc_id"]),
            lang=str(after["lang"]),
            repo=str(after["repo_name"]),
            bpb_before=bits_from_nll(nll, text),
            bpb_after=bits_from_nll(nll_after, text_after),
        )
        for (before, after), text, text_after, nll, nll_after in zip(
            raw_pairs, before_texts, after_texts, before_nll, after_nll, strict=True
        )
    ]
    return BpbResult(
        pairs=pairs,
        model=model.describe() if hasattr(model, "describe") else {"model_path": model_path},
        config={
            "per_lang": per_lang,
            "holdout_fraction": holdout_fraction,
            "max_length": max_length,
            "seed": seed,
            "after_dir": str(after_dir),
            "before_dir": str(before_dir),
        },
        elapsed_sec=time.perf_counter() - started,
        peak_rss_mb=peak_rss_mb(),
    )


def save_summary(path: Path, result: BpbResult) -> Path:
    """Write the JSON summary atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(result.summary(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp.replace(target)
    return target


__all__ = [
    "DEFAULT_BOOTSTRAP",
    "DEFAULT_HOLDOUT_FRACTION",
    "DEFAULT_MAX_LENGTH",
    "DEFAULT_MODEL",
    "BpbPair",
    "BpbResult",
    "CausalLMBits",
    "bits_from_nll",
    "bootstrap_ci",
    "bootstrap_delta_ci",
    "collect_pairs",
    "collect_unpaired",
    "evaluate_bpb",
    "evaluate_bpb_unpaired",
    "holdout_repos",
    "index_doc_ids",
    "save_summary",
]


def bootstrap_delta_ci(
    before: Sequence[float],
    after: Sequence[float],
    *,
    before_groups: Sequence[str] | None = None,
    after_groups: Sequence[str] | None = None,
    iterations: int = DEFAULT_BOOTSTRAP,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Bootstrap CI of ``mean(after) - mean(before)`` for two **independent** samples.

    两侧是独立抽样（不是同一批文档），所以不能对配对差值做 bootstrap：
    必须各自重采样再相减。重采样单位仍是 repo（同仓库文档不独立）。
    """
    a = np.asarray(before, dtype=np.float64)
    b = np.asarray(after, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n_before": int(a.size), "n_after": int(b.size)}
    rng = np.random.default_rng(seed)

    def buckets(values: np.ndarray, groups: Sequence[str] | None) -> list[np.ndarray]:
        """Split values into per-group arrays (single bucket when no groups)."""
        if groups is None:
            return [values]
        grouped: dict[str, list[float]] = {}
        for group, value in zip(groups, values, strict=True):
            grouped.setdefault(str(group), []).append(float(value))
        return [np.asarray(items, dtype=np.float64) for items in grouped.values()]

    a_buckets = buckets(a, before_groups)
    b_buckets = buckets(b, after_groups)
    draws = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        a_pick = rng.choice(len(a_buckets), size=len(a_buckets), replace=True)
        b_pick = rng.choice(len(b_buckets), size=len(b_buckets), replace=True)
        a_mean = float(np.concatenate([a_buckets[position] for position in a_pick]).mean())
        b_mean = float(np.concatenate([b_buckets[position] for position in b_pick]).mean())
        draws[index] = b_mean - a_mean
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return {
        "mean": round(float(b.mean() - a.mean()), 6),
        "lo": round(float(lo), 6),
        "hi": round(float(hi), 6),
        "n_before": int(a.size),
        "n_after": int(b.size),
    }


def _scan_rows(
    directory: Path,
    *,
    limit_shards: int | None = None,
    languages: set[str] | None = None,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Read ``(doc_id, lang, repo_name, content)`` from ``directory``'s shards.

    ``languages`` 过滤与 ``max_rows`` 提前停止都很关键：Stage 0 的 60 个分片是
    **按语言顺序**写的（py 0–23 / js 24–43 / cpp 44–59），只扫前 N 片会拿到单一语言，
    于是"js 过滤后 vs 原文"会变成跨语言比较（实测踩到：三个语言的 bpb_before 完全一致）。
    """
    rows: list[dict[str, Any]] = []
    shard_index = 0
    while True:
        parquet_path, _, _ = shard_paths(directory, shard_index)
        if not parquet_path.is_file():
            break
        table = pq.read_table(
            parquet_path, columns=["doc_id", "lang", "repo_name", "content"]
        )
        ids = table.column("doc_id").to_pylist()
        langs = table.column("lang").to_pylist()
        repos = table.column("repo_name").to_pylist()
        contents = table.column("content").to_pylist()
        for row in range(len(ids)):
            lang = str(langs[row])
            if languages is not None and lang not in languages:
                continue
            rows.append(
                {
                    "doc_id": str(ids[row]),
                    "lang": lang,
                    "repo_name": str(repos[row]),
                    "content": contents[row],
                }
            )
            if max_rows is not None and len(rows) >= max_rows:
                return rows
        shard_index += 1
        if limit_shards is not None and shard_index >= limit_shards:
            break
    return rows


def collect_unpaired(
    before_dir: Path,
    after_dir: Path,
    *,
    per_lang: int = 120,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    seed: str = "bpb-v1",
    limit_shards: int | None = 8,
    max_per_lang: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sample the holdout set from each side **independently** (distribution comparison).

    配对比较（:func:`collect_pairs`）回答"同一篇文档清洗后是否更容易预测"。
    但本项目的清洗是保守的（不重写正文），配对差值几乎为零；真正改变 bpb 的是
    **过滤**（去重/质量/去污把不可预测的文档整篇删掉），那是分布差异，
    只能用两侧独立抽样来测。``limit_shards`` 默认只扫 8 个分片 —— 显式抽样而不是全量，
    报告里会写明这个口径。
    """
    after_rows = _scan_rows(after_dir, limit_shards=limit_shards)
    target_langs = {row["lang"] for row in after_rows}
    if not target_langs:
        raise ValueError(f"{after_dir} 里没有可抽样文档")
    # before 侧必须只取**同一语言**，而且要越过"前 N 片只有 python"这个布局事实。
    cap = max_per_lang if max_per_lang is not None else max(per_lang * 20, 2000)
    before_rows = _scan_rows(
        before_dir, limit_shards=None, languages=target_langs, max_rows=cap * len(target_langs)
    )
    repos = [row["repo_name"] for row in before_rows] + [row["repo_name"] for row in after_rows]
    held = holdout_repos(repos, fraction=holdout_fraction, seed=seed)
    rng = random.Random(seed)
    def pick(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Bucket by language, shuffle deterministically, take ``per_lang`` each."""
        by_lang: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            if row["repo_name"] in held:
                by_lang.setdefault(row["lang"], []).append(row)
        chosen: list[dict[str, Any]] = []
        for lang in sorted(by_lang):
            bucket = sorted(by_lang[lang], key=lambda item: item["doc_id"])
            rng.shuffle(bucket)
            chosen.extend(bucket[:per_lang])
        return chosen
    return pick(before_rows), pick(after_rows)


def evaluate_bpb_unpaired(
    before_dir: Path,
    after_dir: Path,
    *,
    model_path: str = DEFAULT_MODEL,
    per_lang: int = 120,
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION,
    max_length: int = DEFAULT_MAX_LENGTH,
    dtype: str = "float16",
    device: str | None = None,
    limit_shards: int | None = 8,
    seed: str = "bpb-v1",
    evaluator: Any = None,
) -> dict[str, Any]:
    """Compare bpb of the raw pool with the filtered pool (independent samples)."""
    started = time.perf_counter()
    before_rows, after_rows = collect_unpaired(
        before_dir,
        after_dir,
        per_lang=per_lang,
        holdout_fraction=holdout_fraction,
        seed=seed,
        limit_shards=limit_shards,
    )
    if not before_rows or not after_rows:
        raise ValueError("抽样为空：检查 holdout_fraction 与目录")
    model = evaluator or CausalLMBits(model_path, device=device, dtype=dtype, max_length=max_length)
    before_nll = model.nll_nats([str(row["content"] or "") for row in before_rows])
    after_nll = model.nll_nats([str(row["content"] or "") for row in after_rows])
    before_bpb = [
        bits_from_nll(nll, str(row["content"] or ""))
        for nll, row in zip(before_nll, before_rows, strict=True)
    ]
    after_bpb = [
        bits_from_nll(nll, str(row["content"] or ""))
        for nll, row in zip(after_nll, after_rows, strict=True)
    ]
    by_lang: dict[str, Any] = {}
    for lang in sorted({row["lang"] for row in before_rows} | {row["lang"] for row in after_rows}):
        b_rows = [row for row, value in zip(before_rows, before_bpb, strict=True) if row["lang"] == lang]
        a_rows = [row for row, value in zip(after_rows, after_bpb, strict=True) if row["lang"] == lang]
        b_vals = [value for row, value in zip(before_rows, before_bpb, strict=True) if row["lang"] == lang]
        a_vals = [value for row, value in zip(after_rows, after_bpb, strict=True) if row["lang"] == lang]
        if not b_vals or not a_vals:
            continue
        diffs = [float(np.mean(a_vals)) - float(np.mean(b_vals))] * 1
        boot = bootstrap_ci(a_vals, groups=[row["repo_name"] for row in a_rows])
        boot_before = bootstrap_ci(b_vals, groups=[row["repo_name"] for row in b_rows])
        by_lang[lang] = {
            "before": boot_before,
            "after": boot,
            "delta_ci": bootstrap_delta_ci(
                b_vals,
                a_vals,
                before_groups=[row["repo_name"] for row in b_rows],
                after_groups=[row["repo_name"] for row in a_rows],
                seed=42,
            ),
            "delta": round(float(np.mean(a_vals)) - float(np.mean(b_vals)), 6),
            "delta_pct": round(100.0 * (float(np.mean(a_vals)) - float(np.mean(b_vals))) / float(np.mean(b_vals)), 3),
            "_diffs": diffs,
        }
    overall_before = float(np.mean(before_bpb))
    overall_after = float(np.mean(after_bpb))
    # 单语言运行时，顶层数字必须等于该语言的结果；否则三次分语言跑会报出同一个
    # "混合池"均值（实测踩到：三个语言的 bpb_before 完全一致，读者会以为没生效）。
    if len(by_lang) == 1:
        only = next(iter(by_lang.values()))
        overall_before = float(only["before"]["mean"])
        overall_after = float(only["after"]["mean"])
    return {
        "stage": "stage3e_bpb_unpaired",
        "model": model.describe() if hasattr(model, "describe") else {"model_path": model_path},
        "config": {
            "before_dir": str(before_dir),
            "after_dir": str(after_dir),
            "per_lang": per_lang,
            "holdout_fraction": holdout_fraction,
            "limit_shards": limit_shards,
            "seed": seed,
            "max_length": max_length,
        },
        "before_docs": len(before_rows),
        "after_docs": len(after_rows),
        "bpb_before": round(overall_before, 6),
        "bpb_after": round(overall_after, 6),
        "delta": round(overall_after - overall_before, 6),
        "delta_pct": round(100.0 * (overall_after - overall_before) / overall_before, 3),
        "by_lang": {
            lang: {k: v for k, v in block.items() if not k.startswith("_")}
            for lang, block in by_lang.items()
        },
        "elapsed_sec": round(time.perf_counter() - started, 3),
        "peak_rss_mb": peak_rss_mb(),
        "note": (
            "delta = bpb_after - bpb_before；**负值**表示过滤后的语料更容易预测（更好）。"
            "两侧独立抽样（各取 8 个分片 × 每语言 N 条），按 repo 做留出与 bootstrap。"
        ),
    }


def save_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write any JSON payload atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(target)
    return target


def build_parser() -> Any:
    """Return the standalone 3E CLI parser."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 3E：零训练 bits-per-byte 评测（清洗前后配对比较，bootstrap CI）"
    )
    parser.add_argument("--after", type=Path, required=True, help="清洗后语料目录")
    parser.add_argument("--before", type=Path, required=True, help="清洗前语料目录（配对源）")
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--per-lang", type=int, default=200, help="每语言配对文档数")
    parser.add_argument("--holdout-fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True, help="结果 JSON")
    parser.add_argument(
        "--unpaired",
        action="store_true",
        help="两侧独立抽样（分布比较）；默认是同一批 doc_id 的配对比较",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run 3E from the command line."""
    import json

    args = build_parser().parse_args(argv)
    if args.unpaired:
        payload = evaluate_bpb_unpaired(
            args.before,
            args.after,
            model_path=args.model_path,
            per_lang=args.per_lang,
            holdout_fraction=args.holdout_fraction,
            max_length=args.max_length,
            dtype=args.dtype,
            device=args.device,
            limit_shards=args.limit_shards or 8,
        )
        save_json(args.out, payload)
        print(json.dumps({k: payload[k] for k in ("bpb_before", "bpb_after", "delta", "delta_pct")}, ensure_ascii=False))
        return 0
    result = evaluate_bpb(
        args.after,
        args.before,
        model_path=args.model_path,
        per_lang=args.per_lang,
        holdout_fraction=args.holdout_fraction,
        max_length=args.max_length,
        dtype=args.dtype,
        device=args.device,
        limit_shards=args.limit_shards,
    )
    save_summary(args.out, result)
    payload = result.summary()
    print(
        json.dumps(
            {
                "paired_docs": payload["paired_docs"],
                "repos": payload["repos"],
                "overall_delta": payload["overall_delta"],
                "delta_significant": payload["delta_significant"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
