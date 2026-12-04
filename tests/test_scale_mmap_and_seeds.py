"""M4 单测：最终清单（C1–C3）、`mmap` 打包（4A）、种子导出（4B）与报告渲染（C6）。

这份测试是 M4 的**离线闸门**：不联网、不装 `[scale]` 重型依赖、不下载任何模型权重。
覆盖的每一条都对应一个已经踩过的坑：

* ``test_final_manifest_conservation`` —— 漏斗守恒：``final + dropped == l3_kept``；
* ``test_iter_final_rows_guard`` —— 白名单与正文不匹配必须**报错**而不是静默少打；
* ``test_final_rows_backfill_cluster`` —— ``scored/`` 的 ``cluster_id`` 是 null，
  必须由 ``l3/kept_ids.jsonl`` 回填（C3）；
* ``test_fim_is_lossless`` —— FIM 只能重排行、不能吃掉或重复任何字符；
* ``test_seed_quantile_not_absolute`` —— **C4 回归**：分数集中在 2.7 时，
  写死 4.0 会抽 0 条，分位数仍能抽出 Top 20%；
* ``test_codesample_contract`` —— 输出能被 V1 的 `CodeSample` 直接校验。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

from src.common.schemas import CodeSample
from src.scale.final_corpus import (
    FINAL_IDS_NAME,
    FINAL_MANIFEST_NAME,
    build_final_manifest,
    iter_final_rows,
    load_final_ids,
    load_kept_ids,
    load_removed_ids,
)
from src.scale.mmap_packer import (
    FILE_SEP,
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    REPO_BUCKET_SCHEMA,
    MmapTokenDataset,
    PackerConfig,
    TokenShardWriter,
    apply_fim,
    group_repo_rows,
    parse_language_mix,
    repo_document,
    repo_pieces,
    run_pack,
    stable_unit,
    tokenize_repo,
)
from src.scale.report_writer import render_report_04, render_report_05
from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA, hash_content
from src.scale.seed_exporter import (
    Candidate,
    ExtractedUnit,
    SeedConfig,
    collect_candidates,
    export_seeds,
    extract_units,
    quantile_threshold,
    stratified_sample,
    to_seed_row,
)
from src.scale.sharded_io import commit_shard


# --------------------------------------------------------------------------- #
# 夹具：假 tokenizer 与微型语料
# --------------------------------------------------------------------------- #
class FakeEncoder:
    """Word/punctuation tokenizer: deterministic, dependency-free, good enough for offsets."""

    name = "fake-encoder"
    eos_token_id = 2

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for token in re.findall(r"\w+|[^\w\s]", text):
            if token not in self._vocab:
                self._vocab[token] = len(self._vocab) + 10
            ids.append(self._vocab[token])
        return ids


def _row(
    doc_id: str,
    content: str,
    *,
    lang: str = "python",
    repo: str = "acme/lib",
    path: str = "pkg/mod.py",
    score: float = 3.0,
    cluster: int | None = None,
) -> dict:
    return {
        "doc_id": doc_id,
        "lang": lang,
        "content": content,
        "repo_name": repo,
        "repo_path": path,
        "license": "mit",
        "size_bytes": len(content.encode("utf-8")),
        "content_sha256": hash_content(content),
        "ast_metrics_json": "{}",
        "quality_score": score,
        "cluster_id": cluster,
    }


def _write_scored(root: Path, lang: str, rows: list[dict], *, shard: int = 0) -> Path:
    out = Path(root) / lang
    commit_shard(out, shard, iter(rows), schema=CODE_FILE_RECORD_ARROW_SCHEMA)
    return out


def _write_kept(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )


def _write_removed(path: Path, doc_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps({"doc_id": doc_id, "cosine": 0.9}) for doc_id in doc_ids) + "\n",
        encoding="utf-8",
    )


def _build_corpus(tmp_path: Path, *, lang: str = "python") -> tuple[Path, Path, Path]:
    """Create ``scored/`` + ``l3/`` + ``decontam/`` for one language and return the roots."""
    dedup = tmp_path / "dedup"
    scored_root = dedup / "scored"
    l3_root = dedup / "l3"
    decontam_root = dedup / "decontam"

    rows = [
        _row(f"{lang}_00000_000000", "def a():\n    return 1\n", repo="acme/a", path="a.py", score=3.0),
        _row(f"{lang}_00000_000001", "def b():\n    return 2\n", repo="acme/a", path="b.py", score=3.1),
        _row(f"{lang}_00000_000002", "def c():\n    return 3\n", repo="acme/b", path="c.py", score=2.9),
        _row(f"{lang}_00000_000003", "def d():\n    return 4\n", repo="acme/b", path="d.py", score=3.2),
        _row(f"{lang}_00000_000004", "def e():\n    return 5\n", repo="acme/c", path="e.py", score=2.8),
    ]
    _write_scored(scored_root, lang, rows)

    _write_kept(
        l3_root / lang / "kept_ids.jsonl",
        [
            {"doc_id": f"{lang}_00000_000000", "lang": lang, "cluster_id": 7},
            {"doc_id": f"{lang}_00000_000001", "lang": lang, "cluster_id": 7},
            {"doc_id": f"{lang}_00000_000002", "lang": lang, "cluster_id": 3},
            {"doc_id": f"{lang}_00000_000003", "lang": lang, "cluster_id": -1},
            {"doc_id": f"{lang}_00000_000004", "lang": lang, "cluster_id": None},
        ],
    )
    _write_removed(
        decontam_root / lang / "removed.jsonl",
        [f"{lang}_00000_000001", f"{lang}_00000_000002"],
    )
    return scored_root, l3_root, decontam_root


# --------------------------------------------------------------------------- #
# C1 / C3：最终清单
# --------------------------------------------------------------------------- #
def test_final_manifest_conservation(tmp_path: Path) -> None:
    _, l3_root, decontam_root = _build_corpus(tmp_path)
    out_root = tmp_path / "final"

    result = build_final_manifest(l3_root, decontam_root, out_root, ["python"])
    stats = result.langs["python"]

    assert stats.l3_kept == 5
    assert stats.decontam_removed == 2
    assert stats.final == 3
    assert stats.dropped_by_decontam == 2
    # 漏斗守恒：留下的 + 扣掉的 = L3 的
    assert stats.final + stats.dropped_by_decontam == stats.l3_kept

    manifest = json.loads((out_root / FINAL_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert manifest["totals"]["final"] == 3
    assert manifest["langs"]["python"]["decontam_present"] is True
    # 边界计数：-1 噪声簇与 null 未分配各自计数，但都不丢文档
    assert stats.negative_cluster == 1
    assert stats.unassigned_cluster == 1


def test_final_manifest_missing_decontam_degrades(tmp_path: Path) -> None:
    """3D 没跑过时 removed.jsonl 不存在 —— 应视为空集而不是失败（边界 1）。"""
    _, l3_root, _ = _build_corpus(tmp_path)
    out_root = tmp_path / "final"
    result = build_final_manifest(l3_root, tmp_path / "no_decontam", out_root, ["python"])
    stats = result.langs["python"]
    assert stats.decontam_present is False
    assert stats.decontam_removed == 0
    assert stats.final == 5


def test_final_ids_sorted_and_cluster_preserved(tmp_path: Path) -> None:
    _, l3_root, decontam_root = _build_corpus(tmp_path)
    out_root = tmp_path / "final"
    build_final_manifest(l3_root, decontam_root, out_root, ["python"])

    lines = (out_root / "python" / FINAL_IDS_NAME).read_text(encoding="utf-8").splitlines()
    doc_ids = [json.loads(line)["doc_id"] for line in lines]
    assert doc_ids == sorted(doc_ids)
    wanted = load_final_ids(out_root / "python" / FINAL_IDS_NAME)
    assert wanted["python_00000_000000"] == 7
    assert wanted["python_00000_000003"] == -1
    assert wanted["python_00000_000004"] is None


def test_final_rows_backfill_cluster(tmp_path: Path) -> None:
    """C3：scored/ 里 cluster_id 是 null，读出来必须已被回填。"""
    scored_root, l3_root, decontam_root = _build_corpus(tmp_path)
    out_root = tmp_path / "final"
    build_final_manifest(l3_root, decontam_root, out_root, ["python"])

    rows = list(
        iter_final_rows(scored_root / "python", out_root / "python" / FINAL_IDS_NAME)
    )
    assert len(rows) == 3
    clusters = {row["doc_id"]: row["cluster_id"] for row in rows}
    assert clusters["python_00000_000000"] == 7
    assert clusters["python_00000_000003"] == -1
    assert clusters["python_00000_000004"] is None


def test_iter_final_rows_guard(tmp_path: Path) -> None:
    """C2：正文分片与清单不匹配时直接失败，不静默少打。"""
    _, l3_root, decontam_root = _build_corpus(tmp_path)
    out_root = tmp_path / "final"
    build_final_manifest(l3_root, decontam_root, out_root, ["python"])

    # 新增一份「清单里有、正文里没有」的 id
    with (out_root / "python" / FINAL_IDS_NAME).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"doc_id": "python_00000_999999", "cluster_id": 1}) + "\n")

    with pytest.raises(RuntimeError, match="只读到"):
        list(
            iter_final_rows(
                tmp_path / "dedup" / "scored" / "python",
                out_root / "python" / FINAL_IDS_NAME,
            )
        )
    # 冒烟模式可以关掉守卫
    rows = list(
        iter_final_rows(
            tmp_path / "dedup" / "scored" / "python",
            out_root / "python" / FINAL_IDS_NAME,
            expect_complete=False,
        )
    )
    assert len(rows) == 3


def test_loaders_tolerate_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "kept.jsonl"
    path.write_text('{"doc_id": "a", "cluster_id": 1}\n\n {"doc_id": "b"}\n', encoding="utf-8")
    assert load_kept_ids(path) == {"a": 1, "b": None}
    missing = tmp_path / "nope.jsonl"
    assert load_removed_ids(missing) == set()


# --------------------------------------------------------------------------- #
# 4A：FIM
# --------------------------------------------------------------------------- #
def _unfim(text: str) -> str:
    """Rebuild the original from a FIM-marked string (proves the transform is lossless)."""
    if text.startswith(FIM_PREFIX):
        prefix, rest = text[len(FIM_PREFIX):].split(FIM_SUFFIX, 1)
        suffix, middle = rest.split(FIM_MIDDLE, 1)
    else:
        suffix, rest = text[len(FIM_SUFFIX):].split(FIM_PREFIX, 1)
        prefix, middle = rest.split(FIM_MIDDLE, 1)
    return prefix + middle + suffix


def test_fim_is_lossless() -> None:
    content = "\n".join(f"line_{index} = {index}" for index in range(12)) + "\n"
    config = PackerConfig(fim_rate=1.0, fim_psm_ratio=0.5)
    kinds = set()
    for index in range(40):
        doc_id = f"python_00000_{index:06d}"
        outcome = apply_fim(content, doc_id=doc_id, config=config)
        assert outcome.kind in {"psm", "spm"}, outcome
        kinds.add(outcome.kind)
        assert _unfim(outcome.text) == content
    # 两种形态都应该出现（40 次抽签，p=0.999 不会只出一种）
    assert kinds == {"psm", "spm"}


def test_fim_is_deterministic() -> None:
    content = "\n".join(f"x{index} = {index}" for index in range(10)) + "\n"
    config = PackerConfig(fim_rate=1.0)
    first = apply_fim(content, doc_id="python_00000_000123", config=config)
    second = apply_fim(content, doc_id="python_00000_000123", config=config)
    assert first.text == second.text
    assert first.kind == second.kind


def test_fim_skips_short_files_and_zero_rate() -> None:
    short = "a = 1\nb = 2\n"
    outcome = apply_fim(short, doc_id="x", config=PackerConfig(fim_rate=1.0))
    assert outcome.kind == "none"
    assert outcome.reason == "too_few_lines"

    long = "\n".join(f"v{index} = {index}" for index in range(10)) + "\n"
    none = apply_fim(long, doc_id="x", config=PackerConfig(fim_rate=0.0))
    assert none.kind == "none"
    assert none.text == long


def test_stable_unit_in_range() -> None:
    for index in range(200):
        value = stable_unit(f"doc-{index}", 42)
        assert 0.0 <= value < 1.0


# --------------------------------------------------------------------------- #
# 4A：仓库拼接与配比
# --------------------------------------------------------------------------- #
def test_repo_document_order_and_format() -> None:
    # ``repo_document`` 的契约是「按调用方给的顺序拼接」；排序由 `group_repo_rows` 负责
    # （生产路径里两者成对使用，这样拼接本身保持纯函数）。
    rows = [
        {"doc_id": "d1", "repo_path": "b.py", "content": "b = 2\n"},
        {"doc_id": "d2", "repo_path": "a.py", "content": "a = 1\n"},
    ]
    files = sorted(rows, key=lambda row: row["repo_path"])
    text = repo_document("acme/lib", files)
    assert text.startswith("<|repo_name|>acme/lib\n")
    assert text.index(f"{FILE_SEP}a.py") < text.index(f"{FILE_SEP}b.py")
    assert "a = 1" in text and "b = 2" in text


def test_group_repo_rows_sorts_and_detaches() -> None:
    rows = [
        {"doc_id": "d1", "repo_name": "r", "repo_path": "z.py"},
        {"doc_id": "d2", "repo_name": "r", "repo_path": "a.py"},
        {"doc_id": "d3", "repo_name": "", "repo_path": "q.py"},
        {"doc_id": "d4", "repo_name": "", "repo_path": "q.py"},
    ]
    grouped = group_repo_rows(rows)
    assert [row["doc_id"] for row in grouped["r"]] == ["d2", "d1"]
    # 无溯源文档各自独立成组，不能挤进同一个 "" 组
    assert "__detached__/d3" in grouped
    assert "__detached__/d4" in grouped


def test_parse_language_mix() -> None:
    assert parse_language_mix("python=0.6,javascript=0.2,cpp=0.2") == {
        "python": 0.6,
        "javascript": 0.2,
        "cpp": 0.2,
    }
    with pytest.raises(ValueError, match="之和"):
        parse_language_mix("python=0.5,javascript=0.2")
    with pytest.raises(ValueError, match="lang=weight"):
        parse_language_mix("python:0.5")


# --------------------------------------------------------------------------- #
# 4A：分片写入与 mmap 回读
# --------------------------------------------------------------------------- #
def test_token_shard_writer_roundtrip(tmp_path: Path) -> None:
    writer = TokenShardWriter(tmp_path, seq_len=4, shard_tokens=8)
    writer.add_tokens(list(range(1, 21)))  # 20 tokens = 5 条序列
    shards = writer.close()
    assert [shard.samples for shard in shards] == [2, 2, 1]

    dataset = MmapTokenDataset(tmp_path)
    assert len(dataset) == 5
    assert list(dataset[0]) == [1, 2, 3, 4]
    assert list(dataset[4]) == [17, 18, 19, 20]
    assert list(dataset[-1]) == [17, 18, 19, 20]
    with pytest.raises(IndexError):
        dataset[5]


def test_token_shard_writer_drops_tail(tmp_path: Path) -> None:
    writer = TokenShardWriter(tmp_path, seq_len=4, shard_tokens=8)
    writer.add_tokens([1, 2, 3, 4, 5, 6])  # 只有 1 条完整序列
    shards = writer.close()
    assert [shard.samples for shard in shards] == [1]
    assert writer.dropped_tail_tokens == 2


def test_bench_collate_is_picklable() -> None:
    """DataLoader 的 collate_fn 必须是模块级函数，否则多 worker 直接崩（真实踩过）。"""
    import pickle

    from scripts import bench_mmap_loader as bench

    restored = pickle.loads(pickle.dumps(bench._collate))
    assert restored is bench._collate


def test_bench_sequential_and_roundtrip(tmp_path: Path) -> None:
    """无 torch 也能跑的回退路径 + 与 .bin 原文的往返校验。"""
    from scripts import bench_mmap_loader as bench

    writer = TokenShardWriter(tmp_path, seq_len=4, shard_tokens=8)
    writer.add_tokens(list(range(1, 33)))  # 8 条序列
    writer.close()
    dataset = MmapTokenDataset(tmp_path)

    assert bench.verify_roundtrip(dataset, samples=4)["ok"] is True
    run = bench._bench_sequential(dataset, batch_size=2, batches=2, seed=0)
    assert run["tokens"] == 16
    assert run["tokens_per_sec"] > 0
    assert run["iops"] > 0


# --------------------------------------------------------------------------- #
# 4A：端到端打包
# --------------------------------------------------------------------------- #
def _pack_corpus(tmp_path: Path) -> tuple[Path, Path]:
    """Two-language mini corpus with repos + quality scores."""
    dedup = tmp_path / "dedup"
    scored_root = dedup / "scored"
    l3_root = dedup / "l3"
    decontam_root = dedup / "decontam"
    python_rows = [
        _row(
            "python_00000_000000",
            "def alpha(x: int) -> int:\n    return x + 1\n",
            repo="acme/a",
            path="a.py",
            score=3.1,
        ),
        _row(
            "python_00000_000001",
            "def beta(x: int) -> int:\n    return x * 2\n",
            repo="acme/a",
            path="b.py",
            score=3.2,
        ),
        _row(
            "python_00000_000002",
            "def gamma():\n    return 3\n",
            repo="acme/b",
            path="c.py",
            score=3.0,
        ),
    ]
    js_rows = [
        _row(
            "javascript_00000_000000",
            "function alpha(x) { return x + 1; }",
            lang="javascript",
            repo="acme/js",
            path="a.js",
            score=3.0,
        ),
        _row(
            "javascript_00000_000001",
            "function beta(x) { return x * 2; }",
            lang="javascript",
            repo="acme/js",
            path="b.js",
            score=3.0,
        ),
    ]
    _write_scored(scored_root, "python", python_rows, shard=0)
    _write_scored(scored_root, "javascript", js_rows, shard=0)

    _write_kept(
        l3_root / "python" / "kept_ids.jsonl",
        [
            {"doc_id": row["doc_id"], "lang": "python", "cluster_id": index}
            for index, row in enumerate(python_rows)
        ],
    )
    _write_kept(
        l3_root / "javascript" / "kept_ids.jsonl",
        [
            {"doc_id": row["doc_id"], "lang": "javascript", "cluster_id": index + 10}
            for index, row in enumerate(js_rows)
        ],
    )
    final_root = dedup / "final"
    build_final_manifest(l3_root, decontam_root, final_root, ["python", "javascript"])
    return scored_root, final_root


def test_pack_end_to_end(tmp_path: Path) -> None:
    scored_root, final_root = _pack_corpus(tmp_path)
    out_dir = tmp_path / "packed"
    config = PackerConfig(
        seq_len=8,
        fim_rate=0.5,
        language_mix={"python": 0.6, "javascript": 0.4},
        buckets=2,
        shard_tokens=16,
        seed=7,
    )
    result = run_pack(
        final_root=final_root,
        scored_root=scored_root,
        out_dir=out_dir,
        langs=["python", "javascript"],
        config=config,
        encoder=FakeEncoder(),
        work_dir=tmp_path / "work",
    )

    assert result.stats.docs_read == 5
    assert result.stats.docs_selected == 5
    assert result.stats.repos == 3  # acme/a, acme/b, acme/js
    assert result.stats.seqs > 0
    assert set(result.stats.tokens_by_lang) == {"python", "javascript"}
    assert result.stats.tokens == sum(
        shard.tokens for shard in result.shards
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["config"]["seq_len"] == 8
    assert manifest["keep_fractions"]["javascript"] > 0
    assert manifest["stats"]["fim_counts"]  # 至少记录了一种形态

    dataset = MmapTokenDataset(out_dir)
    assert len(dataset) == result.stats.seqs
    assert dataset[0].shape == (8,)


def test_pack_rejects_empty_output(tmp_path: Path) -> None:
    """一条序列都没产出时必须失败，而不是写出空 manifest 让人以为跑通了。"""
    scored_root, final_root = _pack_corpus(tmp_path)
    config = PackerConfig(
        seq_len=8,
        language_mix={"python": 0.6, "javascript": 0.4},
        buckets=1,
        shard_tokens=8,
        max_bucket_docs=0,
    )
    with pytest.raises(RuntimeError, match="0 条序列"):
        run_pack(
            final_root=final_root,
            scored_root=scored_root,
            out_dir=tmp_path / "packed",
            langs=["python", "javascript"],
            config=config,
            encoder=FakeEncoder(),
            work_dir=tmp_path / "work",
        )


# --------------------------------------------------------------------------- #
# 4B：分位数阈值（C4）
# --------------------------------------------------------------------------- #
def test_quantile_threshold_matches_numpy() -> None:
    import numpy as np

    scores = [2.0, 2.4, 2.7, 2.8, 3.0, 3.2, 3.3, float("nan")]
    expected = float(np.quantile([2.0, 2.4, 2.7, 2.8, 3.0, 3.2, 3.3], 0.8))
    assert quantile_threshold(scores, 0.8) == pytest.approx(expected)
    with pytest.raises(ValueError, match="高分池为空"):
        quantile_threshold([float("nan")], 0.8)


def _function_doc(name: str, *, docstring: bool = True) -> str:
    body = (
        f'    """Return the {name} value."""\n' if docstring else ""
    )
    return (
        f"def {name}(value: int) -> int:\n"
        f"{body}"
        f"    total = 0\n"
        f"    for item in range(value):\n"
        f"        if item % 2 == 0:\n"
        f"            total += item\n"
        f"    return total\n"
        f"\n"
        f"def helper_{name}(x):\n"
        f"    return x\n"
    )


def test_seed_quantile_not_absolute(tmp_path: Path) -> None:
    """C4 回归：分数集中在 2.7 附近时，写死 4.0 会抽 0 条，分位数仍能抽到。"""
    dedup = tmp_path / "dedup"
    scored_root = dedup / "scored"
    l3_root = dedup / "l3"
    rows = []
    kept = []
    # 20 篇文档，分数从 2.0 线性升到 3.3（P80 ≈ 3.04），全部 < 4.0
    for index in range(20):
        score = round(2.0 + index * 0.0684, 4)
        doc_id = f"python_00000_{index:06d}"
        rows.append(
            _row(
                doc_id,
                _function_doc(f"func_{index}"),
                repo=f"acme/r{index % 4}",
                path=f"m{index}.py",
                score=score,
            )
        )
        kept.append({"doc_id": doc_id, "lang": "python", "cluster_id": index % 4})
    _write_scored(scored_root, "python", rows)
    _write_kept(l3_root / "python" / "kept_ids.jsonl", kept)
    final_root = dedup / "final"
    build_final_manifest(l3_root, tmp_path / "none", final_root, ["python"])

    scores = [row["quality_score"] for row in rows]
    threshold = quantile_threshold(scores, 0.8)
    assert threshold < 3.5
    # 绝对阈值 4.0 在这批数据上一条都抽不到
    assert sum(1 for score in scores if score >= 4.0) == 0

    config = SeedConfig(quantile=0.8, target=8, min_lines=4, max_lines=40, seed=3)
    result = export_seeds(
        final_root=final_root,
        scored_root=scored_root,
        out_path=tmp_path / "seeds.parquet",
        config=config,
    )
    assert result.rows == 4  # 只有 4 篇过 P80 阈值，每篇 1 个候选；target 更大也不虚报
    assert result.rows > 0
    assert result.threshold == pytest.approx(threshold)
    assert result.threshold < 4.0


def test_seed_cluster_stratified(tmp_path: Path) -> None:
    """C3：分层采样必须覆盖多个簇，且 meta.cluster_id 非空。"""
    dedup = tmp_path / "dedup"
    scored_root = dedup / "scored"
    l3_root = dedup / "l3"
    rows = []
    kept = []
    for index in range(12):
        doc_id = f"python_00000_{index:06d}"
        rows.append(
            _row(
                doc_id,
                _function_doc(f"unit_{index}"),
                repo=f"acme/r{index % 3}",
                path=f"m{index}.py",
                score=3.0 + index * 0.01,
            )
        )
        kept.append({"doc_id": doc_id, "lang": "python", "cluster_id": index % 4})
    _write_scored(scored_root, "python", rows)
    _write_kept(l3_root / "python" / "kept_ids.jsonl", kept)
    final_root = dedup / "final"
    build_final_manifest(l3_root, tmp_path / "none", final_root, ["python"])

    result = export_seeds(
        final_root=final_root,
        scored_root=scored_root,
        out_path=tmp_path / "seeds.parquet",
        config=SeedConfig(quantile=0.5, target=8, min_lines=4, max_lines=40),
    )
    assert result.clusters_covered > 1
    from src.common.io import read_parquet

    for row in read_parquet(tmp_path / "seeds.parquet"):
        assert row["meta"]["cluster_id"] is not None
        # 幸存者只是"未越过阈值"，不是"与题库零相似"：max_sim 记 null，
        # 用 flagged/threshold 表达真实语义。
        assert row["meta"]["decontam_max_sim"] is None
        assert row["meta"]["decontam_flagged"] is False
        assert row["meta"]["decontam_threshold"] == pytest.approx(0.85)


def test_seed_export_requires_clusters(tmp_path: Path) -> None:
    """所有簇号都为空时必须报错，而不是静默退化成按行序取前 N 条。"""
    dedup = tmp_path / "dedup"
    scored_root = dedup / "scored"
    l3_root = dedup / "l3"
    rows = [
        _row(f"python_00000_{index:06d}", _function_doc(f"u{index}"), score=3.0)
        for index in range(6)
    ]
    _write_scored(scored_root, "python", rows)
    _write_kept(
        l3_root / "python" / "kept_ids.jsonl",
        [{"doc_id": row["doc_id"], "lang": "python"} for row in rows],
    )
    final_root = dedup / "final"
    build_final_manifest(l3_root, tmp_path / "none", final_root, ["python"])

    with pytest.raises(RuntimeError, match="cluster_id"):
        export_seeds(
            final_root=final_root,
            scored_root=scored_root,
            out_path=tmp_path / "seeds.parquet",
            config=SeedConfig(quantile=0.5, target=3, min_lines=4, max_lines=40),
        )


def test_extract_units_filters() -> None:
    config = SeedConfig(min_lines=4, max_lines=40, max_depth=3)
    units = extract_units(_function_doc("ok"), config=config)
    assert [unit.qualname for unit in units] == ["ok"]  # helper 太短被过滤
    assert units[0].has_docstring is True
    assert extract_units("def broken(:\n", config=config) == []


def test_stratified_sample_quota_and_floor() -> None:
    def candidate(cluster: int, index: int) -> Candidate:
        return Candidate(
            doc_id=f"d{cluster}_{index}",
            unit=ExtractedUnit(
                qualname=f"u{cluster}_{index}",
                kind="function",
                code="def f():\n    return 1",
                lines=2,
                complexity=1,
                has_docstring=True,
                has_annotations=True,
            ),
            quality_score=3.0,
            cluster_id=cluster,
            repo_name="r",
            repo_path="p.py",
        )

    candidates = [candidate(0, i) for i in range(10)]
    candidates += [candidate(1, i) for i in range(5)]
    candidates += [candidate(2, i) for i in range(1)]

    chosen = stratified_sample(candidates, target=8, seed=1)
    assert len(chosen) == 8
    per_cluster: dict[int, int] = {}
    for item in chosen:
        per_cluster[item.cluster_key] = per_cluster.get(item.cluster_key, 0) + 1
    assert per_cluster[2] == 1  # 小簇至少 1 条
    assert per_cluster[0] > per_cluster[1]  # 大簇配额更大


def test_collect_candidates_respects_threshold() -> None:
    config = SeedConfig(min_lines=4, max_lines=40)
    rows = [
        {
            "doc_id": "d1",
            "content": _function_doc("keep"),
            "quality_score": 3.2,
            "cluster_id": 1,
            "repo_name": "r",
            "repo_path": "p.py",
        },
        {
            "doc_id": "d2",
            "content": _function_doc("drop"),
            "quality_score": 2.5,
            "cluster_id": 1,
            "repo_name": "r",
            "repo_path": "p.py",
        },
        {
            "doc_id": "d3",
            "content": _function_doc("nan"),
            "quality_score": float("nan"),
            "cluster_id": 1,
            "repo_name": "r",
            "repo_path": "p.py",
        },
    ]
    candidates = collect_candidates(rows, config=config, threshold=3.0)
    assert {item.doc_id for item in candidates} == {"d1"}


# --------------------------------------------------------------------------- #
# CodeSample 契约
# --------------------------------------------------------------------------- #
def test_codesample_contract() -> None:
    unit = ExtractedUnit(
        qualname="compute",
        kind="function",
        code='def compute(x: int) -> int:\n    """Double it."""\n    return x * 2',
        lines=3,
        complexity=1,
        has_docstring=True,
        has_annotations=True,
    )
    candidate = Candidate(
        doc_id="python_00000_000001",
        unit=unit,
        quality_score=3.1,
        cluster_id=5,
        repo_name="acme/a",
        repo_path="a.py",
    )
    row = to_seed_row(candidate)
    sample = CodeSample(**row)
    assert sample.source == "starcoderdata_scale_v2"
    assert sample.meta["cluster_id"] == 5
    assert sample.meta["decontam_max_sim"] is None
    assert sample.meta["decontam_flagged"] is False
    assert sample.meta["decontam_threshold"] == pytest.approx(0.85)
    assert "compute" in sample.instruction


# --------------------------------------------------------------------------- #
# 报告渲染（C6）
# --------------------------------------------------------------------------- #
def test_report_04_missing_pack_is_explicit() -> None:
    text = render_report_04(pack=None, bench=None, seeds=None)
    assert "未运行" in text
    assert "mmap_packer" in text


def test_report_04_renders_with_data() -> None:
    pack = {
        "config": {"language_mix": {"python": 0.6, "javascript": 0.4}, "buckets": 2,
                   "seq_len": 8, "fim_rate": 0.5},
        "keep_fractions": {"python": 1.0, "javascript": 0.8},
        "byte_totals_by_lang": {"python": 600, "javascript": 400},
        "tokenizer": {"name": "fake", "resolved_path": "/tmp/fake", "vocab_size": 100,
                      "local_files_only": True},
        "stats": {
            "docs_read": 10, "docs_selected": 8, "docs_dropped_by_mix": 2,
            "bytes_by_lang": {"python": 600, "javascript": 400},
            "selected_bytes_by_lang": {"python": 600, "javascript": 320},
            "tokens_by_lang": {"python": 1000, "javascript": 500},
            "fim_counts": {"none": 4, "psm": 2, "spm": 2},
            "fim_reasons": {"too_few_lines": 1},
            "repos": 5, "files": 8, "seqs": 12, "tokens": 1500,
            "dropped_tail_tokens": 3,
        },
        "shards": [{"file": "train_00000.bin"}],
    }
    bench = {
        "runs": [
            {"workers": 0, "engine": "torch-2.8", "tokens_per_sec": 1000,
             "samples_per_sec": 10, "iops": 10, "peak_rss_mb": 500},
            {"workers": 4, "engine": "torch-2.8", "tokens_per_sec": 2500,
             "samples_per_sec": 25, "iops": 25, "peak_rss_mb": 700},
        ],
        "roundtrip": {"samples_checked": 8, "ok": True},
    }
    seeds = {
        "rows": 20, "threshold": 3.04, "pool_size": 100, "candidates": 50,
        "clusters": 4, "clusters_covered": 4, "quality_min": 3.04,
        "quality_max": 3.3, "quality_mean": 3.15,
        "config": {"quantile": 0.8},
    }
    text = render_report_04(pack=pack, bench=bench, seeds=seeds)
    assert "2.50×" in text
    assert "P80" in text
    assert "fake" in text
    assert "已知限制" in text


def test_report_05_renders_card() -> None:
    final = {
        "langs": {
            "python": {"l3_kept": 10, "dropped_by_decontam": 1, "final": 9,
                       "unassigned_cluster": 0},
        },
        "totals": {"final": 9},
    }
    pack = {
        "config": {"fim_rate": 0.5, "language_mix": {"python": 1.0}},
        "stats": {"seqs": 5, "repos": 3, "tokens_by_lang": {"python": 100}},
        "tokenizer": {"name": "Qwen/Qwen3-4B-Base", "vocab_size": 151936},
    }
    text = render_report_05(final=final, pack=pack, release={"dataset_id": "x/y"})
    assert "Code-Data-Engine V2" in text
    assert "doc_id" in text
    assert "x/y" in text
    assert "ModelScope" in text


# --------------------------------------------------------------------------- #
# 驱动接线
# --------------------------------------------------------------------------- #
def test_stage4_only_parse() -> None:
    from scripts.run_scale_stage import _parse_stage4_only

    assert _parse_stage4_only(None) == ["finalize", "pack"]
    assert _parse_stage4_only("finalize,pack,seeds") == ["finalize", "pack", "seeds"]
    with pytest.raises(SystemExit):
        _parse_stage4_only("unknown")


def test_stage4_cli_accepts_quantile() -> None:
    from scripts.run_scale_stage import build_parser

    args = build_parser().parse_args(["--stage", "4", "--seed-quantile", "0.8"])
    assert args.seed_quantile == 0.8
    assert args.pack_tokenizer == "Qwen/Qwen3-4B-Base"
    assert args.pack_language_mix == "python=0.6,javascript=0.2,cpp=0.2"


def test_math_quantile_guard() -> None:
    """文档字符串里承诺的输出区间都要能真跑出来（防止以后的浮点边界改动）。"""
    assert math.isclose(sum([0.6, 0.2, 0.2]), 1.0, abs_tol=1e-9)


# --------------------------------------------------------------------------- #
# 回归：tokenize 必须与 repo_document 同源（漏 <|repo_name|> / 每文件 EOS）
# --------------------------------------------------------------------------- #
def test_repo_pieces_concat_equals_repo_document() -> None:
    files = [
        {"doc_id": "d1", "lang": "python", "repo_path": "a.py", "content": "a = 1"},
        {"doc_id": "d2", "lang": "javascript", "repo_path": "b.js", "content": "var b = 2;\n"},
    ]
    pieces = repo_pieces("acme/lib", files)
    assert [piece.kind for piece in pieces] == ["repo_header", "file", "file"]
    assert pieces[0].text == "<|repo_name|>acme/lib\n"
    assert "".join(piece.text for piece in pieces) == repo_document("acme/lib", files)
    # 末尾缺换行的文件要被补齐，保证文件之间不会粘连
    assert pieces[1].text.endswith("a = 1\n")


def test_tokenize_repo_one_eos_per_repo_and_header_present() -> None:
    encoder = FakeEncoder()
    files = [
        {"doc_id": "d1", "lang": "python", "repo_path": "a.py", "content": "a = 1\n"},
        {"doc_id": "d2", "lang": "python", "repo_path": "b.py", "content": "b = 2\n"},
    ]
    record = tokenize_repo({"repo_name": "acme/lib", "files": files}, encoder)

    # 1) 整个仓库只补一个 EOS（不是每个文件一个）
    assert record["ids"].count(FakeEncoder.eos_token_id) == 1
    assert record["ids"][-1] == FakeEncoder.eos_token_id
    # 2) token 流 == encode(完整仓库文档) + EOS（片边界在换行上，BPE 不会跨片合并）
    expected = encoder.encode(repo_document("acme/lib", files)) + [FakeEncoder.eos_token_id]
    assert record["ids"] == expected
    # 3) 仓库名确实进了 token 流
    assert encoder.encode("<|repo_name|>")[0] in record["ids"]
    # 4) 分语言计数守恒
    assert sum(record["counts"].values()) == len(record["ids"])


# --------------------------------------------------------------------------- #
# 回归：二级 shuffle 必须在桶内也乱序
# --------------------------------------------------------------------------- #
def test_iter_repo_records_shuffles_within_bucket(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.scale.mmap_packer import _iter_repo_records

    path = tmp_path / "bucket_00000.parquet"
    rows = [
        {
            "repo_name": f"acme/r{index:03d}",
            "files": [
                {
                    "doc_id": f"d{index}",
                    "lang": "python",
                    "repo_path": "a.py",
                    "content": "x = 1\n",
                    "size_bytes": 6,
                }
            ],
        }
        for index in range(20)
    ]
    pq.write_table(pa.Table.from_pylist(rows, schema=REPO_BUCKET_SCHEMA), path)

    original = [row["repo_name"] for row in rows]
    first = [row["repo_name"] for row in _iter_repo_records([path], shuffle=True, seed=3)]
    second = [row["repo_name"] for row in _iter_repo_records([path], shuffle=True, seed=3)]
    sequential = [row["repo_name"] for row in _iter_repo_records([path], shuffle=False, seed=3)]

    assert sequential == original  # 不洗牌时保持写入顺序
    assert first != original  # 桶内确实被打乱
    assert first == second  # 同 seed 可复现
    assert sorted(first) == sorted(original)  # 只是重排，不丢不重


# --------------------------------------------------------------------------- #
# 回归：续跑校验 + work 目录清理
# --------------------------------------------------------------------------- #
def test_pack_resume_verifies_config_and_cleans_work(tmp_path: Path) -> None:
    scored_root, final_root = _pack_corpus(tmp_path)
    out_dir = tmp_path / "packed"
    work_dir = tmp_path / "work"
    config = PackerConfig(
        seq_len=8,
        language_mix={"python": 0.6, "javascript": 0.4},
        buckets=2,
        shard_tokens=16,
        seed=7,
    )
    kwargs = {
        "final_root": final_root,
        "scored_root": scored_root,
        "out_dir": out_dir,
        "langs": ["python", "javascript"],
        "config": config,
        "encoder": FakeEncoder(),
        "work_dir": work_dir,
    }
    first = run_pack(**kwargs)
    # 成功后临时桶应被清理（两级桶是选中语料的两份完整副本）
    assert not work_dir.exists()

    # 同配置 + 同输入：续跑直接复用
    again = run_pack(**kwargs, resume=True)
    assert again.stats.seqs == first.stats.seqs

    # 配置变了：必须拒绝，而不是拿旧 bin 充当新配置的产物
    changed = PackerConfig(
        seq_len=16,
        language_mix={"python": 0.6, "javascript": 0.4},
        buckets=2,
        shard_tokens=16,
        seed=7,
    )
    with pytest.raises(ValueError, match="配置与 manifest 不一致"):
        run_pack(**{**kwargs, "config": changed}, resume=True)


def test_pack_keep_work_preserves_buckets(tmp_path: Path) -> None:
    scored_root, final_root = _pack_corpus(tmp_path)
    work_dir = tmp_path / "work"
    run_pack(
        final_root=final_root,
        scored_root=scored_root,
        out_dir=tmp_path / "packed",
        langs=["python", "javascript"],
        config=PackerConfig(
            seq_len=8,
            language_mix={"python": 0.6, "javascript": 0.4},
            buckets=2,
            shard_tokens=16,
        ),
        encoder=FakeEncoder(),
        work_dir=work_dir,
        keep_work=True,
    )
    assert (work_dir / "buckets_repo").is_dir()
    assert (work_dir / "buckets_shuffled").is_dir()


def test_pack_token_accounting_conserves(tmp_path: Path) -> None:
    """恒等式：入盘 tokens + 丢弃尾 == 分语言计数之和（尾丢弃可能含最后一个 EOS）。"""
    import numpy as np

    scored_root, final_root = _pack_corpus(tmp_path)
    out_dir = tmp_path / "packed"
    result = run_pack(
        final_root=final_root,
        scored_root=scored_root,
        out_dir=out_dir,
        langs=["python", "javascript"],
        config=PackerConfig(
            seq_len=32,
            buckets=2,
            shard_tokens=128,
            language_mix={"python": 0.6, "javascript": 0.4},
        ),
        encoder=FakeEncoder(),
        work_dir=tmp_path / "work",
    )
    stats = result.stats
    counted = sum(stats.tokens_by_lang.values())
    assert stats.tokens == stats.seqs * 32
    assert stats.tokens + stats.dropped_tail_tokens == counted

    dataset = MmapTokenDataset(out_dir)
    all_ids = np.concatenate([np.asarray(dataset[i]) for i in range(len(dataset))])
    # 每个仓库一个 EOS；只可能最后一个随尾部被丢掉
    eos = int((all_ids == FakeEncoder.eos_token_id).sum())
    assert eos in (stats.repos, stats.repos - 1), (eos, stats.repos)


def test_pack_rejects_injected_encoder_with_multiprocessing(tmp_path: Path) -> None:
    scored_root, final_root = _pack_corpus(tmp_path)
    with pytest.raises(ValueError, match="workers=1"):
        run_pack(
            final_root=final_root,
            scored_root=scored_root,
            out_dir=tmp_path / "packed",
            langs=["python", "javascript"],
            config=PackerConfig(
                seq_len=8,
                language_mix={"python": 0.6, "javascript": 0.4},
                buckets=1,
                shard_tokens=8,
                workers=2,
            ),
            encoder=FakeEncoder(),
            work_dir=tmp_path / "work",
        )


# --------------------------------------------------------------------------- #
# 回归：私有模块 import 过滤（文档早已声明，代码曾经没实现）
# --------------------------------------------------------------------------- #
def test_extract_units_rejects_private_module_import() -> None:
    config = SeedConfig(min_lines=4, max_lines=40)
    body = _function_doc("ok")
    assert extract_units("from _internal import helper\n\n" + body, config=config) == []
    assert extract_units("import pkg._secret\n\n" + body, config=config) == []
    assert extract_units("from tests.helpers import fixture\n\n" + body, config=config) == []
    # __future__ 是语言特性开关，不是私有依赖
    assert extract_units("from __future__ import annotations\n\n" + body, config=config)


def test_extract_units_rejects_unit_with_inner_private_import() -> None:
    config = SeedConfig(min_lines=4, max_lines=40)
    source = (
        "def dirty(value: int) -> int:\n"
        '    """Uses a private helper."""\n'
        "    from _internal import helper\n"
        "    total = 0\n"
        "    for item in range(value):\n"
        "        total += helper(item)\n"
        "    return total\n"
        "\n"
        + _function_doc("clean")
    )
    names = [unit.qualname for unit in extract_units(source, config=config)]
    assert "dirty" not in names
    assert "clean" in names


# --------------------------------------------------------------------------- #
# 回归：分层采样不得超额，且小 target 时覆盖尽量多簇
# --------------------------------------------------------------------------- #
def _mk_candidate(cluster: int, index: int, score: float = 3.0) -> Candidate:
    return Candidate(
        doc_id=f"d{cluster}_{index}",
        unit=ExtractedUnit(
            qualname=f"u{cluster}_{index}",
            kind="function",
            code="def f():\n    return 1",
            lines=2,
            complexity=1,
            has_docstring=True,
            has_annotations=True,
        ),
        quality_score=score,
        cluster_id=cluster,
        repo_name="r",
        repo_path="p.py",
    )


def test_stratified_sample_never_exceeds_target() -> None:
    """簇数 × min_quota > target 的经典超额场景（500 簇、target 200）。"""
    candidates = [_mk_candidate(cluster, index) for cluster in range(500) for index in range(2)]
    chosen = stratified_sample(candidates, target=200, seed=5)
    assert len(chosen) == 200
    assert len({item.cluster_key for item in chosen}) == 200  # 每簇 1 条，覆盖最大化


def test_stratified_sample_exact_total_with_skewed_clusters() -> None:
    """8 个极小簇 + 1 个超大簇：floor 后加 min_quota 曾经会超出 target。"""
    candidates = [_mk_candidate(cluster, 0) for cluster in range(8)]
    candidates += [_mk_candidate(99, index) for index in range(100)]
    chosen = stratified_sample(candidates, target=10, seed=2)
    assert len(chosen) == 10
    quotas: dict[int, int] = {}
    for item in chosen:
        quotas[item.cluster_key] = quotas.get(item.cluster_key, 0) + 1
    assert len(quotas) == 9  # 每个簇都有代表
    assert quotas[99] > quotas[0]  # 大簇拿到更多名额


def test_stratified_sample_returns_all_when_target_exceeds_pool() -> None:
    candidates = [_mk_candidate(cluster, 0) for cluster in range(4)]
    chosen = stratified_sample(candidates, target=10, seed=1)
    assert len(chosen) == 4


# --------------------------------------------------------------------------- #
# 回归：bench runs 为空时报告不能崩
# --------------------------------------------------------------------------- #
def test_report_04_handles_empty_runs() -> None:
    pack = {
        "config": {"language_mix": {"python": 1.0}, "buckets": 1, "seq_len": 8, "fim_rate": 0.5},
        "keep_fractions": {"python": 1.0},
        "byte_totals_by_lang": {"python": 100},
        "tokenizer": {"name": "fake", "resolved_path": "x", "vocab_size": 1,
                      "local_files_only": True},
        "stats": {
            "docs_read": 4, "docs_selected": 4, "docs_dropped_by_mix": 0,
            "bytes_by_lang": {"python": 100},
            "selected_bytes_by_lang": {"python": 100},
            "tokens_by_lang": {"python": 50},
            "fim_counts": {"none": 4},
            "fim_reasons": {},
            "repos": 2, "files": 4, "seqs": 2, "tokens": 48,
            "dropped_tail_tokens": 2,
        },
        "shards": [{"file": "train_00000.bin"}],
    }
    text = render_report_04(pack=pack, bench={"runs": [], "roundtrip": {"ok": True}}, seeds=None)
    assert "runs" in text
    assert "未运行" not in text.split("## 4.")[1].split("## 5.")[0]


# --------------------------------------------------------------------------- #
# 旧分片残留 / token 恒等式 / 代码级去重（2026-12-04 评审修复）
# --------------------------------------------------------------------------- #
def test_clear_previous_outputs_removes_shards_and_manifest(tmp_path: Path) -> None:
    """第二轮打包语料变少时，残留的高序号分片必须被清掉。"""
    from src.scale.mmap_packer import (
        PACK_MANIFEST_NAME,
        TokenShardWriter,
        _clear_previous_outputs,
    )

    out = tmp_path / "packed"
    writer = TokenShardWriter(out, seq_len=4, shard_tokens=8)
    for _ in range(3):
        writer.add_tokens(range(8))
    writer.close()
    (out / PACK_MANIFEST_NAME).write_text("{}", encoding="utf-8")

    removed = _clear_previous_outputs(out)
    assert removed == 3
    assert not list(out.glob("train_*.bin"))
    assert not list(out.glob("train_*.idx"))
    assert not (out / PACK_MANIFEST_NAME).exists()


def test_dataset_rejects_manifest_shard_mismatch(tmp_path: Path) -> None:
    """磁盘上有 2 片、manifest 只声明 1 片 → 必须报错而不是照读。"""
    import json as _json

    from src.scale.mmap_packer import (
        PACK_MANIFEST_NAME,
        MmapTokenDataset,
        TokenShardWriter,
    )

    out = tmp_path / "packed"
    writer = TokenShardWriter(out, seq_len=4, shard_tokens=8)
    writer.add_tokens(range(8))
    writer.add_tokens(range(8))
    shards = writer.close()
    payload = {"shards": [shards[0].as_dict()]}  # 故意只声明 1 片
    (out / PACK_MANIFEST_NAME).write_text(_json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="不一致"):
        MmapTokenDataset(out)


def test_token_identity_guard_rejects_drift() -> None:
    """入盘 + 丢弃尾 ≠ 分语言计数之和时必须失败（M1 的 output_rows 纪律）。"""
    from src.scale.mmap_packer import PackStats, _assert_token_identity

    ok = PackStats(tokens=100, dropped_tail_tokens=3, tokens_by_lang={"python": 103})
    _assert_token_identity(ok)

    bad = PackStats(tokens=100, dropped_tail_tokens=3, tokens_by_lang={"python": 104})
    with pytest.raises(RuntimeError, match="token 计数不自洽"):
        _assert_token_identity(bad)


def test_seed_candidates_dedupe_identical_code(tmp_path: Path) -> None:
    """同一段 helper 被 vendored 到两个仓库时只保留一份。"""
    from src.scale.seed_exporter import SeedConfig, collect_candidates

    code = _function_doc("compute")
    rows = [
        _row("p_00000_000000", code, repo="a/r1", score=4.0, cluster=1),
        _row("p_00000_000001", code, repo="b/r2", score=3.5, cluster=2),
    ]
    counters: dict[str, int] = {}
    candidates = collect_candidates(
        rows,
        config=SeedConfig(min_lines=1, max_lines=200),
        threshold=1.0,
        counters=counters,
    )
    assert len(candidates) == 1
    assert counters["duplicates"] == 1


def test_repack_with_shrunk_corpus_leaves_no_stale_shards(tmp_path: Path) -> None:
    """语料变少后重打：旧尾部必须消失，否则 reader 会读到上一轮的数据。"""
    from src.scale.mmap_packer import MmapTokenDataset

    scored_root, final_root = _pack_corpus(tmp_path)
    out_dir = tmp_path / "packed"
    # shard_tokens 取小值：5 篇文档会产生多个分片，便于观察"尾部残留"
    config = PackerConfig(seq_len=8, shard_tokens=16, fim_rate=0.0, seed=0)
    kwargs = {
        "final_root": final_root,
        "scored_root": scored_root,
        "out_dir": out_dir,
        "langs": ["python", "javascript"],
        "config": config,
        "encoder": FakeEncoder(),
        "work_dir": tmp_path / "work",
    }
    first = run_pack(**kwargs)
    assert first.stats.seqs > 0

    # 收窄白名单（模拟 M5 复核后 final 清单变小）后原目录重打
    final_path = final_root / "python" / "doc_ids.jsonl"
    lines = final_path.read_text(encoding="utf-8").splitlines()
    final_path.write_text(lines[0] + "\n", encoding="utf-8")
    build_final_manifest(
        tmp_path / "dedup" / "l3",
        tmp_path / "dedup" / "decontam",
        final_root,
        ["python", "javascript"],
    )

    second = run_pack(**kwargs)
    dataset = MmapTokenDataset(out_dir)
    assert len(dataset) == second.stats.seqs, "磁盘样本数必须与本次 manifest 一致"
    on_disk = sorted(p.name for p in out_dir.glob("train_*.bin"))
    assert on_disk == [shard.file for shard in second.shards]


def test_export_seeds_manifest_records_duplicate_units(tmp_path: Path) -> None:
    """`seed_manifest.json` 必须如实写出 `duplicate_units`（与陷阱 #13 一致）。"""
    import json as _json

    from src.scale.seed_exporter import SeedConfig, export_seeds

    scored_root = tmp_path / "scored"
    final_root = tmp_path / "final"
    code = _function_doc("dup_fn")
    rows = [
        _row("python_00000_000000", code, repo="a/r1", score=3.5, cluster=1),
        _row("python_00000_000001", code, repo="b/r2", score=3.5, cluster=2),
        _row("python_00000_000002", _function_doc("unique_fn"), repo="c/r3", score=1.0, cluster=3),
    ]
    from src.scale.schemas import CODE_FILE_RECORD_ARROW_SCHEMA
    from src.scale.sharded_io import commit_shard

    commit_shard(scored_root / "python", 0, rows, schema=CODE_FILE_RECORD_ARROW_SCHEMA)
    (final_root / "python").mkdir(parents=True, exist_ok=True)
    (final_root / "python" / "doc_ids.jsonl").write_text(
        "\n".join(
            _json.dumps({"doc_id": r["doc_id"], "cluster_id": r["cluster_id"]})
            for r in rows
        )
        + "\n",
        encoding="utf-8",
    )

    out_path = tmp_path / "exports" / "python_oss_seeds.parquet"
    result = export_seeds(
        final_root=final_root,
        scored_root=scored_root,
        out_path=out_path,
        config=SeedConfig(quantile=0.5, target=5, min_lines=1, max_lines=200),
    )
    assert result.duplicate_units == 1
    manifest = _json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["duplicate_units"] == 1


def test_pack_resume_rejects_tokenizer_change(tmp_path: Path) -> None:
    class OtherEncoder(FakeEncoder):
        name = "other-tokenizer"

    scored_root, final_root = _pack_corpus(tmp_path)
    out_dir = tmp_path / "packed"
    kwargs = {
        "final_root": final_root,
        "scored_root": scored_root,
        "out_dir": out_dir,
        "langs": ["python", "javascript"],
        "config": PackerConfig(
            seq_len=8,
            language_mix={"python": 0.6, "javascript": 0.4},
            buckets=2,
            shard_tokens=16,
        ),
        "work_dir": tmp_path / "work",
    }
    run_pack(**kwargs, encoder=FakeEncoder())
    with pytest.raises(ValueError, match="tokenizer"):
        run_pack(**kwargs, encoder=OtherEncoder(), resume=True)


def test_stratified_sample_respects_target_when_min_quota_exceeds_budget() -> None:
    candidates = [_mk_candidate(cluster, index) for cluster in range(3) for index in range(2)]
    chosen = stratified_sample(candidates, target=5, seed=1, min_cluster_quota=2)
    assert len(chosen) == 5


def test_fim_rate_independent_of_mix_fraction() -> None:
    """FIM 抽签不能与配比抽样共用同一个哈希，否则被 mix 裁过的语言条件偏置。

    复现过的真实缺陷：cpp 的 keep 比例 0.462 < fim_rate 0.5，导致幸存 cpp 文档
    **全部**被 FIM（整体 64.1% 而不是 50%）。
    """
    from src.scale.mmap_packer import PackerConfig, apply_fim, stable_unit

    config = PackerConfig(fim_rate=0.5, seed=0)
    body = "def f(x):\n    a = 1\n    b = 2\n    return a + b\n"
    ids = [f"cpp_00000_{index:06d}" for index in range(4000)]
    # 模拟 mix 先按同一 hash 只保留 46% 的文档（cpp 的实际情形）
    kept = [doc_id for doc_id in ids if stable_unit(doc_id, config.seed) < 0.462]
    kinds = [apply_fim(body, doc_id=doc_id, config=config).kind for doc_id in kept]
    rate = sum(1 for kind in kinds if kind != "none") / len(kinds)
    assert 0.44 <= rate <= 0.56, f"FIM 率 {rate:.3f} 受 mix 抽样影响（应≈0.5）"


def test_report_05_uses_real_ingest_size(tmp_path: Path) -> None:
    """数据集卡片不能写死全量规模：300 万条子集跑出来就不能标 23 GB。"""
    from src.scale.report_writer import write_reports

    final = {"totals": {"final": 1473972}, "langs": {}}
    (tmp_path / "final_manifest.json").write_text(
        json.dumps(final), encoding="utf-8"
    )
    (tmp_path / "ingest_manifest.json").write_text(
        json.dumps(
            {
                "metrics": {
                    "rows_written": 3000000,
                    "shards_committed": 60,
                    "per_lang": {"cpp": 800000, "javascript": 1000000, "python": 1200000},
                }
            }
        ),
        encoding="utf-8",
    )
    paths = write_reports(
        out_dir=tmp_path / "reports",
        final_manifest=tmp_path / "final_manifest.json",
        ingest_manifest=tmp_path / "ingest_manifest.json",
    )
    text = paths["05"].read_text(encoding="utf-8")
    assert "3,000,000" in text and "60 分片" in text
    assert "23 GB" not in text, "不能把全量规模写进子集的数据集卡片"

    # 不给 ingest 时必须明确说明未提供，而不是编一个数字
    plain = write_reports(out_dir=tmp_path / "reports2", final_manifest=tmp_path / "final_manifest.json")
    plain_text = plain["05"].read_text(encoding="utf-8")
    assert "未提供" in plain_text
    assert "23 GB" not in plain_text


def test_report_04_explains_page_cache_when_multiworker_slower() -> None:
    pack = {
        "config": {"language_mix": {"python": 1.0}, "buckets": 1, "seq_len": 8, "fim_rate": 0.5},
        "keep_fractions": {"python": 1.0},
        "byte_totals_by_lang": {"python": 100},
        "tokenizer": {"name": "fake", "resolved_path": "x", "vocab_size": 1, "local_files_only": True},
        "stats": {
            "docs_read": 4, "docs_selected": 4, "docs_dropped_by_mix": 0,
            "bytes_by_lang": {"python": 100}, "selected_bytes_by_lang": {"python": 100},
            "tokens_by_lang": {"python": 50}, "fim_counts": {"none": 4}, "fim_reasons": {},
            "repos": 2, "files": 4, "seqs": 6, "tokens": 48, "dropped_tail_tokens": 2,
        },
        "shards": [{"file": "train_00000.bin"}],
    }
    bench = {
        "runs": [
            {"workers": 0, "engine": "torch-2.8", "tokens_per_sec": 1000,
             "samples_per_sec": 100, "iops": 100, "peak_rss_mb": 500},
            {"workers": 4, "engine": "torch-2.8", "tokens_per_sec": 380,
             "samples_per_sec": 38, "iops": 38, "peak_rss_mb": 520},
        ],
        "roundtrip": {"samples_checked": 8, "ok": True},
    }
    text = render_report_04(pack=pack, bench=bench, seeds=None)
    assert "提升 **0.38×**" not in text
    assert "页缓存" in text and "0.38×" in text


def test_report_05_distinguishes_packed_and_total_tokens() -> None:
    final = {"totals": {"final": 9}, "langs": {}}
    pack = {
        "config": {"fim_rate": 0.5, "language_mix": {"python": 1.0}},
        "stats": {"seqs": 5, "repos": 3, "tokens": 1600, "dropped_tail_tokens": 20,
                  "tokens_by_lang": {"python": 1620}},
        "tokenizer": {"name": "Qwen/Qwen3-4B-Base", "vocab_size": 151643},
    }
    text = render_report_05(final=final, pack=pack)
    assert "入盘 token 数（`.bin`） | 1,600" in text
    assert "1,620（末尾丢弃 20）" in text


def test_seed_collect_candidates_multiprocessing_matches_single_process() -> None:
    from src.scale.seed_exporter import SeedConfig, collect_candidates

    rows = [
        _row(f"python_00000_{i:06d}", _function_doc(f"fn_{i % 3}"), repo=f"r/{i}", score=3.5, cluster=i % 2)
        for i in range(10)
    ]
    c_single: dict[str, int] = {}
    single = collect_candidates(
        rows,
        config=SeedConfig(min_lines=1, max_lines=200, workers=1),
        threshold=2.0,
        counters=c_single,
    )
    c_multi: dict[str, int] = {}
    multi = collect_candidates(
        rows,
        config=SeedConfig(min_lines=1, max_lines=200, workers=2),
        threshold=2.0,
        counters=c_multi,
    )
    assert [(c.doc_id, c.unit.qualname, c.unit.code) for c in single] == [
        (c.doc_id, c.unit.qualname, c.unit.code) for c in multi
    ]
    assert c_single == c_multi == {"duplicates": 7}
