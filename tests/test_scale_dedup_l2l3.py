"""L2 MinHash 与 L3 SemDeDup 的单测（M2）。

* MinHash 部分只需要 `datasketch`（核心依赖）+ tree-sitter，本地可全跑；
* SemDeDup 的簇内逻辑与 O(N²) 基线是**纯 numpy**，本地可跑；只有 `train_kmeans` /
`assign_clusters` 需要 `faiss`，用 `pytest.importorskip` 保护。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.scale.minhash_external import (
    ID_TOKEN,
    NUM_TOKEN,
    STR_TOKEN,
    MinhashConfig,
    UnionFind,
    band_keys,
    build_buckets,
    build_signatures,
    dedup_minhash,
    find_duplicates,
    normalise_tokens,
    select_removals,
    shingles,
    signature_int,
)
from src.scale.schemas import hash_content
from src.scale.semdedup_faiss import (
    bruteforce_dedup,
    dedup_cluster,
    normalise_rows,
    semdedup,
)
from src.scale.sharded_io import commit_shard, load_done_records

PY_A = (
    "def compute_alpha(values):\n"
    "    total = 0\n"
    "    for item in values:\n"
    "        total += item * 3\n"
    "    return total\n"
)
PY_B = (
    "def compute_beta(rows):\n"
    "    acc = 0\n"
    "    for entry in rows:\n"
    "        acc += entry * 3\n"
    "    return acc\n"
)
PY_C = (
    "class Store:\n"
    "    def __init__(self):\n"
    "        self.items = {}\n"
    "\n"
    "    def put(self, key, value):\n"
    "        self.items[key] = value\n"
    "        return len(self.items)\n"
)


def _require_tree_sitter() -> None:
    from src.scale.tree_sitter_utils import tree_sitter_available

    if not tree_sitter_available():
        pytest.skip("tree-sitter grammar backend not installed")


# --------------------------------------------------------------------------- #
# Token 化
# --------------------------------------------------------------------------- #
def test_tokenisation_replaces_identifiers_strings_numbers() -> None:
    _require_tree_sitter()
    source = 'VALUE = 42\nNAME = "hello"\n\ndef f(x):\n    return x + VALUE\n'
    tokens = normalise_tokens("python", source)
    assert ID_TOKEN in tokens
    assert STR_TOKEN in tokens
    assert NUM_TOKEN in tokens
    # 关键字保留
    assert "def" in tokens and "return" in tokens
    # 原始标识符与字面量不再出现
    assert "VALUE" not in tokens
    assert "hello" not in tokens
    assert "42" not in tokens


def test_tokenisation_is_name_invariant() -> None:
    """同结构不同命名必须产出相同 token 序列 —— 这是 L2 去重的前提。"""
    _require_tree_sitter()
    assert normalise_tokens("python", PY_A) == normalise_tokens("python", PY_B)


def test_tokenisation_keeps_structurally_different_code_distinct() -> None:
    _require_tree_sitter()
    assert normalise_tokens("python", PY_A) != normalise_tokens("python", PY_C)


def test_tokenisation_drops_comments() -> None:
    _require_tree_sitter()
    with_comment = "# leading note\nx = 1\n"
    without = "x = 1\n"
    assert normalise_tokens("python", with_comment) == normalise_tokens("python", without)


def test_tokenisation_of_empty_document() -> None:
    _require_tree_sitter()
    assert normalise_tokens("python", "   \n\t") == []


def test_tokenisation_works_for_all_three_languages() -> None:
    _require_tree_sitter()
    cases = {
        "python": "def f(x):\n    return x + 1\n",
        "javascript": "function f(x) {\n  return x + 1;\n}\n",
        "cpp": "int f(int x) {\n  return x + 1;\n}\n",
    }
    for lang, source in cases.items():
        tokens = normalise_tokens(lang, source)
        assert tokens, f"{lang} 未产出 token"
        assert ID_TOKEN in tokens


# --------------------------------------------------------------------------- #
# Shingle / 签名 / 分桶
# --------------------------------------------------------------------------- #
def test_shingles_count_and_content() -> None:
    assert shingles(["a", "b", "c"], 2) == ["a b", "b c"]
    assert shingles(["a"], 2) == ["a"]
    assert shingles([], 2) == []


def test_shingle_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        shingles(["a"], 0)


def test_signature_is_deterministic() -> None:
    _require_tree_sitter()
    tokens = normalise_tokens("python", PY_A)
    config = MinhashConfig(num_perm=32, bands=8)
    first = signature_int(tokens, config=config)
    second = signature_int(tokens, config=config)
    assert first == second
    assert len(first) == 32


def test_identical_documents_have_identical_signatures() -> None:
    _require_tree_sitter()
    config = MinhashConfig(num_perm=32, bands=8)
    left = signature_int(normalise_tokens("python", PY_A), config=config)
    right = signature_int(normalise_tokens("python", PY_B), config=config)
    assert left == right, "归一化后同结构文档的签名必须一致"


def test_band_keys_count_matches_config() -> None:
    config = MinhashConfig(num_perm=32, bands=8)
    signature = list(range(32))
    keys = band_keys(signature, config=config)
    assert len(keys) == 8
    assert [band for band, _ in keys] == list(range(8))


def test_config_rejects_indivisible_num_perm() -> None:
    # 规范里的 b=14/20 不能整除 128/256，必须显式拒绝而不是静默取整
    with pytest.raises(ValueError):
        MinhashConfig(num_perm=128, bands=14)


def test_config_threshold_and_rows() -> None:
    config = MinhashConfig(num_perm=128, bands=16)
    assert config.rows_per_band == 8
    assert 0.7 < config.approximate_threshold < 0.85


# --------------------------------------------------------------------------- #
# 并查集
# --------------------------------------------------------------------------- #
def test_union_find_merges_and_detects_redundancy() -> None:
    union = UnionFind()
    assert union.union("a", "b") is True
    assert union.union("b", "c") is True
    assert union.union("a", "c") is False
    assert union.find("c") == union.find("a")
    assert len(union) == 3


def test_union_find_find_registers_unknown_items() -> None:
    union = UnionFind()
    assert union.find("solo") == "solo"
    assert len(union) == 1


# --------------------------------------------------------------------------- #
# L2 端到端
# --------------------------------------------------------------------------- #
def _row(index: int, content: str) -> dict:
    return {
        "doc_id": f"python_00000_{index:06d}",
        "lang": "python",
        "content": content,
        "repo_name": "acme/r",
        "repo_path": f"src/m{index}.py",
        "license": "mit",
        "size_bytes": len(content.encode()),
        "content_sha256": hash_content(content),
        "ast_metrics_json": "{}",
        "quality_score": float("nan"),
        "cluster_id": None,
    }


@pytest.fixture
def l2_input(tmp_path: Path) -> Path:
    """一个分片：PY_A 与 PY_B 语义重复，PY_C 独立。"""
    shard_dir = tmp_path / "in"
    commit_shard(
        shard_dir,
        0,
        [_row(0, PY_A), _row(1, PY_B), _row(2, PY_C)],
    )
    return shard_dir


def test_build_signatures_writes_every_document(l2_input: Path, tmp_path: Path) -> None:
    _require_tree_sitter()
    config = MinhashConfig(num_perm=32, bands=8)
    stats = build_signatures(l2_input, tmp_path / "sig", config=config)
    assert stats["documents"] == 3
    assert list((tmp_path / "sig").glob("*.parquet"))


def test_short_documents_are_skipped(tmp_path: Path) -> None:
    _require_tree_sitter()
    shard_dir = tmp_path / "in"
    commit_shard(shard_dir, 0, [_row(0, "x = 1\n")])
    config = MinhashConfig(num_perm=32, bands=8, min_tokens=50)
    stats = build_signatures(shard_dir, tmp_path / "sig", config=config)
    assert stats["documents"] == 0
    assert stats["skipped_short"] == 1


def test_build_buckets_creates_one_file_per_band(l2_input: Path, tmp_path: Path) -> None:
    _require_tree_sitter()
    config = MinhashConfig(num_perm=32, bands=8)
    build_signatures(l2_input, tmp_path / "sig", config=config)
    stats = build_buckets(tmp_path / "sig", tmp_path / "buckets", config=config)
    assert stats["bands"] == 8
    assert len(list((tmp_path / "buckets").glob("band_*.parquet"))) == 8


def test_find_duplicates_detects_the_pair(l2_input: Path, tmp_path: Path) -> None:
    _require_tree_sitter()
    config = MinhashConfig(num_perm=64, bands=16, shingle_size=3)
    build_signatures(l2_input, tmp_path / "sig", config=config)
    build_buckets(tmp_path / "sig", tmp_path / "buckets", config=config)
    duplicates, stats = find_duplicates(tmp_path / "buckets", config=config)
    assert stats["duplicate_clusters"] == 1
    assert stats["duplicate_documents"] == 1
    members = next(iter(duplicates.values()))
    assert "python_00000_000000" in members
    assert "python_00000_000001" in members


def test_select_removals_prefers_higher_quality() -> None:
    duplicates = {"root": ["d_low", "d_high", "d_mid"]}
    quality = {"d_low": 1.0, "d_high": 5.0, "d_mid": 3.0}
    assert select_removals(duplicates, quality=quality) == ["d_low", "d_mid"]


def test_select_removals_is_deterministic_without_quality() -> None:
    duplicates = {"root": ["b", "a", "c"]}
    assert select_removals(duplicates) == ["b", "c"]
    assert select_removals(duplicates) == ["b", "c"]


def test_dedup_minhash_end_to_end_removes_one(l2_input: Path, tmp_path: Path) -> None:
    _require_tree_sitter()
    config = MinhashConfig(num_perm=64, bands=16, shingle_size=3)
    result = dedup_minhash(
        l2_input, tmp_path / "out", config=config, work_dir=tmp_path / "work"
    )
    assert result.rows_in == 3
    assert result.rows_out == 2, "PY_A/PY_B 是同一模板，应去掉一条"
    assert result.duplicate_documents == 1
    assert sorted(load_done_records(tmp_path / "out")) == [0]
    assert result.summary()["removal_rate"] == pytest.approx(1 / 3)


# --------------------------------------------------------------------------- #
# L3 SemDeDup（纯 numpy 部分）
# --------------------------------------------------------------------------- #
def test_normalise_rows_makes_unit_vectors() -> None:
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalised = normalise_rows(matrix)
    assert np.allclose(np.linalg.norm(normalised[0]), 1.0)
    assert np.allclose(normalised[1], 0.0), "零向量保持为零，不产生 NaN"


def test_dedup_cluster_keeps_one_of_near_duplicates() -> None:
    matrix = np.array([[1.0, 0.0], [0.999, 0.01], [0.0, 1.0]], dtype=np.float32)
    kept = dedup_cluster(matrix, threshold=0.95)
    assert len(kept) == 2
    assert 2 in kept


def test_dedup_cluster_prefers_higher_quality() -> None:
    matrix = np.array([[1.0, 0.0], [0.999, 0.001]], dtype=np.float32)
    kept = dedup_cluster(matrix, threshold=0.95, quality=np.array([1.0, 5.0]))
    assert kept == [1], "保留质量分更高的第 2 行"


def test_dedup_cluster_on_single_row() -> None:
    assert dedup_cluster(np.array([[1.0, 0.0]], dtype=np.float32)) == [0]


def test_dedup_cluster_on_empty_matrix() -> None:
    assert dedup_cluster(np.zeros((0, 4), dtype=np.float32)) == []


def test_bruteforce_agrees_with_greedy_on_small_input() -> None:
    rng = np.random.default_rng(3)
    matrix = rng.normal(size=(30, 8)).astype(np.float32)
    quality = np.linspace(5.0, 0.0, 30)
    greedy = dedup_cluster(matrix, threshold=0.9, quality=quality)
    brute = bruteforce_dedup(matrix, threshold=0.9, quality=quality, batch=7)
    assert greedy == brute


def test_bruteforce_handles_empty() -> None:
    assert bruteforce_dedup(np.zeros((0, 4), dtype=np.float32)) == []


# --------------------------------------------------------------------------- #
# L3 聚类（缺 faiss 时跳过）
# --------------------------------------------------------------------------- #
def test_semdedup_with_faiss_removes_duplicates() -> None:
    pytest.importorskip("faiss")
    rng = np.random.default_rng(11)
    base = rng.normal(size=(4, 16)).astype(np.float32)
    # 每个中心复制 3 份并加极小噪声 → 每簇应只留 1 条
    duplicates = []
    for centre in base:
        for _ in range(3):
            duplicates.append(centre + rng.normal(scale=0.001, size=16))
    vectors = np.vstack(duplicates).astype(np.float32)
    doc_ids = [f"d{index:03d}" for index in range(vectors.shape[0])]

    result = semdedup(vectors, doc_ids, clusters=4, threshold=0.95)
    assert result.rows_in == 12
    assert result.rows_kept == 4, "每个中心只应留下 1 条"
    assert result.removed == 8
    assert result.clusters == 4
    assert result.documents_per_sec is not None


def test_semdedup_on_empty_input() -> None:
    result = semdedup(np.zeros((0, 8), dtype=np.float32), [], clusters=4)
    assert result.rows_in == 0
    assert result.rows_kept == 0


def test_semdedup_rejects_mismatched_ids() -> None:
    with pytest.raises(ValueError):
        semdedup(np.zeros((2, 4), dtype=np.float32), ["only-one"], clusters=1)


def test_l2_lang_filter_only_processes_one_language(tmp_path: Path) -> None:
    """L1 输出是混合语言，L2 的 tokenizer 分语言，因此必须能按语言切分。"""
    _require_tree_sitter()
    from src.scale.minhash_external import build_signatures

    shard_dir = tmp_path / "in"
    py = PY_A
    js = "function f(x) {\n  return x + 1;\n}\n" * 2
    commit_shard(
        shard_dir,
        0,
        [_row(0, py), _row(1, py), {**_row(2, js), "doc_id": "js_00000_000002", "lang": "javascript"}],
    )
    config = MinhashConfig(num_perm=32, bands=8)
    py_stats = build_signatures(shard_dir, tmp_path / "sig_py", config=config, lang="python")
    js_stats = build_signatures(shard_dir, tmp_path / "sig_js", config=config, lang="javascript")
    assert py_stats["documents"] == 2
    assert js_stats["documents"] == 1


def test_lang_filter_step_drops_other_languages() -> None:
    pytest.importorskip("datatrove")
    from datatrove.data import Document

    from src.scale.datatrove_minhash import lang_filter_step

    docs = [
        Document(text="a", id="1", metadata={"lang": "python"}),
        Document(text="b", id="2", metadata={"lang": "cpp"}),
        Document(text="c", id="3", metadata={"lang": "python"}),
    ]
    kept = list(lang_filter_step("python").run(docs))
    assert [doc.id for doc in kept] == ["1", "3"]


def test_semdedup_can_collect_kept_ids_and_clusters() -> None:
    pytest.importorskip("faiss")
    rng = np.random.default_rng(5)
    base = rng.normal(size=(3, 12)).astype(np.float32)
    vectors = np.vstack([b + rng.normal(scale=0.001, size=12) for b in base for _ in range(2)])
    doc_ids = [f"d{i:02d}" for i in range(vectors.shape[0])]
    result = semdedup(vectors, doc_ids, clusters=3, threshold=0.95, collect_ids=True)
    assert len(result.kept_ids) == result.rows_kept == 3
    assert set(result.cluster_of) == set(result.kept_ids)
    assert result.summary()["kept_ids_collected"] == 3
