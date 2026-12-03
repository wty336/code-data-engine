"""数据集元数据前缀剥离的单测（M1 收口期发现的真实缺陷）。

背景：`bigcode/starcoderdata` 有约 **36%** 的文档在开头插入了
`<reponame>owner/repo` / `<filename>path` / `<gh_stars>N` 这类标记。它不是代码，而且会让
tree-sitter 把整份文件包进一个 ERROR 节点（`error_byte_ratio = 1.0`）。

2026-12-03 在 3000 条真实分片上实测 R4 拒绝率：

| 语言 | 剥离前 | 剥离后 |
| :--- | ---: | ---: |
| javascript | 48.6% | **2.2%** |
| cpp | 9.7% | 2.5% |
| python | 0.4% | 0.2% |

python 侥幸通过是因为 `<a>x<b>y` 在 Python 里是合法的链式比较。这些测试把这个行为钉住。
"""

from __future__ import annotations

from src.scale.ingest import IngestStats, convert_row
from src.scale.schemas import strip_metadata_prefix


# --------------------------------------------------------------------------- #
# strip_metadata_prefix
# --------------------------------------------------------------------------- #
def test_strips_single_line_header() -> None:
    text, removed = strip_metadata_prefix("<reponame>owner/repo\ncode()\n")
    assert text == "code()\n"
    assert removed > 0


def test_strips_inline_markers_on_one_line() -> None:
    text, _ = strip_metadata_prefix(
        "<reponame>olgn/bids-validator<filename>bids/x.js\nmodule.exports = {}\n"
    )
    assert text == "module.exports = {}\n"


def test_strips_multiple_header_lines() -> None:
    text, _ = strip_metadata_prefix(
        "<reponame>a/b\n<filename>c.js\n<gh_stars>0\nexport const a = 1;\n"
    )
    assert text == "export const a = 1;\n"


def test_consumes_blank_line_after_header() -> None:
    text, _ = strip_metadata_prefix("<reponame>x<gh_stars>42\n\ncode()\n")
    assert text == "code()\n"


def test_leaves_plain_code_untouched() -> None:
    for source in ("export const a = 1;\n", "def f():\n    return 1\n", "int main() {}\n"):
        text, removed = strip_metadata_prefix(source)
        assert text == source
        assert removed == 0


def test_does_not_strip_jsx_at_start() -> None:
    """`<div>` 是合法代码，不能当元数据头剥掉。"""
    source = '<div className="x">hi</div>\n'
    text, removed = strip_metadata_prefix(source)
    assert text == source
    assert removed == 0


def test_does_not_strip_marker_deep_in_body() -> None:
    source = "const tpl = `<reponame>x`;\nmore();\n"
    text, removed = strip_metadata_prefix(source)
    assert text == source
    assert removed == 0


def test_handles_empty_string() -> None:
    assert strip_metadata_prefix("") == ("", 0)


def test_respects_scan_window() -> None:
    """只扫描开头 1024 字符：正文深处的同名标记不会被误剥。"""
    filler = "x = 1\n" * 300  # 1800 字符
    source = filler + "<reponame>late\ncode()\n"
    text, removed = strip_metadata_prefix(source)
    assert text == source
    assert removed == 0


# --------------------------------------------------------------------------- #
# convert_row 集成
# --------------------------------------------------------------------------- #
def _raw(content: str) -> dict:
    return {
        "content": content,
        "max_stars_repo_name": "acme/r",
        "max_stars_repo_path": "src/a.py",
        "max_stars_repo_licenses": ["mit"],
    }


def test_convert_row_strips_header_and_counts() -> None:
    stats = IngestStats()
    record = convert_row(
        _raw("<reponame>acme/r\n<filename>src/a.py\nfrom x import y\n"),
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert record is not None
    assert record["content"] == "from x import y\n"
    assert stats.stripped_metadata_prefix == 1
    assert record["size_bytes"] == len(b"from x import y\n")


def test_convert_row_hashes_the_stripped_content() -> None:
    """剥离必须发生在算哈希之前，否则同内容不同头会被当成两份。"""
    from src.scale.schemas import hash_content

    with_header = convert_row(
        _raw("<reponame>acme/r\ncode()\n"), lang="python", shard_index=0, row_index=0, stats=IngestStats()
    )
    without_header = convert_row(
        _raw("code()\n"), lang="python", shard_index=0, row_index=1, stats=IngestStats()
    )
    assert with_header is not None and without_header is not None
    assert with_header["content_sha256"] == without_header["content_sha256"]
    assert with_header["content_sha256"] == hash_content("code()\n")


def test_convert_row_drops_document_that_is_only_a_header() -> None:
    stats = IngestStats()
    record = convert_row(
        _raw("<reponame>acme/r\n<filename>src/a.py\n"),
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert record is None
    assert stats.dropped_empty == 1


def test_ingest_stats_exposes_stripped_counter() -> None:
    """manifest 里必须能看到剥离计数，否则报告拿不到证据。"""
    stats = IngestStats(stripped_metadata_prefix=7)
    assert stats.as_dict()["stripped_metadata_prefix"] == 7


def test_convert_row_without_header_is_unchanged() -> None:
    stats = IngestStats()
    record = convert_row(
        _raw("def f():\n    return 1\n"),
        lang="python",
        shard_index=0,
        row_index=0,
        stats=stats,
    )
    assert record is not None
    assert record["content"] == "def f():\n    return 1\n"
    assert stats.stripped_metadata_prefix == 0
