"""最终语料清单：L3 保留 ∩ 未去污，并把 ``cluster_id`` 一并回填（M4 前置，约束 C1–C3）。

为什么需要这一层
----------------
M3 收口时只算出了「1,473,972 条」这个总数，**没有落盘任何清单文件**；同时：

* ``scored/<lang>/`` 是 3B ``apply`` 的产物，写出时间**早于 L3**，因此那一份 Parquet 里的
  ``cluster_id`` 列恒为 ``null``；
* L3 的簇号只存在于 ``l3/<lang>/kept_ids.jsonl``（``doc_id / lang / cluster_id``）；
* 去污命中记录在 ``decontam/<lang>/removed.jsonl``。

如果 4A 打包或 4B 种子导出各自去 join 这两个文件，就会出现两份实现、两种缺失处理、
两个数字对不上的老问题。因此这里做**唯一的**合成点：

    final/<lang>/doc_ids.jsonl   # {"doc_id", "cluster_id"}，按 doc_id 升序
    final_manifest.json          # 计数、指纹、边界情况的显式记录

下游（``mmap_packer`` / ``seed_exporter``）只读 ``final/``，不再碰 ``l3/`` 与 ``decontam/``。

三个必须显式处理的边界
----------------------
1. **去污文件可能不存在**：3D 没跑过某语言时，``removed.jsonl`` 缺失应视为空集，
   在 manifest 里标 ``decontam_present=false``，而不是抛异常让 M4 跑不下去；
2. **簇号可能是 null 或负数**：``null`` 表示 L3 没给出簇号；负数沿用 SemDeDup 的噪声簇
   约定。两者都**不丢弃文档**（它们已经通过全部质量关卡），但种子分层时要单独成组；
3. **doc_id 升序**：``{lang}_{shard:05d}_{row:06d}`` 是定宽零填充，所以字典序等价于
   (shard, row) 序。清单保持升序，下游才能按顺序流式 merge 而不必全量建集合。

关于「缺失率守卫」
------------------
``iter_final_rows`` 读 ``scored/`` 时只保留白名单里的行。读完若条数与清单不符，**直接抛错**。
这与 3D 的 ``missing_vectors`` 守卫同一口径：静默跳过会让打包结果少几千条而没人发现。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.scale.sharded_io import atomic_write_text, iter_parquet_batches

#: L3 幸存者清单（``semdedup_faiss.write_kept_documents`` 的产物）。
KEPT_IDS_NAME = "kept_ids.jsonl"
#: 3D 去污命中清单（``stream_decontam`` 的产物，可能不存在）。
REMOVED_NAME = "removed.jsonl"
#: 本模块产出的最终白名单。
FINAL_IDS_NAME = "doc_ids.jsonl"
#: 本模块产出的汇总侧车。
FINAL_MANIFEST_NAME = "final_manifest.json"
FINAL_MANIFEST_SCHEMA = "scale-final-manifest/1.0"

#: ``cluster_id`` 缺失时的占位。不用 ``-1``：``-1`` 在 SemDeDup 里有「噪声簇」的语义，
#: 把"没给簇号"混进去会让种子分层把两类完全不同的文档并成一簇。
UNASSIGNED_CLUSTER: int | None = None


# --------------------------------------------------------------------------- #
# 读取输入
# --------------------------------------------------------------------------- #
def _file_digest(path: Path) -> str | None:
    """Return a short content digest for provenance, or ``None`` when absent."""
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def load_kept_ids(path: Path) -> dict[str, int | None]:
    """Read ``kept_ids.jsonl`` into ``{doc_id: cluster_id}``.

    ``cluster_id`` 缺失或为 ``null`` 时值是 ``None``；重复 ``doc_id`` 以后出现者为准
    （同一份文件里出现两次说明上游有 bug，但这里不因此丢掉已保留的文档）。
    """
    kept: dict[str, int | None] = {}
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record.get("doc_id")
            if not doc_id:
                continue
            raw = record.get("cluster_id")
            kept[str(doc_id)] = None if raw is None else int(raw)
    return kept


def load_removed_ids(path: Path) -> set[str]:
    """Read ``removed.jsonl`` into a set of ``doc_id``. Missing file means empty set."""
    path = Path(path)
    if not path.is_file():
        return set()
    removed: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = record.get("doc_id")
            if doc_id:
                removed.add(str(doc_id))
    return removed


# --------------------------------------------------------------------------- #
# 合成
# --------------------------------------------------------------------------- #
@dataclass
class LangFinalStats:
    """Per-language numbers, so the manifest can explain every subtraction."""

    lang: str
    l3_kept: int = 0
    decontam_removed: int = 0
    decontam_present: bool = False
    final: int = 0
    #: 被去污扣掉的（= ``l3_kept ∩ removed``）。
    dropped_by_decontam: int = 0
    #: ``cluster_id`` 为 null 的条数（保留，但种子分层时单独成组）。
    unassigned_cluster: int = 0
    #: ``cluster_id < 0`` 的条数（噪声簇，保留）。
    negative_cluster: int = 0
    kept_digest: str | None = None
    removed_digest: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "lang": self.lang,
            "l3_kept": self.l3_kept,
            "decontam_removed": self.decontam_removed,
            "decontam_present": self.decontam_present,
            "final": self.final,
            "dropped_by_decontam": self.dropped_by_decontam,
            "unassigned_cluster": self.unassigned_cluster,
            "negative_cluster": self.negative_cluster,
            "kept_digest": self.kept_digest,
            "removed_digest": self.removed_digest,
        }


@dataclass
class FinalBuildResult:
    """What ``build_final_manifest`` returns: per-language stats + written paths."""

    langs: dict[str, LangFinalStats] = field(default_factory=dict)
    manifest_path: Path | None = None
    elapsed_sec: float = 0.0

    @property
    def total(self) -> int:
        return sum(stats.final for stats in self.langs.values())

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": FINAL_MANIFEST_SCHEMA,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "langs": {lang: stats.as_dict() for lang, stats in self.langs.items()},
            "totals": {
                "l3_kept": sum(s.l3_kept for s in self.langs.values()),
                "decontam_removed": sum(s.decontam_removed for s in self.langs.values()),
                "final": self.total,
                "dropped_by_decontam": sum(s.dropped_by_decontam for s in self.langs.values()),
                "unassigned_cluster": sum(s.unassigned_cluster for s in self.langs.values()),
                "negative_cluster": sum(s.negative_cluster for s in self.langs.values()),
            },
            "elapsed_sec": round(self.elapsed_sec, 3),
        }


def _atomic_write_lines(path: Path, lines: Iterator[str]) -> int:
    """Stream ``lines`` into ``path`` with tmp → fsync → replace. Returns the count.

    1.47M 行 ≈ 60 MB，整块拼字符串再写会白占一倍内存；``os.replace`` 保证下游读到的
    要么是旧文件、要么是完整新文件（与 ``sharded_io`` 对分片的承诺同一口径）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line)
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return count


def build_language_manifest(
    lang: str,
    l3_dir: Path,
    decontam_dir: Path,
    out_dir: Path,
) -> LangFinalStats:
    """Build one language's ``doc_ids.jsonl`` and return its stats."""
    kept_path = Path(l3_dir) / KEPT_IDS_NAME
    removed_path = Path(decontam_dir) / REMOVED_NAME
    if not kept_path.is_file():
        raise FileNotFoundError(
            f"{kept_path} 不存在：先跑 `--stage 2 --only l3` 产出 kept_ids.jsonl"
        )

    kept = load_kept_ids(kept_path)
    removed = load_removed_ids(removed_path)
    decontam_present = removed_path.is_file()

    stats = LangFinalStats(
        lang=lang,
        l3_kept=len(kept),
        decontam_removed=len(removed),
        decontam_present=decontam_present,
        kept_digest=_file_digest(kept_path),
        removed_digest=_file_digest(removed_path),
    )

    def survivors() -> Iterator[str]:
        for doc_id in sorted(kept):
            if doc_id in removed:
                stats.dropped_by_decontam += 1
                continue
            cluster_id = kept[doc_id]
            if cluster_id is None:
                stats.unassigned_cluster += 1
            elif cluster_id < 0:
                stats.negative_cluster += 1
            stats.final += 1
            yield json.dumps(
                {"doc_id": doc_id, "cluster_id": cluster_id}, ensure_ascii=False
            ) + "\n"

    written = _atomic_write_lines(Path(out_dir) / FINAL_IDS_NAME, survivors())
    if written != stats.final:
        raise RuntimeError(
            f"{lang}: 写入 {written} 条但统计为 {stats.final} 条 —— 清单生成逻辑自相矛盾"
        )
    return stats


def build_final_manifest(
    l3_root: Path,
    decontam_root: Path,
    out_root: Path,
    langs: list[str],
) -> FinalBuildResult:
    """Build every language's final manifest and the combined sidecar."""
    import time

    started = time.perf_counter()
    result = FinalBuildResult()
    for lang in langs:
        stats = build_language_manifest(
            lang,
            Path(l3_root) / lang,
            Path(decontam_root) / lang,
            Path(out_root) / lang,
        )
        result.langs[lang] = stats
    out_root = Path(out_root)
    payload = result.as_dict()
    result.elapsed_sec = time.perf_counter() - started
    payload["elapsed_sec"] = round(result.elapsed_sec, 3)
    manifest_path = out_root / FINAL_MANIFEST_NAME
    # 原子写：崩在中间不会留下半截 JSON，否则下次 pack 的续跑校验会直接 JSONDecodeError。
    atomic_write_text(
        manifest_path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    result.manifest_path = manifest_path
    return result


def read_final_manifest(path: Path) -> dict[str, Any]:
    """Read ``final_manifest.json`` (raises with a pointed message when missing)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} 不存在：先跑 `python -m src.scale.final_corpus` 生成最终清单"
        )
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# 下游读取（唯一的正文入口）
# --------------------------------------------------------------------------- #
def load_final_ids(path: Path) -> dict[str, int | None]:
    """Read ``final/<lang>/doc_ids.jsonl`` into ``{doc_id: cluster_id}``."""
    return load_kept_ids(Path(path))


def iter_final_rows(
    scored_dir: Path,
    doc_ids_path: Path,
    *,
    batch_size: int = 4096,
    expect_complete: bool = True,
) -> Iterator[dict[str, Any]]:
    """Stream the final documents of one language, with ``cluster_id`` backfilled.

    ``scored_dir`` 必须是 3B ``apply`` 的**扁平**输出（``shard_XXXXX.parquet``）；
    只保留 ``doc_ids_path`` 白名单里的行，其余（被 L3 删掉的 12% 死数据）根本不读出来。

    ``expect_complete=False`` 用于冒烟/限量读取：此时不校验总数，但仍会跳过白名单外
    的行。默认 ``True``：读完发现条数不符就抛错（缺失率守卫）。
    """
    wanted = load_final_ids(doc_ids_path)
    scored_dir = Path(scored_dir)
    paths = sorted(scored_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(
            f"{scored_dir} 下没有 *.parquet（应指向 3B apply 的输出目录）"
        )

    seen = 0
    for path in paths:
        for batch in iter_parquet_batches(path, batch_size=batch_size):
            for row in batch:
                doc_id = str(row.get("doc_id", ""))
                if doc_id not in wanted:
                    continue
                row["cluster_id"] = wanted[doc_id]
                seen += 1
                yield row
    if expect_complete and seen != len(wanted):
        raise RuntimeError(
            f"{scored_dir}: 白名单 {len(wanted)} 条，实际只读到 {seen} 条。"
            "正文分片与 L3 清单不匹配（可能是 apply 之后又重跑过打分，或 final/ 是旧清单）。"
            "这是静默丢数据的典型症状，故直接失败而不是继续打包。"
        )


def iter_final_rows_multi(
    scored_root: Path,
    final_root: Path,
    langs: list[str],
    *,
    batch_size: int = 4096,
    expect_complete: bool = True,
) -> Iterator[dict[str, Any]]:
    """Convenience wrapper over :func:`iter_final_rows` for a list of languages."""
    for lang in langs:
        yield from iter_final_rows(
            Path(scored_root) / lang,
            Path(final_root) / lang / FINAL_IDS_NAME,
            batch_size=batch_size,
            expect_complete=expect_complete,
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="final_corpus",
        description="合成最终清单：L3 保留 ∩ 未去污，并回填 cluster_id（C1–C3）",
    )
    parser.add_argument("--l3-root", type=Path, default=Path("data/scale/dedup/l3"))
    parser.add_argument("--decontam-root", type=Path, default=Path("data/scale/dedup/decontam"))
    parser.add_argument("--out-root", type=Path, default=Path("data/scale/dedup/final"))
    parser.add_argument("--langs", default="python,javascript,cpp")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    langs = [item.strip() for item in args.langs.split(",") if item.strip()]
    result = build_final_manifest(args.l3_root, args.decontam_root, args.out_root, langs)
    payload = result.as_dict()
    print(
        json.dumps(
            {
                "final": result.total,
                "langs": {lang: stats.final for lang, stats in result.langs.items()},
                "manifest": str(result.manifest_path),
            },
            ensure_ascii=False,
        )
    )
    return 0 if payload["totals"]["final"] > 0 else 1


__all__ = [
    "FINAL_IDS_NAME",
    "FINAL_MANIFEST_NAME",
    "FINAL_MANIFEST_SCHEMA",
    "KEPT_IDS_NAME",
    "REMOVED_NAME",
    "FinalBuildResult",
    "LangFinalStats",
    "build_final_manifest",
    "build_language_manifest",
    "iter_final_rows",
    "iter_final_rows_multi",
    "load_final_ids",
    "load_kept_ids",
    "load_removed_ids",
    "read_final_manifest",
]


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
