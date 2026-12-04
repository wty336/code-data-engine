"""Stage 4A 吞吐压测：`mmap` DataLoader 在不同 ``num_workers`` 下的 Tokens/sec 与 IOPS。

它回答的问题
------------
训练侧的消费速度上限是多少？``np.memmap`` + 随机索引的单样本读取，瓶颈在**磁盘随机读**
还是 **Python 调度**？把 ``num_workers`` 从 0 拉到 16，吞吐是否线性增长？

用法
----
    python scripts/bench_mmap_loader.py --packed-dir data/scale/packed \\
        --workers 0,4,8,16 --batches 100 --batch-size 8 \\
        --out reports_scale/04_mmap_loader.json

设计取舍
--------
* ``torch`` 可选：CI 里不一定装了 torch，没有就退化成单进程顺序读 —— **读数不同但不崩**，
  报告里用 ``engine`` 字段标明用的是哪条路径；
* 每个 ``num_workers`` 配一个独立 ``DataLoader``，``shuffle=True`` 保证是**随机读**而不是
  顺序预取（顺序读会把磁盘缓存的作用放大，指标失真）；
* 只统计"取到 batch 并真的 touch 了每个张量"的时间，不含模型前向；
* 每组配置先跑 ``--warmup-batches`` 个批次（默认 2）再计时 —— worker 启动约 1~2 秒，
  不预热的话小规模压测会被进程启动完全主导；
* **读数解释**：``num_workers`` 越多，单 batch 的 IPC / pickle 开销越显著。要让多进程
  真正跑赢单进程，需要 ``--batches ≥ 50`` 且 ``batch_size ≥ 8``（即 ≥ 1.6M tokens）；
  在这台 CPU 机上内存命中率极高，小数据量下 0 worker 反而最快，这是正常的。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.scale.mmap_packer import MmapTokenDataset, read_pack_manifest
from src.scale.sharded_io import peak_rss_mb


class _ArrayDataset:
    """torch-free fallback wrapper so ``DataLoader`` can still be used when torch exists."""

    def __init__(self, dataset: MmapTokenDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.dataset[index]


def _touch(batch: Any) -> int:
    """Force the batch to be materialised; return the token count."""
    if isinstance(batch, np.ndarray):
        return int(batch.size)
    if isinstance(batch, (list, tuple)):
        return sum(int(np.asarray(item).size) for item in batch)
    # torch.Tensor
    return int(batch.numel())


def _collate(items: list[np.ndarray]) -> Any:
    """Stack ``uint32`` rows into one tensor.

    必须是**模块级函数**：``num_workers > 0`` 时 DataLoader 通过 pickle 把 collate_fn
    送到子进程，局部 lambda 在 spawn / Python 3.14 forkserver 下会直接
    ``AttributeError: Can't pickle local object``（本脚本在真实冒烟里踩过）。
    """
    import torch

    return torch.from_numpy(np.stack(items))


def _bench_torch(
    dataset: MmapTokenDataset,
    *,
    workers: int,
    batch_size: int,
    batches: int,
    seed: int,
    warmup_batches: int = 2,
) -> dict[str, Any] | None:
    try:
        import torch
        from torch.utils.data import DataLoader
    except Exception:  # noqa: BLE001 - 没有 torch 就走回退路径
        return None

    loader = DataLoader(
        _ArrayDataset(dataset),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=True,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed),
    )
    iterator = iter(loader)
    try:
        # 预热：worker 启动 + 首次 memmap 缺页都算在预热里。不预热的话，小规模压测会被
        # "spawn 一个进程 1~2 秒"完全主导（实测 2 workers 只有 43 tokens/s，纯属假象）。
        for _ in range(min(warmup_batches, batches)):
            next(iterator, None)

        tokens = 0
        started = time.perf_counter()
        seen_batches = 0
        for batch in iterator:
            tokens += _touch(batch)
            seen_batches += 1
            if seen_batches >= batches:
                break
        elapsed = time.perf_counter() - started
    finally:
        # 提前 break 会让 worker 在仍握手时被回收，子进程会打一堆 EOFError 噪音。
        shutdown = getattr(getattr(loader, "_iterator", None), "_shutdown_workers", None)
        if callable(shutdown):
            shutdown()
        del iterator
    return {
        "engine": f"torch-{getattr(torch, '__version__', '?')}",
        "workers": workers,
        "warmup_batches": min(warmup_batches, batches),
        "batches": seen_batches,
        "batch_size": batch_size,
        "samples": seen_batches * batch_size,
        "tokens": tokens,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(tokens / elapsed, 1) if elapsed > 0 else None,
        "samples_per_sec": round(seen_batches * batch_size / elapsed, 2) if elapsed > 0 else None,
        "iops": round(seen_batches * batch_size / elapsed, 2) if elapsed > 0 else None,
        "bytes_read_mb": round(tokens * 4 / (1 << 20), 1),
        "peak_rss_mb": peak_rss_mb(),
    }


def _bench_sequential(
    dataset: MmapTokenDataset,
    *,
    batch_size: int,
    batches: int,
    seed: int,
) -> dict[str, Any]:
    """Fallback: single-process random reads (no DataLoader, no torch)."""
    rng = np.random.default_rng(seed)
    total = len(dataset)
    started = time.perf_counter()
    tokens = 0
    seen = 0
    for _ in range(batches):
        indexes = rng.integers(0, total, size=batch_size)
        for index in indexes:
            tokens += int(dataset[int(index)].size)
            seen += 1
    elapsed = time.perf_counter() - started
    return {
        "engine": "sequential-numpy",
        "workers": 0,
        "batches": batches,
        "batch_size": batch_size,
        "samples": seen,
        "tokens": tokens,
        "elapsed_sec": round(elapsed, 4),
        "tokens_per_sec": round(tokens / elapsed, 1) if elapsed > 0 else None,
        "samples_per_sec": round(seen / elapsed, 2) if elapsed > 0 else None,
        "iops": round(seen / elapsed, 2) if elapsed > 0 else None,
        "bytes_read_mb": round(tokens * 4 / (1 << 20), 1),
        "peak_rss_mb": peak_rss_mb(),
    }


def verify_roundtrip(dataset: MmapTokenDataset, *, samples: int = 8, seed: int = 0) -> dict[str, Any]:
    """Re-read a few samples straight from the ``.bin`` and compare (打包正确性的兜底)."""
    rng = np.random.default_rng(seed)
    checked = 0
    for index in rng.integers(0, len(dataset), size=min(samples, len(dataset))):
        shard, offset = dataset.locate(int(index))
        info = dataset.indexes[shard]
        raw = np.fromfile(dataset.out_dir / info["file"], dtype=np.uint32).reshape(
            int(info["num_samples"]), dataset.seq_len
        )
        expected = raw[offset]
        got = dataset[int(index)]
        if not np.array_equal(expected, got):
            raise AssertionError(f"样本 {index} 与 .bin 原文不一致：打包偏移写错了")
        checked += 1
    return {"samples_checked": checked, "ok": True}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench_mmap_loader",
        description="Stage 4A：mmap DataLoader 吞吐与 IOPS 压测",
    )
    parser.add_argument("--packed-dir", type=Path, default=Path("data/scale/packed"))
    parser.add_argument("--workers", default="0,4,8,16", help="逗号分隔的 num_workers")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=Path("reports_scale/04_mmap_loader.json")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest_path = args.packed_dir / "pack_manifest.json"
    manifest = read_pack_manifest(manifest_path)
    dataset = MmapTokenDataset(args.packed_dir)
    if len(dataset) == 0:
        raise SystemExit(f"{args.packed_dir} 里没有样本，先跑 mmap_packer")
    declared = (manifest.get("stats") or {}).get("seqs")
    if declared is not None and int(declared) != len(dataset):
        raise SystemExit(
            f"{args.packed_dir} 的磁盘分片有 {len(dataset):,} 条样本，"
            f"而 pack_manifest 声明 {int(declared):,} 条：上一轮残留分片混进来了，"
            "请重打（--stage 4 --only pack）后再压测。"
        )

    worker_counts = [int(item) for item in args.workers.split(",") if item.strip()]
    rows: list[dict[str, Any]] = []
    for workers in worker_counts:
        result = _bench_torch(
            dataset,
            workers=workers,
            batch_size=args.batch_size,
            batches=args.batches,
            seed=args.seed,
        )
        if result is None:
            # 没有 torch：只跑一次单进程基线，避免把同一份读数重复 N 遍。
            result = _bench_sequential(
                dataset, batch_size=args.batch_size, batches=args.batches, seed=args.seed
            )
            rows.append(result)
            break
        rows.append(result)

    payload = {
        "schema": "scale-mmap-loader-bench/1.0",
        "packed_dir": str(args.packed_dir),
        "seq_len": dataset.seq_len,
        "shards": len(dataset.indexes),
        "samples": len(dataset),
        "pack_manifest": manifest.get("stats"),
        "tokenizer": manifest.get("tokenizer"),
        "roundtrip": verify_roundtrip(dataset, seed=args.seed),
        "runs": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    for run in rows:
        print(
            f"workers={run['workers']:>2}  {run['engine']:<20} "
            f"{run['tokens_per_sec']:>12,.1f} tokens/s  {run['iops']:>8,.1f} IOPS"
        )
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
