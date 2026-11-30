from __future__ import annotations

import argparse
import asyncio
import ctypes
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

from src.synthesis.pipeline import run_synthesis_pipeline

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


@contextmanager
def _prevent_windows_sleep() -> Iterator[None]:
    """Allow display off while preventing Windows from entering sleep/standby during long runs."""
    if sys.platform != "win32":
        yield
        return
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Run Stage 2 Verifiable Code Synthesis Engine")
    parser.add_argument("--config", type=Path, default=Path("configs/synthesis.yaml"))
    parser.add_argument("--pilot", type=int, default=None, help="Run Pilot retention calibration with N slots (e.g. --pilot 100)")
    parser.add_argument("--full", action="store_true", help="Run full synthesis using planning.full_slots from config")
    parser.add_argument("--num-slots", type=int, default=None, help="Full-run Simula slot count calibrated from Pilot")
    parser.add_argument("--naive-slots", type=int, default=None, help="Override Naive baseline slot count")
    parser.add_argument("--work-dir", type=Path, default=None, help="Override work_dir from config")
    parser.add_argument("--report-dir", type=Path, default=None, help="Override report_dir from config")
    parser.add_argument("--min-kept", type=int, default=None, help="Override hard minimum output assertion")
    parser.add_argument("--taxonomy-version", type=str, default="v1", choices=("v1", "v2", "all"), help="Taxonomy version (v1=Wave1 27 leaves, v2=Wave2 27 new leaves x 18 domains)")
    parser.add_argument("--id-prefix", type=str, default="synth", help="Slot ID prefix (e.g. 'synth_w2' for Wave 2)")
    parser.add_argument("--extra-dedup-embeddings", type=Path, action="append", default=None, help="Additional .npz embedding caches for cross-wave dedup")
    parser.add_argument("--skip-call1-errors", action="store_true", help="Do not retry previously failed Call 1 slots when resuming from checkpoint")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Override reasoning_effort for all stages (e.g. 'none' to disable thinking, 'default'/'null' for model default)",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.work_dir is not None:
        cfg["work_dir"] = str(args.work_dir)
    if args.report_dir is not None:
        cfg["report_dir"] = str(args.report_dir)
    if args.reasoning_effort is not None:
        norm_effort = None if args.reasoning_effort.strip().lower() in {"default", "null", "auto", ""} else args.reasoning_effort.strip()
        for st in ("call1", "call2", "repair", "gate"):
            cfg["llm"][f"{st}_reasoning_effort"] = norm_effort

    if args.pilot is None and args.num_slots is None and not args.full:
        raise SystemExit("Please specify --pilot <N>, --full, or --num-slots <N>.")

    with _prevent_windows_sleep():
        asyncio.run(
            run_synthesis_pipeline(
                cfg=cfg,
                pilot_slots=args.pilot,
                num_slots_override=args.num_slots,
                naive_slots_override=args.naive_slots,
                min_kept_override=args.min_kept,
                taxonomy_version=args.taxonomy_version,
                id_prefix=args.id_prefix,
                extra_dedup_embeddings_paths=args.extra_dedup_embeddings,
                skip_call1_errors=args.skip_call1_errors,
            )
        )


if __name__ == "__main__":
    main()
