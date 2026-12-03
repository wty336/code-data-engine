"""Command line entry point for the fixture corpus exporter."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the exporter CLI."""
    parser = argparse.ArgumentParser(
        prog="export-corpus",
        description="Export a cleaned code corpus into sharded Parquet files.",
    )
    parser.add_argument("source", type=Path, help="directory holding raw shards")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("data/exports"),
        help="output directory (created when missing)",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["python", "javascript", "cpp"],
        choices=["python", "javascript", "cpp"],
        help="languages to export",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs without writing any output",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the exporter and return a process exit code."""
    args = build_parser().parse_args(argv)
    if not args.source.is_dir():
        print(f"error: source {args.source} is not a directory", file=sys.stderr)
        return 2
    if args.dry_run:
        print(f"dry run: would export {', '.join(args.languages)}")
        return 0
    args.dest.mkdir(parents=True, exist_ok=True)
    written = 0
    for language in args.languages:
        for shard in sorted(args.source.glob(f"{language}-*.parquet")):
            target = args.dest / shard.name
            target.write_bytes(shard.read_bytes())
            written += 1
    print(f"exported {written} shard(s) into {args.dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
