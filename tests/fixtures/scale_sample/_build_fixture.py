"""Build the offline 3-language scale fixture used by the V2 M1 (Stage 0/1) tests.

Run from the repository root::

    python tests/fixtures/scale_sample/_build_fixture.py

Why this file exists
--------------------
``manifest.jsonl`` carries a byte size and a content SHA-256 per sample.  Keeping
those in sync by hand across 90 files is error prone, so they are always
recomputed from the bytes on disk by this builder.  When M1 grows a new cleaning
rule, add one entry here, re-run the builder, and both the sample file and the
manifest label land in one step.

Layout contract
---------------
* Sample bodies are authored flush-left (column 0).  That way the indentation in
  this file is exactly the indentation that lands on disk, and ``textwrap.dedent``
  is always a no-op.  Do not re-indent a body.
* ``repo_path`` / ``repo_name`` are *simulated* provenance: the path rules in
  Stage 1 R1 fire on these fields, not on the fixture file location.
* ``expected.rules`` uses the rule vocabulary documented in ``README.md``.
* Bodies with ``pad_trailing`` differ from their twin only by trailing spaces, so
  the pair is equal under whitespace normalisation but not byte-identical.  That
  is deliberate: it exercises the L1 "normalise then hash" contract instead of a
  trivial byte comparison.
"""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

FIXTURE_ROOT = Path(__file__).resolve().parent

LANG_DIRS = {"python": "python", "javascript": "javascript", "cpp": "cpp"}
LANG_EXTS = {"python": ".py", "javascript": ".js", "cpp": ".cpp"}

MANIFEST_NAME = "manifest.jsonl"


def _with_trailing_whitespace(text: str) -> str:
    """Append trailing spaces to every non-blank line of ``text``."""
    return "\n".join(
        line + "    " if line.strip() else line for line in text.split("\n")
    )


def _repeat(line: str, count: int) -> str:
    """Return ``line`` (newline terminated) repeated ``count`` times."""
    return "".join(line + "\n" for _ in range(count))


# --------------------------------------------------------------------------- #
# Shared bodies
# --------------------------------------------------------------------------- #
# Used by the duplicate pair py_006 / py_007.
_PY_DUP_BODY = r'''
"""Rate limiting primitive shared by the ingestion workers."""
import time
from threading import Lock


class TokenBucket:
    """A lock protected token bucket with a monotonic refill clock."""

    def __init__(self, rate: float, capacity: int) -> None:
        self.rate = rate
        self.capacity = capacity
        self.tokens = float(capacity)
        self.updated_at = time.monotonic()
        self._lock = Lock()

    def take(self, amount: int = 1) -> bool:
        """Consume ``amount`` tokens, returning False when the bucket is empty."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.updated_at
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.updated_at = now
            if self.tokens >= amount:
                self.tokens -= amount
                return True
            return False
'''

# Used by the duplicate pair js_004 / js_005.
_JS_DUP_BODY = r'''
"use strict";

const DEFAULT_BACKOFF_MS = 250;
const MAX_ATTEMPTS = 5;

/**
 * Retry an async operation with capped exponential backoff.
 *
 * @param {() => Promise<T>} operation work to attempt
 * @param {number} [attempts] maximum number of tries
 * @returns {Promise<T>} the first fulfilled result
 * @template T
 */
async function withRetry(operation, attempts = MAX_ATTEMPTS) {
  let lastError;
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    try {
      return await operation();
    } catch (error) {
      lastError = error;
      const delay = DEFAULT_BACKOFF_MS * 2 ** attempt;
      await new Promise((resolve) => setTimeout(resolve, delay));
    }
  }
  throw lastError;
}

module.exports = { withRetry, DEFAULT_BACKOFF_MS, MAX_ATTEMPTS };
'''

# Used by the duplicate pair cpp_004 / cpp_005.
_CPP_DUP_BODY = r'''
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace stats {

// Rolling mean/variance accumulator (Welford's online algorithm).
class RunningStats {
 public:
  void Add(double value) {
    count_ += 1;
    const double delta = value - mean_;
    mean_ += delta / static_cast<double>(count_);
    m2_ += delta * (value - mean_);
  }

  double Mean() const { return count_ == 0 ? 0.0 : mean_; }

  double Variance() const {
    return count_ < 2 ? 0.0 : m2_ / static_cast<double>(count_ - 1);
  }

  std::size_t Count() const { return count_; }

 private:
  std::size_t count_ = 0;
  double mean_ = 0.0;
  double m2_ = 0.0;
};

}  // namespace stats
'''


# --------------------------------------------------------------------------- #
# Python: 30 samples
# --------------------------------------------------------------------------- #
PYTHON_SAMPLES = [
    dict(
        sample_id="py_001",
        slug="clean_dataclass",
        repo_name="acme/warehouse-recon",
        repo_path="src/warehouse/models.py",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: docstrings, type hints, frozen dataclasses.",
        body=r'''
"""Inventory domain models used by the warehouse reconciliation service."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Iterable


@dataclass(frozen=True)
class LineItem:
    """A single billable line on a purchase order."""

    sku: str
    quantity: int
    unit_price: Decimal
    captured_at: datetime = field(default_factory=datetime.utcnow)

    def total(self) -> Decimal:
        """Return the extended price for this line."""
        if self.quantity <= 0:
            raise ValueError(f"quantity must be positive, got {self.quantity}")
        return self.unit_price * self.quantity


@dataclass
class PurchaseOrder:
    """An aggregate of line items that can be summarised for the ledger."""

    reference: str
    items: list[LineItem] = field(default_factory=list)

    def add(self, item: LineItem) -> None:
        """Append an item, rejecting duplicate SKUs."""
        if any(existing.sku == item.sku for existing in self.items):
            raise ValueError(f"duplicate sku {item.sku!r}")
        self.items.append(item)

    def grand_total(self) -> Decimal:
        """Sum every line item into a single decimal total."""
        return sum((item.total() for item in self.items), start=Decimal("0"))


def summarise(orders: Iterable[PurchaseOrder]) -> dict[str, Decimal]:
    """Aggregate totals keyed by purchase order reference."""
    return {order.reference: order.grand_total() for order in orders}
''',
    ),
    dict(
        sample_id="py_002",
        slug="clean_async_client",
        repo_name="acme/ingest-sidecar",
        repo_path="src/sidecar/http.py",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Baseline keep: async code, retry policy dataclass.",
        body=r'''
"""Minimal retrying HTTP client used by the ingestion sidecar."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import httpx

LOGGER = logging.getLogger(__name__)


@dataclass
class RetryPolicy:
    """Exponential backoff configuration."""

    attempts: int = 5
    base_delay: float = 0.5
    max_delay: float = 8.0
    retry_status: frozenset[int] = frozenset({429, 500, 502, 503, 504})

    def delay_for(self, attempt: int) -> float:
        """Return the backoff delay for a zero based attempt index."""
        return min(self.base_delay * (2 ** attempt), self.max_delay)


async def fetch_text(
    client: httpx.AsyncClient,
    url: str,
    policy: RetryPolicy | None = None,
) -> str:
    """Fetch ``url`` retrying transient failures, returning the body text."""
    policy = policy or RetryPolicy()
    last_error: Exception | None = None
    for attempt in range(policy.attempts):
        try:
            response = await client.get(url, timeout=30.0)
        except httpx.TransportError as exc:
            last_error = exc
        else:
            if response.status_code not in policy.retry_status:
                response.raise_for_status()
                return response.text
            last_error = RuntimeError(f"status {response.status_code} for {url}")
        delay = policy.delay_for(attempt)
        LOGGER.warning("retrying %s in %.2fs (attempt %d)", url, delay, attempt + 1)
        await asyncio.sleep(delay)
    raise RuntimeError(f"exhausted retries for {url}") from last_error
''',
    ),
    dict(
        sample_id="py_003",
        slug="clean_algo_bfs",
        repo_name="leetcode-practice/graphs",
        repo_path="solutions/bfs.py",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: pure algorithm, generator based BFS.",
        body=r'''
"""Graph traversal helpers used by the dependency resolution playground."""
from collections import deque
from collections.abc import Iterable, Iterator


def breadth_first_layers(
    start: str,
    edges: dict[str, Iterable[str]],
) -> Iterator[list[str]]:
    """Yield BFS layers starting from ``start``.

    Nodes inside one layer share the same shortest path distance from
    ``start``. The walk tolerates cycles because every node is visited once.
    """
    if not isinstance(start, str) or not start:
        raise ValueError("start must be a non-empty string")
    seen = {start}
    frontier = deque([[start]])
    while frontier:
        layer = frontier.popleft()
        yield layer
        next_layer = []
        for node in layer:
            for neighbour in edges.get(node, ()):
                if neighbour not in seen:
                    seen.add(neighbour)
                    next_layer.append(neighbour)
        if next_layer:
            frontier.append(next_layer)


def shortest_distance(
    start: str,
    goal: str,
    edges: dict[str, Iterable[str]],
) -> int:
    """Return the number of edges on the shortest path, or -1 when unreachable."""
    for depth, layer in enumerate(breadth_first_layers(start, edges)):
        if goal in layer:
            return depth
    return -1
''',
    ),
    dict(
        sample_id="py_004",
        slug="clean_cli_argparse",
        repo_name="acme/corpus-tools",
        repo_path="tools/export_corpus.py",
        license="bsd-3-clause",
        decision="keep",
        rules=[],
        notes="Baseline keep: argparse CLI with a main() returning an exit code.",
        body=r'''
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
''',
    ),
    dict(
        sample_id="py_005",
        slug="clean_match_case",
        repo_name="acme/telemetry-router",
        repo_path="src/router/events.py",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: PEP 634 match/case. Slightly dialect specific, must NOT be dropped.",
        body=r'''
"""Routing table evaluated with structural pattern matching (PEP 634)."""


def describe_event(event: dict) -> str:
    """Map a telemetry event to a human readable routing label."""
    match event:
        case {"kind": "build", "status": "ok", "duration_s": float(seconds)}:
            return f"build finished in {seconds:.1f}s"
        case {"kind": "build", "status": "failed", "log": str(tail)}:
            return f"build failed: {tail.strip()[-80:]}"
        case {"kind": "deploy", "target": str(target), "replicas": int(count)}:
            return f"deploy {count} replica(s) to {target}"
        case {"kind": "deploy", "target": str(target)}:
            return f"deploy to {target} with the default replica count"
        case {"kind": str(unknown)}:
            return f"unhandled event kind {unknown!r}"
        case _:
            return "malformed event"


def summarise(events: list[dict]) -> dict[str, int]:
    """Count routing labels so the dashboard can render a bar chart."""
    counts: dict[str, int] = {}
    for event in events:
        label = describe_event(event)
        counts[label] = counts.get(label, 0) + 1
    return counts
''',
    ),
    dict(
        sample_id="py_006",
        slug="dup_token_bucket_a",
        repo_name="acme/ingest-sidecar",
        repo_path="src/sidecar/ratelimit.py",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Duplicate group member A; the L1 exact dedup keeps one of the pair.",
        duplicate_group="dup_py_token_bucket",
        body=_PY_DUP_BODY,
    ),
    dict(
        sample_id="py_007",
        slug="dup_token_bucket_b",
        repo_name="acme/ingest-sidecar-fork",
        repo_path="lib/ratelimit.py",
        license="apache-2.0",
        decision="drop",
        rules=["exact_duplicate"],
        notes="Duplicate group member B: differs from py_006 only by trailing spaces.",
        duplicate_group="dup_py_token_bucket",
        pad_trailing=True,
        body=_PY_DUP_BODY,
    ),
    dict(
        sample_id="py_008",
        slug="stub_only",
        repo_name="acme/cuda-shim",
        repo_path="src/shim/stubs.py",
        license="mit",
        decision="drop",
        rules=["py_stub_only"],
        notes="Every function body is pass/.../NotImplementedError: an empty stub module.",
        body=r'''
"""Typing stubs for the optional CUDA backend."""


def allocate(size: int) -> int:
    ...


def free(handle: int) -> None:
    ...


def synchronize() -> None:
    raise NotImplementedError


class Context:
    """Opaque handle to a runtime context."""

    def enter(self) -> None:
        pass

    def exit(self) -> None:
        pass
''',
    ),
    dict(
        sample_id="py_009",
        slug="too_short",
        repo_name="scratch/one-liners",
        repo_path="scratch/hello.py",
        license="mit",
        decision="drop",
        rules=["py_too_short"],
        notes=(
            "Two effective lines with a long docstring, so the file clears the 100 B "
            "floor and only the '< 3 effective lines' rule can fire."
        ),
        body=r'''
"""Scratch pad kept around while checking that the filesystem walks work.

This module exists only so the shell has something tiny to import; it is not
meant to be vendored anywhere. It is deliberately padded with prose so that its
byte size stays above the size floor and the short-code rule is the only one
that can possibly fire.
"""
import os

print(os.getcwd())
''',
    ),
    dict(
        sample_id="py_010",
        slug="too_small",
        repo_name="scratch/tiny",
        repo_path="scratch/seed.py",
        license="mit",
        decision="drop",
        rules=["size_too_small"],
        notes=(
            "18 bytes but three effective lines: only the byte floor can fire, so the "
            "sample pins size_too_small without colliding with py_too_short."
        ),
        body=r'''a = 1
b = 2
c = 3
''',
    ),
    dict(
        sample_id="py_011",
        slug="syntax_error",
        repo_name="acme/interrupted-merge",
        repo_path="src/parse/config.py",
        license="mit",
        decision="drop",
        rules=["tree_sitter_error_ratio"],
        notes=(
            "Truncated mid dict literal: an unterminated block that both CPython and "
            "tree-sitter reject (R4 fires on byte coverage, not node count)."
        ),
        body=r'''
"""Configuration defaults that were only half written before the disk filled up."""


DEFAULTS = {
    "shard_size": 50_000,
    "compression": "zstd",
    "max_line_len": 1_000,
    "dedup_threshold": 0.8,
    "min_alpha_frac": 0.25,
''',
    ),
    dict(
        sample_id="py_012",
        slug="generated_codegen",
        repo_name="acme/event-schema",
        repo_path="generated/envelope.py",
        license="apache-2.0",
        decision="drop",
        rules=["generated_marker"],
        notes="Carries a 'Generated by ... DO NOT EDIT' banner.",
        body=r'''
# Generated by the asyncapi-codegen 2.4.1 plugin. DO NOT EDIT.
from typing import Any


class EventEnvelope:
    """Message envelope mirroring the schema on the broker."""

    def __init__(self, payload: dict[str, Any], topic: str) -> None:
        self.payload = payload
        self.topic = topic

    def to_dict(self) -> dict[str, Any]:
        return {"topic": self.topic, "payload": self.payload}
''',
    ),
    dict(
        sample_id="py_013",
        slug="do_not_edit_template",
        repo_name="acme/billing-db",
        repo_path="migrations/_template.py",
        license="apache-2.0",
        decision="drop",
        rules=["generated_marker"],
        notes="'DO NOT EDIT' banner without the word 'Generated'.",
        body=r'''
"""Alembic migration helpers."""

# DO NOT EDIT -- this file is regenerated from the migration template.
import os


def stamp(conn, revision):
    conn.execute("UPDATE alembic_version SET version_num = ?", (revision,))


def current(conn):
    row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
    return os.fsdecode(row[0]) if row else None
''',
    ),
    dict(
        sample_id="py_014",
        slug="vendored_internal",
        repo_name="acme/vendored-corpus",
        repo_path="vendor/requests_compat/_internal.py",
        license="apache-2.0",
        decision="drop",
        rules=["vendor_path"],
        notes="repo_path lives under vendor/: dropped by the path filter regardless of content.",
        body=r'''
"""Internal compatibility helpers vendored from an upstream release."""
import sys

PY_MAJOR = sys.version_info[0]


def is_py3() -> bool:
    """Return True on Python 3 interpreters."""
    return PY_MAJOR >= 3


def to_bytes(value: str) -> bytes:
    """Encode ``value`` as UTF-8."""
    return value.encode("utf-8")
''',
    ),
    dict(
        sample_id="py_015",
        slug="license_gpl",
        repo_name="copyleft/toolbox",
        repo_path="src/toolbox/legacy.py",
        license="gpl-3.0",
        decision="drop",
        rules=["license_not_whitelisted"],
        notes="GPL-3.0 is outside the permissive whitelist; content itself is fine.",
        body=r'''
"""Legacy toolbox helpers kept for backwards compatibility."""
import shutil
from pathlib import Path


def copy_tree(source: str, target: str) -> int:
    """Copy every file under ``source`` into ``target``, returning the count."""
    source_path = Path(source)
    target_path = Path(target)
    target_path.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in source_path.rglob("*"):
        if item.is_file():
            destination = target_path / item.relative_to(source_path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, destination)
            copied += 1
    return copied
''',
    ),
    dict(
        sample_id="py_016",
        slug="invalid_utf8",
        repo_name="legacy/latin1-code",
        repo_path="src/legacy/loader.py",
        license="mit",
        decision="drop",
        rules=["invalid_utf8"],
        notes="Latin-1 bytes in a comment: must fail strict UTF-8 decode.",
        body_bytes=(
            b'"""Module saved with a latin-1 legacy codec."""\n\n\n'
            b"def load(path):\n"
            b"    # caf\xe9 \xff\xfe garbled comment\n"
            b'    with open(path, "rb") as handle:\n'
            b"        return handle.read()\n"
        ),
    ),
    dict(
        sample_id="py_017",
        slug="base64_blob",
        repo_name="acme/asset-bundle",
        repo_path="src/bundle/assets.py",
        license="mit",
        decision="drop",
        rules=["base64_heavy"],
        notes="Six embedded base64 PNG blobs dominate the character mix.",
        body=(
            '"""Bundled binary assets decoded at import time."""\n'
            "import base64\n\n"
            "PAYLOAD = (\n"
            + _repeat(
                '    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4'
                '2mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="',
                6,
            )
            + ")\n\n\n"
            "def decode_asset() -> bytes:\n"
            '    """Decode the bundled PNG."""\n'
            "    return base64.b64decode(PAYLOAD)\n"
        ),
    ),
    dict(
        sample_id="py_018",
        slug="aws_credentials",
        repo_name="acme/s3-sync",
        repo_path="src/sync/s3.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_aws_key"],
        notes="Keep the document, redact the AKIA id and the matching secret.",
        body=r'''
"""S3 synchronisation helper (credentials pulled from the environment)."""
import os

import boto3

# TODO: rotate these before the demo, they leaked into the build log
AWS_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
AWS_SECRET_ACCESS_KEY = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


def client():
    """Return an S3 client built from the module level credentials."""
    return boto3.client(
        "s3",
        aws_access_key_id=AWS_ACCESS_KEY_ID,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
        region_name=os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    )


def download(bucket: str, key: str, target: str) -> None:
    """Download one object to ``target``."""
    client().download_file(bucket, key, target)
''',
    ),
    dict(
        sample_id="py_019",
        slug="github_pat",
        repo_name="acme/release-bot",
        repo_path="src/bot/github_client.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_github_token"],
        notes="Keep, redact the ghp_ personal access token.",
        body=r'''
"""Thin wrapper around the GitHub REST API used by the release bot."""
import httpx

GITHUB_TOKEN = "ghp_16C7e42F292c6912E7710c838347Ae178B4a"
API_ROOT = "https://api.github.com"


def open_pull_request(repo: str, title: str, head: str, base: str) -> dict:
    """Open a pull request and return the decoded response payload."""
    payload = {"title": title, "head": head, "base": base}
    response = httpx.post(
        f"{API_ROOT}/repos/{repo}/pulls",
        json=payload,
        headers={"Authorization": f"Bearer {GITHUB_TOKEN}"},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()
''',
    ),
    dict(
        sample_id="py_020",
        slug="openai_key",
        repo_name="acme/llm-eval",
        repo_path="src/eval/judge.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_openai_key"],
        notes="Keep, redact the sk- project key.",
        body=r'''
"""LLM judge used by the offline evaluation harness."""
from openai import OpenAI

OPENAI_API_KEY = "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4"

_client = OpenAI(api_key=OPENAI_API_KEY)


def score(rubric: str, sample: str) -> float:
    """Score one sample against a rubric, returning a 0-5 float."""
    completion = _client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": rubric},
            {"role": "user", "content": sample},
        ],
        temperature=0.0,
    )
    raw = completion.choices[0].message.content or ""
    try:
        return max(0.0, min(5.0, float(raw.strip())))
    except ValueError:
        return 0.0
''',
    ),
    dict(
        sample_id="py_021",
        slug="private_key_block",
        repo_name="acme/deploy-keys",
        repo_path="ops/keys.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_private_key"],
        notes="Keep, redact the whole PEM private key block.",
        body=r'''
"""Deployment keys loaded by the release pipeline."""
DEPLOY_KEY = """
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MhgHcTz6sE2I2yPB
aFDrBz0hKpQ0vJ0jV2h0kZ1cTf7l2nQ5r9sX4mW8pL3dY6bN1gH0jK7fR2vC5xZ
-----END RSA PRIVATE KEY-----
"""


def key_fingerprint() -> str:
    """Return a stable fingerprint for the first line of the key body."""
    body = DEPLOY_KEY.strip().splitlines()
    return body[1][:16] if len(body) > 1 else ""
''',
    ),
    dict(
        sample_id="py_022",
        slug="email_pii",
        repo_name="acme/support-mailer",
        repo_path="src/mailer/notify.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_email"],
        notes="Keep, redact the hard coded operator address.",
        body=r'''
"""Support notification helper."""
import smtplib
from email.message import EmailMessage

OPS_CONTACT = "j.rivera@acme-corp.io"
SMTP_HOST = "localhost"


def notify(subject: str, body: str) -> None:
    """Send one plain text notification to the operations mailbox."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = "noreply@acme-corp.io"
    message["To"] = OPS_CONTACT
    message.set_content(body)
    with smtplib.SMTP(SMTP_HOST, 25) as smtp:
        smtp.send_message(message)
''',
    ),
    dict(
        sample_id="py_023",
        slug="ipv4_pii",
        repo_name="acme/net-scan",
        repo_path="src/net/inventory.py",
        license="mit",
        decision="keep_redacted",
        rules=["redact_ipv4"],
        notes="Keep, redact the hard coded RFC1918 and TEST-NET addresses.",
        body=r'''
"""Static network inventory used by the lab scanner."""
PRIMARY_DNS = "10.42.7.19"
SECONDARY_DNS = "203.0.113.42"
PORTS = (22, 80, 443)


def dns_servers() -> tuple[str, ...]:
    """Return the DNS servers in priority order."""
    return (PRIMARY_DNS, SECONDARY_DNS)


def probe_targets() -> list[tuple[str, int]]:
    """Build the (host, port) pairs the scanner should probe."""
    return [(host, port) for host in dns_servers() for port in PORTS]
''',
    ),
    dict(
        sample_id="py_024",
        slug="dup_5gram_log_tpl",
        repo_name="acme/collector",
        repo_path="src/collector/drain.py",
        license="mit",
        decision="drop",
        rules=["dup_5gram_ratio"],
        notes="Forty byte identical logging lines: template bloat, dup_5gram_ratio high.",
        body=(
            "import logging\n\n"
            "LOGGER = logging.getLogger(__name__)\n\n\n"
            "def drain(queue):\n"
            + _repeat('    LOGGER.info("draining item %s", item)', 40)
            + '    LOGGER.info("queue drained")\n'
        ),
    ),
    dict(
        sample_id="py_025",
        slug="max_line_len_defaults",
        repo_name="acme/report-renderer",
        repo_path="src/render/defaults.py",
        license="mit",
        decision="drop",
        rules=["max_line_len"],
        notes="One dict line of roughly 2.4 kB: max_line_len well past the Python floor.",
        body=(
            '"""Default lookup table for the report renderer."""\n\n\n'
            "DEFAULTS = {\n"
            + "    "
            + ", ".join(f'"key_{index:03d}": {index}' for index in range(140))
            + ",\n}\n\n\n"
            "def defaults():\n"
            '    """Return a shallow copy of the default table."""\n'
            "    return dict(DEFAULTS)\n"
        ),
    ),
    dict(
        sample_id="py_026",
        slug="log_dump",
        repo_name="acme/pipeline-runner",
        repo_path="debug/run-2026-11-30.out.py",
        license="mit",
        decision="drop",
        rules=["py_data_dump"],
        notes="A pasted application log, not source code.",
        body=(
            "# stderr captured from pipeline run 2026-11-30T04:12Z\n"
            + "".join(
                f"2026-11-30T04:{minute:02d}:{second:02d}.{minute * 7 % 1000:03d}Z "
                f"INFO  ingest  shard=shard_{minute:05d} rows={minute * 37} "
                f"rss_mb={512 + minute * 3} elapsed={10 + minute % 60}s\n"
                for minute in range(40)
                for second in (0, 15, 30, 45)
            )
        ),
    ),
    dict(
        sample_id="py_027",
        slug="dialect_walrus",
        repo_name="acme/parsing",
        repo_path="src/parsing/walrus.py",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: walrus operator and positional-only params, valid 3.8+ syntax.",
        body=r'''
"""Stream parsing helpers exercised by the walrus operator."""
from collections.abc import Iterator


def read_nonempty(lines: Iterator[str]) -> Iterator[str]:
    """Yield stripped lines, skipping blanks, using the walrus operator."""
    while chunk := next(lines, ""):
        stripped = chunk.strip()
        if stripped:
            yield stripped


def chunked(values: list[int], size: int, /) -> list[list[int]]:
    """Split ``values`` into consecutive chunks of at most ``size`` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    return [values[index : index + size] for index in range(0, len(values), size)]


def first_negative(values: list[int]) -> int | None:
    """Return the first negative value, or None when the list is non negative."""
    if any(found < 0 for found in values):
        return next(value for value in values if value < 0)
    return None
''',
    ),
    dict(
        sample_id="py_028",
        slug="comments_only",
        repo_name="acme/notes",
        repo_path="src/notes/plan.py",
        license="mit",
        decision="drop",
        rules=["py_no_effective_code"],
        notes="Docstring plus comments only: no executable statement at all.",
        body=r'''
"""Design notes for the ingestion rewrite.

The plan is to split the loader into a reader and a transformer so the
transformer can be unit tested without touching the filesystem. Timings
are expected to improve once the reader stops re-opening the same shard
for every row it emits.

TODO: decide whether the transformer returns an iterator or a list.
TODO: profile the reader before committing to a buffer size.
"""

# Reader: opens shard_XXXXX.parquet, yields CodeFileRecord rows.
# Transformer: normalises whitespace and recomputes content_sha256.
# Writer: buffers 50,000 rows, then commits atomically via .done.
#
# Open questions:
#   * should the writer fsync per shard or per batch?
#   * how do we record peak RSS in the stage manifest?
''',
    ),
    dict(
        sample_id="py_029",
        slug="hex_dump",
        repo_name="acme/memory-tools",
        repo_path="src/memtools/dumps.py",
        license="mit",
        decision="drop",
        rules=["hex_dump_heavy"],
        notes="A raw hex dump of a binary blob dominates the character mix.",
        body=(
            '"""Hex dump captured from the crash reporter."""\n'
            "# offset  bytes\n"
            + "".join(
                f"# {offset:08x}  "
                + " ".join(f"{(offset + step) % 256:02x}" for step in range(16))
                + "  |................|\n"
                for offset in range(0, 512, 16)
            )
        ),
    ),
    dict(
        sample_id="py_030",
        slug="clean_typed_services",
        repo_name="acme/ledger-services",
        repo_path="src/ledger/services.py",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: protocol based services, typed, well documented.",
        body=r'''
"""Ledger services wired through small structural protocols."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol


class LedgerStore(Protocol):
    """Persistence boundary for ledger entries."""

    def append(self, entry: "Entry") -> None:
        """Persist one entry."""
        ...

    def balance(self, account: str) -> Decimal:
        """Return the current balance for ``account``."""
        ...


@dataclass(frozen=True)
class Entry:
    """An immutable debit or credit."""

    account: str
    amount: Decimal
    memo: str

    def __post_init__(self) -> None:
        if self.amount == 0:
            raise ValueError("amount must be non zero")
        if not self.memo.strip():
            raise ValueError("memo must not be blank")


class TransferService:
    """Move money between two accounts atomically from the caller's view."""

    def __init__(self, store: LedgerStore) -> None:
        self._store = store

    def transfer(self, source: str, target: str, amount: Decimal) -> None:
        """Debit ``source`` and credit ``target`` by ``amount``."""
        if amount <= 0:
            raise ValueError("amount must be positive")
        if self._store.balance(source) < amount:
            raise ValueError(f"insufficient funds on {source!r}")
        self._store.append(Entry(source, -amount, f"transfer to {target}"))
        self._store.append(Entry(target, amount, f"transfer from {source}"))
''',
    ),
]


# --------------------------------------------------------------------------- #
# JavaScript: 30 samples
# --------------------------------------------------------------------------- #
JS_SAMPLES = [
    dict(
        sample_id="js_001",
        slug="clean_express_route",
        repo_name="acme/api-gateway",
        repo_path="src/routes/users.js",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: express router with JSDoc and input validation.",
        body=r'''
"use strict";

const express = require("express");

const router = express.Router();

/**
 * Validate the :id route parameter.
 * @param {string} raw identifier taken from the URL
 * @returns {number|null} parsed identifier, or null when malformed
 */
function parseId(raw) {
  if (!/^\d+$/.test(raw)) {
    return null;
  }
  return Number.parseInt(raw, 10);
}

router.get("/users/:id", async (req, res, next) => {
  const id = parseId(req.params.id);
  if (id === null) {
    res.status(400).json({ error: "id must be a positive integer" });
    return;
  }
  try {
    const user = await req.app.locals.users.findById(id);
    if (!user) {
      res.status(404).json({ error: "user not found" });
      return;
    }
    res.json({ id: user.id, name: user.name, email: user.email });
  } catch (error) {
    next(error);
  }
});

module.exports = router;
''',
    ),
    dict(
        sample_id="js_002",
        slug="clean_react_component",
        repo_name="acme/dashboard-ui",
        repo_path="src/components/StatusBadge.jsx",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Baseline keep: JSX component with propTypes.",
        body=r'''
import PropTypes from "prop-types";

const TONE_BY_STATUS = {
  ok: "badge badge--ok",
  degraded: "badge badge--warn",
  down: "badge badge--error",
};

/**
 * Render a coloured badge for a service health status.
 * @param {{status: string, label?: string}} props component props
 * @returns {JSX.Element} the rendered badge
 */
export function StatusBadge({ status, label }) {
  const tone = TONE_BY_STATUS[status] || "badge";
  return (
    <span className={tone} title={label}>
      {label || status}
    </span>
  );
}

StatusBadge.propTypes = {
  status: PropTypes.oneOf(["ok", "degraded", "down"]).isRequired,
  label: PropTypes.string,
};

StatusBadge.defaultProps = {
  label: "",
};

export default StatusBadge;
''',
    ),
    dict(
        sample_id="js_003",
        slug="clean_utility_esm",
        repo_name="acme/shared-utils",
        repo_path="src/utils/collections.js",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: small pure ESM helpers.",
        body=r'''
/**
 * Group items by a derived key while preserving insertion order.
 * @param {Array<T>} items source items
 * @param {(item: T) => string} keyOf key selector
 * @returns {Map<string, Array<T>>} grouped items
 * @template T
 */
export function groupBy(items, keyOf) {
  const groups = new Map();
  for (const item of items) {
    const key = keyOf(item);
    const bucket = groups.get(key);
    if (bucket) {
      bucket.push(item);
    } else {
      groups.set(key, [item]);
    }
  }
  return groups;
}

/**
 * Return a new array with duplicates removed by a derived key.
 * @param {Array<T>} items source items
 * @param {(item: T) => string} keyOf key selector
 * @returns {Array<T>} deduplicated items
 * @template T
 */
export function uniqueBy(items, keyOf) {
  const seen = new Set();
  const result = [];
  for (const item of items) {
    const key = keyOf(item);
    if (!seen.has(key)) {
      seen.add(key);
      result.push(item);
    }
  }
  return result;
}
''',
    ),
    dict(
        sample_id="js_004",
        slug="dup_retry_a",
        repo_name="acme/shared-utils",
        repo_path="src/utils/retry.js",
        license="mit",
        decision="keep",
        rules=[],
        notes="Duplicate group member A; the L1 exact dedup keeps one of the pair.",
        duplicate_group="dup_js_retry",
        body=_JS_DUP_BODY,
    ),
    dict(
        sample_id="js_005",
        slug="dup_retry_b",
        repo_name="acme/shared-utils-vendored",
        repo_path="lib/utils/retry.js",
        license="mit",
        decision="drop",
        rules=["exact_duplicate"],
        notes="Duplicate group member B: differs from js_004 only by trailing spaces.",
        duplicate_group="dup_js_retry",
        pad_trailing=True,
        body=_JS_DUP_BODY,
    ),
    dict(
        sample_id="js_006",
        slug="minified_single_line",
        repo_name="acme/widget-loader",
        repo_path="src/embed/widget-inline.js",
        license="mit",
        decision="drop",
        rules=["minified_single_line"],
        notes="A 3 kB single line bundle: max_line_len and avg_line_len both blow up.",
        body=(
            "!function(){\"use strict\";"
            + "".join(f"var v{index}={index}*2;" for index in range(300))
            + "}();\n"
        ),
    ),
    dict(
        sample_id="js_007",
        slug="min_js_asset",
        repo_name="acme/site-assets",
        repo_path="static/js/analytics.min.js",
        license="mit",
        decision="drop",
        rules=["vendor_path"],
        notes="'.min.js' suffix: dropped by the path filter before content rules run.",
        body=r'''
!function(e){"use strict";var t=e.analytics||{};t.track=function(n,r){t.queue=t.queue||[];t.queue.push([n,r||{}])};e.analytics=t}(window);
''',
    ),
    dict(
        sample_id="js_008",
        slug="node_modules_path",
        repo_name="acme/site-assets",
        repo_path="node_modules/left-pad/index.js",
        license="mit",
        decision="drop",
        rules=["vendor_path"],
        notes="repo_path under node_modules/: third party code, always dropped.",
        body=r'''
module.exports = leftPad;

/**
 * Pad a string on the left until it reaches the requested length.
 * @param {string} value input value
 * @param {number} length target length
 * @param {string} [ch] padding character
 * @returns {string} padded string
 */
function leftPad(value, length, ch) {
  var fill = ch || " ";
  var str = String(value);
  if (str.length >= length) {
    return str;
  }
  var padding = "";
  while (padding.length + str.length < length) {
    padding += fill;
  }
  return padding + str;
}
''',
    ),
    dict(
        sample_id="js_009",
        slug="dist_bundle",
        repo_name="acme/site-assets",
        repo_path="dist/bundle.js",
        license="mit",
        decision="drop",
        rules=["vendor_path", "generated_marker"],
        notes="Build output: dist/ path plus a webpack banner.",
        body=r'''
/*! Generated by webpack 5.91.0 -- DO NOT EDIT */
(()=>{"use strict";var e={};e.g=function(){return this}();try{e.g=e.g||new Function("return this")()}catch(e){"object"==typeof window&&(e.g=window)};e.g.__BUNDLE__=!0})();
''',
    ),
    dict(
        sample_id="js_010",
        slug="base64_inline",
        repo_name="acme/chart-widget",
        repo_path="src/widget/sprites.js",
        license="mit",
        decision="drop",
        rules=["base64_heavy"],
        notes="Five inlined base64 sprites dominate the character mix.",
        body=(
            '"use strict";\n\n'
            "const SPRITES = [\n"
            + _repeat(
                '  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ'
                'AAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==",',
                5,
            )
            + "];\n\n"
            "module.exports = { SPRITES };\n"
        ),
    ),
    dict(
        sample_id="js_011",
        slug="syntax_error",
        repo_name="acme/broken-merge",
        repo_path="src/router/index.js",
        license="mit",
        decision="drop",
        rules=["tree_sitter_error_ratio"],
        notes=(
            "Truncated inside a string literal: an unterminated quote that tree-sitter "
            "reports as ERROR bytes (a lone missing bracket would fall under the threshold)."
        ),
        body=r'''
"use strict";

const express = require("express");

const routes = [
  { path: "/health", handler: healthCheck },
  { path: "/users", handler: listUsers },
  { path: "/orders, handler: listOrders },
];
''',
    ),
    dict(
        sample_id="js_012",
        slug="symbol_soup",
        repo_name="acme/art-assets",
        repo_path="src/art/banner.js",
        license="mit",
        decision="drop",
        rules=["alpha_frac"],
        notes="Box drawing art: alphabetic fraction far below 0.25. Also fails R4; R2 fires first.",
        body=(
            "// ░░░▒▒▒▓▓▓ banner split into geometry\n"
            + _repeat(
                "((( [[[ ]]] ))) {{{ }}} @@@ ### *** +++ === --- >>> <<< &&& ||| ^^^ ~~~ %%%",
                6,
            )
        ),
    ),
    dict(
        sample_id="js_013",
        slug="long_avg_line",
        repo_name="acme/telemetry-sdk",
        repo_path="src/telemetry/instrumentation.js",
        license="apache-2.0",
        decision="drop",
        rules=["avg_line_len"],
        notes="Eight lines averaging hundreds of characters: avg_line_len over 100.",
        body=(
            '"use strict";\n\n'
            + "".join(
                f'const measurement{index} = recordMeasurement("telemetry.batch.{index}", '
                f'{{ shard: "shard_{index:05d}", rows: {index * 37}, elapsed_ms: {index * 11}, '
                f'peak_rss_mb: {512 + index * 3}, worker: "{("w" + str(index))}" }});\n'
                for index in range(8)
            )
            + "\nmodule.exports = {};\n"
        ),
    ),
    dict(
        sample_id="js_014",
        slug="generated_marker",
        repo_name="acme/proto-client",
        repo_path="src/proto/client_pb.js",
        license="apache-2.0",
        decision="drop",
        rules=["generated_marker"],
        notes="protobuf codegen banner.",
        body=r'''
// Generated by protoc-gen-js 3.21.4. DO NOT EDIT.
"use strict";

var jspb = require("google-protobuf");
var goog = jspb;

/**
 * Serialise a payload into the wire format expected by the broker.
 * @param {{id: string, body: string}} payload message payload
 * @returns {!jspb.BinaryWriter} configured writer
 */
function encode(payload) {
  var writer = new jspb.BinaryWriter();
  writer.writeString(1, payload.id);
  writer.writeString(2, payload.body);
  return writer;
}

goog.exportSymbol("proto.broker.encode", encode);
''',
    ),
    dict(
        sample_id="js_015",
        slug="license_mpl",
        repo_name="copyleft/ui-kit",
        repo_path="src/ui/kit.js",
        license="mpl-2.0",
        decision="drop",
        rules=["license_not_whitelisted"],
        notes="MPL-2.0 outside the permissive whitelist; content itself is fine.",
        body=r'''
"use strict";

/**
 * Wrap an element so it fills its parent on both axes.
 * @param {HTMLElement} element target element
 */
function fillParent(element) {
  element.style.position = "absolute";
  element.style.inset = "0";
  element.style.boxSizing = "border-box";
}

module.exports = { fillParent };
''',
    ),
    dict(
        sample_id="js_016",
        slug="aws_credentials",
        repo_name="acme/s3-uploader",
        repo_path="src/storage/uploader.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_aws_key"],
        notes="Keep, redact the AKIA id and the matching secret.",
        body=r'''
"use strict";

const AWS = require("aws-sdk");

const accessKeyId = "AKIAIOSFODNN7EXAMPLE";
const secretAccessKey = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";

const s3 = new AWS.S3({ accessKeyId, secretAccessKey, region: "us-east-1" });

/**
 * Upload one buffer to S3.
 * @param {string} bucket destination bucket
 * @param {string} key object key
 * @param {Buffer} body object body
 * @returns {Promise<{Key: string}>} the upload result
 */
async function upload(bucket, key, body) {
  const result = await s3
    .upload({ Bucket: bucket, Key: key, Body: body, ContentType: "text/plain" })
    .promise();
  return { Key: result.Key };
}

module.exports = { upload };
''',
    ),
    dict(
        sample_id="js_017",
        slug="github_token",
        repo_name="acme/release-bot",
        repo_path="src/bot/release.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_github_token"],
        notes="Keep, redact the ghp_ token.",
        body=r'''
"use strict";

const https = require("https");

const TOKEN = "ghp_16C7e42F292c6912E7710c838347Ae178B4a";

/**
 * Publish a release through the GitHub REST API.
 * @param {string} repo owner/name pair
 * @param {string} tag release tag
 * @returns {Promise<object>} the created release
 */
function publish(repo, tag) {
  const payload = JSON.stringify({ tag_name: tag, draft: false });
  return new Promise((resolve, reject) => {
    const request = https.request(
      {
        hostname: "api.github.com",
        path: `/repos/${repo}/releases`,
        method: "POST",
        headers: {
          Authorization: `token ${TOKEN}`,
          "User-Agent": "release-bot",
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        let raw = "";
        response.on("data", (chunk) => {
          raw += chunk;
        });
        response.on("end", () => resolve(JSON.parse(raw)));
      },
    );
    request.on("error", reject);
    request.write(payload);
    request.end();
  });
}

module.exports = { publish };
''',
    ),
    dict(
        sample_id="js_018",
        slug="openai_key",
        repo_name="acme/code-reviewer",
        repo_path="src/review/commenter.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_openai_key"],
        notes="Keep, redact the sk- project key.",
        body=r'''
"use strict";

const OpenAI = require("openai");

const client = new OpenAI({
  apiKey: "sk-A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4",
});

/**
 * Ask the model for one review comment on a diff hunk.
 * @param {string} diff unified diff text
 * @returns {Promise<string>} the review comment
 */
async function review(diff) {
  const completion = await client.chat.completions.create({
    model: "gpt-4o-mini",
    temperature: 0.2,
    messages: [
      { role: "system", content: "You review code diffs tersely." },
      { role: "user", content: diff },
    ],
  });
  return completion.choices[0].message.content || "";
}

module.exports = { review };
''',
    ),
    dict(
        sample_id="js_019",
        slug="email_and_ip",
        repo_name="acme/ops-console",
        repo_path="src/console/config.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_email", "redact_ipv4"],
        notes="Keep, redact both the operator address and the internal host.",
        body=r'''
"use strict";

const config = {
  operatorEmail: "j.rivera@acme-corp.io",
  metricsHost: "10.42.7.19",
  metricsPort: 9090,
  pollIntervalMs: 15000,
};

/**
 * Build the metrics scrape URL from the static configuration.
 * @returns {string} fully qualified scrape URL
 */
function scrapeUrl() {
  return `http://${config.metricsHost}:${config.metricsPort}/metrics`;
}

module.exports = { config, scrapeUrl };
''',
    ),
    dict(
        sample_id="js_020",
        slug="jwt_token",
        repo_name="acme/session-auth",
        repo_path="src/auth/session.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_jwt"],
        notes="Keep, redact the hard coded three part JWT.",
        body=r'''
"use strict";

const SAMPLE_TOKEN =
  "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk";

/**
 * Split a compact JWT into its decoded JSON header.
 * @param {string} token compact serialisation
 * @returns {object} parsed header
 */
function header(token) {
  const [encoded] = token.split(".");
  return JSON.parse(Buffer.from(encoded, "base64url").toString("utf8"));
}

module.exports = { SAMPLE_TOKEN, header };
''',
    ),
    dict(
        sample_id="js_021",
        slug="slack_webhook",
        repo_name="acme/ci-notifier",
        repo_path="src/notify/slack.js",
        license="mit",
        decision="keep_redacted",
        rules=["redact_webhook_url"],
        notes="Keep, redact the Slack incoming webhook URL.",
        body=r'''
"use strict";

const https = require("https");

const WEBHOOK = "https://hooks.slack.com/services/T0000/B0000/DUMMYTOKEN0000";

/**
 * Post one line of text to the CI channel.
 * @param {string} text message body
 * @returns {Promise<void>} resolves once the request completes
 */
function post(text) {
  const payload = JSON.stringify({ text });
  return new Promise((resolve, reject) => {
    const target = new URL(WEBHOOK);
    const request = https.request(
      {
        hostname: target.hostname,
        path: target.pathname,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(payload),
        },
      },
      (response) => {
        response.resume();
        response.on("end", resolve);
      },
    );
    request.on("error", reject);
    request.write(payload);
    request.end();
  });
}

module.exports = { post };
''',
    ),
    dict(
        sample_id="js_022",
        slug="dup_5gram_console",
        repo_name="acme/worker-pool",
        repo_path="src/pool/worker.js",
        license="mit",
        decision="drop",
        rules=["dup_5gram_ratio"],
        notes="Thirty six byte identical console lines: 5-gram template bloat.",
        body=(
            '"use strict";\n\n'
            "function processBatch(batch) {\n"
            + _repeat('  console.log("processing batch item", batch.id);', 36)
            + "  return batch.length;\n"
            "}\n\n"
            "module.exports = { processBatch };\n"
        ),
    ),
    dict(
        sample_id="js_023",
        slug="clean_jest_test",
        repo_name="acme/shared-utils",
        repo_path="test/utils/collections.test.js",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: a real test file with describe/it and assertions.",
        body=r'''
"use strict";

const { groupBy, uniqueBy } = require("../../src/utils/collections");

describe("groupBy", () => {
  it("groups items by the derived key", () => {
    const items = [
      { kind: "a", id: 1 },
      { kind: "b", id: 2 },
      { kind: "a", id: 3 },
    ];
    const groups = groupBy(items, (item) => item.kind);
    expect(groups.size).toBe(2);
    expect(groups.get("a")).toHaveLength(2);
    expect(groups.get("b")).toHaveLength(1);
  });

  it("returns an empty map for empty input", () => {
    expect(groupBy([], (item) => item.kind).size).toBe(0);
  });
});

describe("uniqueBy", () => {
  it("keeps the first occurrence of each key", () => {
    const items = [
      { id: 1, tag: "x" },
      { id: 2, tag: "x" },
      { id: 3, tag: "y" },
    ];
    const unique = uniqueBy(items, (item) => item.tag);
    expect(unique).toEqual([
      { id: 1, tag: "x" },
      { id: 3, tag: "y" },
    ]);
  });
});
''',
    ),
    dict(
        sample_id="js_024",
        slug="clean_async_generator",
        repo_name="acme/stream-reader",
        repo_path="src/io/stream.js",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Keep: async generator pagination with cancellation.",
        body=r'''
"use strict";

/**
 * Walk a paginated API until the server stops returning a cursor.
 * @param {(cursor: string|null) => Promise<{items: Array<object>, next: string|null}>} fetchPage
 * @yields {object} one page worth of items
 */
async function* paginate(fetchPage) {
  let cursor = null;
  do {
    const page = await fetchPage(cursor);
    for (const item of page.items) {
      yield item;
    }
    cursor = page.next;
  } while (cursor);
}

/**
 * Collect at most `limit` items from an async source.
 * @param {AsyncIterable<object>} source async source
 * @param {number} limit maximum number of items
 * @returns {Promise<Array<object>>} collected items
 */
async function take(source, limit) {
  const collected = [];
  for await (const item of source) {
    collected.push(item);
    if (collected.length >= limit) {
      break;
    }
  }
  return collected;
}

module.exports = { paginate, take };
''',
    ),
    dict(
        sample_id="js_025",
        slug="invalid_utf8",
        repo_name="legacy/latin1-frontend",
        repo_path="src/legacy/boot.js",
        license="mit",
        decision="drop",
        rules=["invalid_utf8"],
        notes="Latin-1 bytes in a comment: must fail strict UTF-8 decode.",
        body_bytes=(
            b'"use strict";\n\n'
            b"// caf\xe9 \xff\xfe garbled comment from the 2013 build\n"
            b"function boot() {\n"
            b'  return "ok";\n'
            b"}\n\n"
            b"module.exports = { boot };\n"
        ),
    ),
    dict(
        sample_id="js_026",
        slug="too_small",
        repo_name="scratch/tiny",
        repo_path="scratch/ping.js",
        license="mit",
        decision="drop",
        rules=["size_too_small"],
        notes="Under the 100 B byte floor.",
        body=r'''
module.exports = 1;
''',
    ),
    dict(
        sample_id="js_027",
        slug="license_apache",
        repo_name="acme/http-cache",
        repo_path="src/cache/lru.js",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Keep: Apache-2.0 is whitelisted, LRU implementation is clean.",
        body=r'''
"use strict";

/**
 * A bounded least recently used cache backed by Map insertion order.
 */
class LruCache {
  /**
   * @param {number} capacity maximum number of entries
   */
  constructor(capacity) {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new RangeError("capacity must be a positive integer");
    }
    this.capacity = capacity;
    this.entries = new Map();
  }

  /**
   * @param {string} key cache key
   * @returns {*} the cached value, or undefined
   */
  get(key) {
    if (!this.entries.has(key)) {
      return undefined;
    }
    const value = this.entries.get(key);
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  /**
   * @param {string} key cache key
   * @param {*} value value to store
   */
  set(key, value) {
    if (this.entries.has(key)) {
      this.entries.delete(key);
    }
    this.entries.set(key, value);
    if (this.entries.size > this.capacity) {
      const oldest = this.entries.keys().next().value;
      this.entries.delete(oldest);
    }
  }

  /** @returns {number} current entry count */
  get size() {
    return this.entries.size;
  }
}

module.exports = { LruCache };
''',
    ),
    dict(
        sample_id="js_028",
        slug="dialect_jsx_in_js",
        repo_name="acme/ui-legacy",
        repo_path="src/ui/LegacyButton.js",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: JSX inside a .js file. Slightly dialect specific, must NOT be dropped.",
        body=r'''
import React from "react";

const VARIANTS = {
  primary: "btn btn-primary",
  ghost: "btn btn-ghost",
};

/**
 * Legacy button kept for the migration branch.
 * @param {{variant?: string, onClick?: Function, children: React.ReactNode}} props
 * @returns {React.Element} rendered button
 */
export default function LegacyButton({ variant, onClick, children }) {
  const className = VARIANTS[variant] || VARIANTS.primary;
  return (
    <button type="button" className={className} onClick={onClick}>
      {children}
    </button>
  );
}

LegacyButton.defaultProps = {
  variant: "primary",
  onClick: () => {},
};
''',
    ),
    dict(
        sample_id="js_029",
        slug="typescript_in_js",
        repo_name="acme/api-gateway",
        repo_path="src/middleware/validate.js",
        license="mit",
        decision="drop",
        rules=["tree_sitter_error_ratio"],
        notes="TypeScript annotations left in a .js file: parses as errors, dropped by R4.",
        body=r'''
"use strict";

interface ValidationResult {
  ok: boolean;
  message?: string;
}

function validate(payload: Record<string, unknown>): ValidationResult {
  if (typeof payload !== "object" || payload === null) {
    return { ok: false, message: "payload must be an object" };
  }
  const missing: string[] = [];
  for (const field of ["id", "body"]) {
    if (!(field in payload)) {
      missing.push(field);
    }
  }
  return missing.length === 0
    ? { ok: true }
    : { ok: false, message: `missing ${missing.join(", ")}` };
}

module.exports = { validate };
''',
    ),
    dict(
        sample_id="js_030",
        slug="hex_dump",
        repo_name="acme/wasm-tools",
        repo_path="src/wasm/dump.js",
        license="mit",
        decision="drop",
        rules=["hex_dump_heavy"],
        notes="A raw hex dump of a wasm header dominates the character mix.",
        body=(
            '"use strict";\n'
            "// captured from the wasm loader\n"
            + "".join(
                f"// {offset:08x}  "
                + " ".join(f"{(offset + step) % 256:02x}" for step in range(16))
                + "\n"
                for offset in range(0, 512, 16)
            )
        ),
    ),
]


# --------------------------------------------------------------------------- #
# C++: 30 samples
# --------------------------------------------------------------------------- #
CPP_SAMPLES = [
    dict(
        sample_id="cpp_001",
        slug="clean_vector_algo",
        repo_name="acme/numeric-lib",
        repo_path="src/numeric/percentile.cc",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: STL algorithms with comments and include guards.",
        body=r'''
#include "numeric/percentile.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace numeric {

std::vector<double> Percentiles(const std::vector<double>& values,
                                const std::vector<double>& fractions) {
  if (values.empty() || fractions.empty()) {
    return {};
  }
  std::vector<double> sorted(values);
  std::sort(sorted.begin(), sorted.end());

  std::vector<double> result;
  result.reserve(fractions.size());
  for (const double fraction : fractions) {
    if (fraction < 0.0 || fraction > 1.0) {
      continue;
    }
    const std::size_t index = static_cast<std::size_t>(
        fraction * static_cast<double>(sorted.size() - 1));
    result.push_back(sorted[index]);
  }
  return result;
}

double Median(const std::vector<double>& values) {
  const std::vector<double> medians = Percentiles(values, {0.5});
  return medians.empty() ? 0.0 : medians.front();
}

}  // namespace numeric
''',
    ),
    dict(
        sample_id="cpp_002",
        slug="clean_smart_pointers",
        repo_name="acme/arena",
        repo_path="src/arena/pool.hpp",
        license="apache-2.0",
        decision="keep",
        rules=[],
        notes="Baseline keep: RAII, smart pointers, move semantics.",
        body=r'''
#ifndef ACME_ARENA_POOL_HPP_
#define ACME_ARENA_POOL_HPP_

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace arena {

// A fixed chunk pool that hands out typed slots without per-object new.
template <typename T, std::size_t ChunkSize = 1024>
class Pool {
 public:
  Pool() = default;

  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  Pool(Pool&&) noexcept = default;
  Pool& operator=(Pool&&) noexcept = default;

  template <typename... Args>
  T* Create(Args&&... args) {
    if (used_ == ChunkSize) {
      blocks_.push_back(std::make_unique<T[]>(ChunkSize));
      used_ = 0;
    }
    T* slot = &blocks_.back()[used_++];
    return new (slot) T(std::forward<Args>(args)...);
  }

  std::size_t Capacity() const { return blocks_.size() * ChunkSize; }

  std::size_t Used() const {
    return blocks_.empty() ? 0 : (blocks_.size() - 1) * ChunkSize + used_;
  }

 private:
  std::vector<std::unique_ptr<T[]>> blocks_;
  std::size_t used_ = ChunkSize;
};

}  // namespace arena

#endif  // ACME_ARENA_POOL_HPP_
''',
    ),
    dict(
        sample_id="cpp_003",
        slug="clean_template_meta",
        repo_name="acme/type-utils",
        repo_path="include/type_utils/apply.hh",
        license="mit",
        decision="keep",
        rules=[],
        notes="Baseline keep: variadic templates and SFINAE free helpers.",
        body=r'''
#ifndef ACME_TYPE_UTILS_APPLY_HH_
#define ACME_TYPE_UTILS_APPLY_HH_

#include <tuple>
#include <type_traits>
#include <utility>

namespace type_utils {

// Invoke `f` with the elements of `tuple` unpacked as arguments.
template <typename F, typename Tuple, std::size_t... I>
constexpr auto ApplyImpl(F&& f, Tuple&& tuple, std::index_sequence<I...>)
    -> decltype(std::forward<F>(f)(
        std::get<I>(std::forward<Tuple>(tuple))...)) {
  return std::forward<F>(f)(std::get<I>(std::forward<Tuple>(tuple))...);
}

template <typename F, typename Tuple>
constexpr auto Apply(F&& f,
                     Tuple&& tuple) -> decltype(ApplyImpl(
    std::forward<F>(f), std::forward<Tuple>(tuple),
    std::make_index_sequence<std::tuple_size_v<std::decay_t<Tuple>>>{})) {
  return ApplyImpl(
      std::forward<F>(f), std::forward<Tuple>(tuple),
      std::make_index_sequence<std::tuple_size_v<std::decay_t<Tuple>>>{});
}

}  // namespace type_utils

#endif  // ACME_TYPE_UTILS_APPLY_HH_
''',
    ),
    dict(
        sample_id="cpp_004",
        slug="dup_running_stats_a",
        repo_name="acme/stats",
        repo_path="src/stats/running_stats.cc",
        license="mit",
        decision="keep",
        rules=[],
        notes="Duplicate group member A; the L1 exact dedup keeps one of the pair.",
        duplicate_group="dup_cpp_running_stats",
        body=_CPP_DUP_BODY,
    ),
    dict(
        sample_id="cpp_005",
        slug="dup_running_stats_b",
        repo_name="acme/stats-fork",
        repo_path="lib/stats/running_stats.cc",
        license="mit",
        decision="drop",
        rules=["exact_duplicate"],
        notes="Duplicate group member B: differs from cpp_004 only by trailing spaces.",
        duplicate_group="dup_cpp_running_stats",
        pad_trailing=True,
        body=_CPP_DUP_BODY,
    ),
    dict(
        sample_id="cpp_006",
        slug="copyright_header_only",
        repo_name="acme/legacy-common",
        repo_path="src/common/version.cc",
        license="mit",
        decision="drop",
        rules=["cpp_copyright_only"],
        notes="A long copyright banner with a two line stub: no real implementation.",
        body=r'''
/* ---------------------------------------------------------------------------
 * Copyright (c) 2009-2015 Acme Corporation. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
 * ------------------------------------------------------------------------ */

#include "common/version.h"

const char* VersionString() { return "1.4.2"; }
''',
    ),
    dict(
        sample_id="cpp_007",
        slug="macro_config_only",
        repo_name="acme/build-config",
        repo_path="src/config/features.h",
        license="mit",
        decision="drop",
        rules=["cpp_macro_only"],
        notes="Nothing but feature #defines and an include guard.",
        body=r'''
#ifndef ACME_FEATURES_H_
#define ACME_FEATURES_H_

#define ACME_ENABLE_AVX2 1
#define ACME_ENABLE_SSE41 1
#define ACME_ENABLE_OPENMP 0
#define ACME_ENABLE_LTO 1
#define ACME_MAX_THREADS 16
#define ACME_CACHE_LINE 64
#define ACME_DEFAULT_BLOCK 4096
#define ACME_ALIGNMENT 32
#define ACME_VERSION_MAJOR 1
#define ACME_VERSION_MINOR 4
#define ACME_VERSION_PATCH 2

#endif  // ACME_FEATURES_H_
''',
    ),
    dict(
        sample_id="cpp_008",
        slug="vendored_third_party",
        repo_name="acme/app-with-deps",
        repo_path="third_party/zlib/inflate.c",
        license="zlib",
        decision="drop",
        rules=["vendor_path"],
        notes="repo_path under third_party/: dropped by the path filter.",
        body=r'''
/* inflate.c -- zlib decompression
 * Copyright (C) 1995-2013 Jean-loup Gailly and Mark Adler
 */

#include "zutil.h"
#include "inftrees.h"
#include "inflate.h"

int ZEXPORT inflateReset(z_streamp strm) {
  struct inflate_state FAR *state;

  if (strm == Z_NULL || strm->state == Z_NULL) return Z_STREAM_ERROR;
  state = (struct inflate_state FAR *)strm->state;
  strm->total_in = strm->total_out = state->total = 0;
  strm->msg = Z_NULL;
  state->mode = HEAD;
  state->last = 0;
  state->havedict = 0;
  state->dmax = 32768U;
  state->head = Z_NULL;
  state->wsize = 0;
  state->whave = 0;
  state->wnext = 0;
  return Z_OK;
}
''',
    ),
    dict(
        sample_id="cpp_009",
        slug="generated_protobuf",
        repo_name="acme/proto-lib",
        repo_path="src/proto/message.pb.cc",
        license="apache-2.0",
        decision="drop",
        rules=["generated_marker"],
        notes="protobuf codegen banner.",
        body=r'''
// Generated by the protocol buffer compiler.  DO NOT EDIT!
// source: proto/message.proto

#include "proto/message.pb.h"

#include <algorithm>

namespace proto {

Message::Message() : id_(0), body_() {}
Message::~Message() {}

const std::string& Message::body() const { return body_; }

void Message::set_body(const std::string& value) { body_ = value; }

int Message::id() const { return id_; }

void Message::set_id(int value) { id_ = value; }

}  // namespace proto
''',
    ),
    dict(
        sample_id="cpp_010",
        slug="syntax_error",
        repo_name="acme/broken-merge",
        repo_path="src/core/engine.cc",
        license="mit",
        decision="drop",
        rules=["tree_sitter_error_ratio"],
        notes=(
            "Truncated mid initializer list: an unterminated array with no closing "
            "braces, so tree-sitter covers most of the file in ERROR bytes."
        ),
        body=r'''
#include "core/engine.h"

namespace core {

namespace {
const int kDefaultThreads[] = {1, 2, 4, 8, 16,
''',
    ),
    dict(
        sample_id="cpp_011",
        slug="max_line_len_table",
        repo_name="acme/lookup-tables",
        repo_path="src/tables/constants.cc",
        license="mit",
        decision="drop",
        rules=["max_line_len"],
        notes="A single initialiser line well past 1,500 characters.",
        body=(
            '#include "tables/constants.h"\n\n'
            "namespace tables {\n\n"
            "const int kLookup[] = {"
            + ",".join(str(index) for index in range(600))
            + "};\n\n"
            "std::size_t LookupSize() { return sizeof(kLookup) / sizeof(kLookup[0]); }\n\n"
            "}  // namespace tables\n"
        ),
    ),
    dict(
        sample_id="cpp_012",
        slug="minified_single_line",
        repo_name="acme/obfuscated",
        repo_path="src/obf/entry.cc",
        license="mit",
        decision="drop",
        rules=["minified_single_line"],
        notes="An obfuscated 2 kB single line.",
        body=(
            "#include <cstdio>\n"
            "int main(){"
            + "".join(f"int v{index}={index}^42;" for index in range(220))
            + 'printf("done");return 0;}\n'
        ),
    ),
    dict(
        sample_id="cpp_013",
        slug="license_agpl",
        repo_name="copyleft/hpc-kit",
        repo_path="src/hpc/reduce.cc",
        license="agpl-3.0",
        decision="drop",
        rules=["license_not_whitelisted"],
        notes="AGPL-3.0 outside the permissive whitelist; content itself is fine.",
        body=r'''
#include "hpc/reduce.h"

#include <numeric>

namespace hpc {

double Sum(const double* values, std::size_t count) {
  return std::accumulate(values, values + count, 0.0);
}

double Mean(const double* values, std::size_t count) {
  if (count == 0) {
    return 0.0;
  }
  return Sum(values, count) / static_cast<double>(count);
}

}  // namespace hpc
''',
    ),
    dict(
        sample_id="cpp_014",
        slug="aws_credentials",
        repo_name="acme/s3-client",
        repo_path="src/storage/s3_client.cc",
        license="mit",
        decision="keep_redacted",
        rules=["redact_aws_key"],
        notes="Keep, redact the AKIA id and the matching secret.",
        body=r'''
#include "storage/s3_client.h"

#include <string>

namespace storage {
namespace {

constexpr char kAccessKeyId[] = "AKIAIOSFODNN7EXAMPLE";
constexpr char kSecretAccessKey[] =
    "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";

}  // namespace

S3Client::S3Client(std::string bucket) : bucket_(std::move(bucket)) {}

bool S3Client::Put(const std::string& key, const std::string& body) {
  const std::string url = "https://" + bucket_ + ".s3.amazonaws.com/" + key;
  return transport_.Send(url, body, kAccessKeyId, kSecretAccessKey);
}

}  // namespace storage
''',
    ),
    dict(
        sample_id="cpp_015",
        slug="github_token",
        repo_name="acme/ci-hooks",
        repo_path="src/ci/hooks.cc",
        license="mit",
        decision="keep_redacted",
        rules=["redact_github_token"],
        notes="Keep, redact the ghp_ token.",
        body=r'''
#include "ci/hooks.h"

#include <string>

namespace ci {

namespace {
constexpr char kGithubToken[] = "ghp_16C7e42F292c6912E7710c838347Ae178B4a";
constexpr char kApiRoot[] = "https://api.github.com";
}  // namespace

bool Dispatch(const std::string& repo, const std::string& event) {
  const std::string url = std::string(kApiRoot) + "/repos/" + repo + "/dispatches";
  return http_.Post(url, R"({"event_type": ")" + event + R"("})", kGithubToken);
}

}  // namespace ci
''',
    ),
    dict(
        sample_id="cpp_016",
        slug="private_key_block",
        repo_name="acme/licensing",
        repo_path="src/licensing/verify.cc",
        license="mit",
        decision="keep_redacted",
        rules=["redact_private_key"],
        notes="Keep, redact the whole PEM private key block.",
        body=r'''
#include "licensing/verify.h"

#include <string>

namespace licensing {

namespace {

constexpr char kSigningKey[] = R"(
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA0Z3VS5JJcds3xfn/ygWyF8PbnGy0AHB7MhgHcTz6sE2I2yPB
aFDrBz0hKpQ0vJ0jV2h0kZ1cTf7l2nQ5r9sX4mW8pL3dY6bN1gH0jK7fR2vC5xZ
-----END RSA PRIVATE KEY-----
)";

}  // namespace

bool VerifySignature(const std::string& payload, const std::string& signature) {
  return crypto_.Verify(payload, signature, kSigningKey);
}

}  // namespace licensing
''',
    ),
    dict(
        sample_id="cpp_017",
        slug="email_and_ip",
        repo_name="acme/telemetry-agent",
        repo_path="src/agent/endpoint.cc",
        license="mit",
        decision="keep_redacted",
        rules=["redact_email", "redact_ipv4"],
        notes="Keep, redact both the operator address and the collector host.",
        body=r'''
#include "agent/endpoint.h"

#include <string>

namespace agent {

namespace {
constexpr char kOperatorEmail[] = "j.rivera@acme-corp.io";
constexpr char kCollectorHost[] = "10.42.7.19";
constexpr int kCollectorPort = 9090;
}  // namespace

std::string MetricsEndpoint() {
  return std::string("http://") + kCollectorHost + ":" +
         std::to_string(kCollectorPort) + "/metrics";
}

std::string OperatorContact() { return kOperatorEmail; }

}  // namespace agent
''',
    ),
    dict(
        sample_id="cpp_018",
        slug="dup_5gram_printf",
        repo_name="acme/trace-lib",
        repo_path="src/trace/emit.cc",
        license="mit",
        decision="drop",
        rules=["dup_5gram_ratio"],
        notes="Forty byte identical printf lines: 5-gram template bloat.",
        body=(
            "#include <cstdio>\n\n"
            "void Emit(int code) {\n"
            + _repeat('  std::printf("trace event code=%d\\n", code);', 40)
            + "}\n"
        ),
    ),
    dict(
        sample_id="cpp_019",
        slug="clean_raii_lock",
        repo_name="acme/concurrency",
        repo_path="src/concurrency/scoped_lock.hh",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: RAII mutex wrapper with deleted copy operations.",
        body=r'''
#ifndef ACME_CONCURRENCY_SCOPED_LOCK_HH_
#define ACME_CONCURRENCY_SCOPED_LOCK_HH_

#include <mutex>

namespace concurrency {

// RAII wrapper that accepts a mutex reference and locks it on construction.
class ScopedLock {
 public:
  explicit ScopedLock(std::mutex& mutex) : mutex_(mutex) { mutex_.lock(); }

  ~ScopedLock() { mutex_.unlock(); }

  ScopedLock(const ScopedLock&) = delete;
  ScopedLock& operator=(const ScopedLock&) = delete;
  ScopedLock(ScopedLock&&) = delete;
  ScopedLock& operator=(ScopedLock&&) = delete;

 private:
  std::mutex& mutex_;
};

}  // namespace concurrency

#endif  // ACME_CONCURRENCY_SCOPED_LOCK_HH_
''',
    ),
    dict(
        sample_id="cpp_020",
        slug="clean_header_guard",
        repo_name="acme/geometry",
        repo_path="include/geometry/vec2.hpp",
        ext="hpp",
        license="bsd-3-clause",
        decision="keep",
        rules=[],
        notes="Keep: header only vector math with operators.",
        body=r'''
#ifndef ACME_GEOMETRY_VEC2_HPP_
#define ACME_GEOMETRY_VEC2_HPP_

#include <cmath>

namespace geometry {

struct Vec2 {
  double x = 0.0;
  double y = 0.0;

  Vec2 operator+(const Vec2& other) const { return {x + other.x, y + other.y}; }

  Vec2 operator-(const Vec2& other) const { return {x - other.x, y - other.y}; }

  Vec2 operator*(double scalar) const { return {x * scalar, y * scalar}; }

  double Dot(const Vec2& other) const { return x * other.x + y * other.y; }

  double Length() const { return std::sqrt(Dot(*this)); }
};

inline Vec2 Normalize(const Vec2& value) {
  const double length = value.Length();
  return length > 0.0 ? value * (1.0 / length) : Vec2{};
}

}  // namespace geometry

#endif  // ACME_GEOMETRY_VEC2_HPP_
''',
    ),
    dict(
        sample_id="cpp_021",
        slug="invalid_utf8",
        repo_name="legacy/latin1-core",
        repo_path="src/legacy/parse.cc",
        license="mit",
        decision="drop",
        rules=["invalid_utf8"],
        notes="Latin-1 bytes in a comment: must fail strict UTF-8 decode.",
        body_bytes=(
            b"// caf\xe9 \xff\xfe garbled comment from the 2011 vendor drop\n"
            b"int Parse(const char* input) {\n"
            b"  return input == nullptr ? 0 : static_cast<int>(input[0]);\n"
            b"}\n"
        ),
    ),
    dict(
        sample_id="cpp_022",
        slug="too_small",
        repo_name="scratch/tiny",
        repo_path="scratch/main.cc",
        license="mit",
        decision="drop",
        rules=["size_too_small"],
        notes="Under the 100 B byte floor.",
        body=r'''int main() { return 0; }
''',
    ),
    dict(
        sample_id="cpp_023",
        slug="base64_blob",
        repo_name="acme/resource-embed",
        repo_path="src/resource/icons.cc",
        license="mit",
        decision="drop",
        rules=["base64_heavy"],
        notes="Six embedded base64 blobs dominate the character mix.",
        body=(
            '#include "resource/icons.h"\n\n'
            "namespace resource {\n\n"
            "const char* kIcons[] = {\n"
            + _repeat(
                '    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4'
                '2mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg==",',
                6,
            )
            + "};\n\n"
            "std::size_t IconCount() { return sizeof(kIcons) / sizeof(kIcons[0]); }\n\n"
            "}  // namespace resource\n"
        ),
    ),
    dict(
        sample_id="cpp_024",
        slug="license_bsd",
        repo_name="acme/bit-twiddle",
        repo_path="src/bits/popcount.cc",
        license="bsd-3-clause",
        decision="keep",
        rules=[],
        notes="Keep: BSD-3-Clause whitelisted, hand written popcount.",
        body=r'''
#include "bits/popcount.h"

#include <cstdint>

namespace bits {

std::uint32_t PopCount(std::uint64_t value) {
  std::uint32_t count = 0;
  while (value) {
    value &= value - 1;
    ++count;
  }
  return count;
}

std::uint32_t LeadingZeros(std::uint64_t value) {
  if (value == 0) {
    return 64;
  }
  return static_cast<std::uint32_t>(__builtin_clzll(value));
}

}  // namespace bits
''',
    ),
    dict(
        sample_id="cpp_025",
        slug="dialect_cpp20_concepts",
        repo_name="acme/concepts",
        repo_path="include/concepts/numeric.hpp",
        ext="hpp",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: C++20 concepts/requires. Slightly dialect specific, must NOT be dropped.",
        body=r'''
#ifndef ACME_CONCEPTS_NUMERIC_HPP_
#define ACME_CONCEPTS_NUMERIC_HPP_

#include <concepts>
#include <type_traits>

namespace concepts {

template <typename T>
concept Addable = requires(T left, T right) {
  { left + right } -> std::convertible_to<T>;
};

template <typename T>
concept Numeric = std::is_arithmetic_v<T> && Addable<T>;

template <Numeric T>
constexpr T Sum(const T* values, std::size_t count) {
  T total{};
  for (std::size_t index = 0; index < count; ++index) {
    total = total + values[index];
  }
  return total;
}

template <typename T>
  requires Numeric<T> && requires(T value) { value * 2; }
constexpr T Double(T value) {
  return value * static_cast<T>(2);
}

}  // namespace concepts

#endif  // ACME_CONCEPTS_NUMERIC_HPP_
''',
    ),
    dict(
        sample_id="cpp_026",
        slug="hex_dump",
        repo_name="acme/crash-tools",
        repo_path="src/crash/dump.cc",
        license="mit",
        decision="drop",
        rules=["hex_dump_heavy"],
        notes="A raw hex dump of the ELF header dominates the character mix.",
        body=(
            "// captured from the crash reporter\n"
            + "".join(
                f"// {offset:08x}  "
                + " ".join(f"{(offset + step) % 256:02x}" for step in range(16))
                + "  |................|\n"
                for offset in range(0, 512, 16)
            )
        ),
    ),
    dict(
        sample_id="cpp_027",
        slug="clean_gtest",
        repo_name="acme/numeric-lib",
        repo_path="test/percentile_test.cc",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: a real gtest file with fixtures and expectations.",
        body=r'''
#include "numeric/percentile.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

class PercentileTest : public ::testing::Test {
 protected:
  std::vector<double> values_ = {3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0};
};

TEST_F(PercentileTest, MedianOfEvenSampleIsInterior) {
  const double median = numeric::Median(values_);
  EXPECT_GE(median, 3.0);
  EXPECT_LE(median, 4.0);
}

TEST_F(PercentileTest, RejectsFractionOutsideUnitInterval) {
  const std::vector<double> result = numeric::Percentiles(values_, {-0.5, 1.5});
  EXPECT_TRUE(result.empty());
}

TEST_F(PercentileTest, EmptyInputYieldsEmptyOutput) {
  const std::vector<double> empty;
  EXPECT_TRUE(numeric::Percentiles(empty, {0.5}).empty());
  EXPECT_DOUBLE_EQ(numeric::Median(empty), 0.0);
}

}  // namespace
''',
    ),
    dict(
        sample_id="cpp_028",
        slug="empty_file",
        repo_name="acme/legacy-common",
        repo_path="src/common/placeholder.cc",
        license="mit",
        decision="drop",
        rules=["size_too_small"],
        notes="An empty translation unit left behind by a rename.",
        body=r'''

''',
    ),
    dict(
        sample_id="cpp_029",
        slug="clean_opengl_shader",
        repo_name="acme/renderer",
        repo_path="src/render/shader_source.cc",
        license="mit",
        decision="keep",
        rules=[],
        notes="Keep: embedded GLSL vertex shader, high symbol density but valid C++.",
        body=r'''
#include "render/shader_source.h"

namespace render {

const char* kVertexShader = R"glsl(
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
out vec3 v_normal;
void main() {
  v_normal = mat3(transpose(inverse(model))) * normal;
  gl_Position = projection * view * model * vec4(position, 1.0);
}
)glsl";

const char* VertexShaderSource() { return kVertexShader; }

}  // namespace render
''',
    ),
    dict(
        sample_id="cpp_030",
        slug="symbol_soup",
        repo_name="acme/art-assets",
        repo_path="src/art/banner.cc",
        license="mit",
        decision="drop",
        rules=["alpha_frac"],
        notes="ASCII art banner: alphabetic fraction far below 0.25. Also fails R4; R2 fires first.",
        body=(
            "// ░░░▒▒▒▓▓▓ banner split into geometry\n"
            + _repeat(
                "((( [[[ ]]] ))) {{{ }}} @@@ ### *** +++ === --- >>> <<< &&& ||| ^^^ ~~~ %%%",
                6,
            )
        ),
    ),
]


# (language, entries) pairs.  The language is owned by the group so an entry
# never has to repeat it, which also stops a copy/pasted entry from claiming
# the wrong language.
GROUPS = [
    ("python", PYTHON_SAMPLES),
    ("javascript", JS_SAMPLES),
    ("cpp", CPP_SAMPLES),
]

SAMPLES = PYTHON_SAMPLES + JS_SAMPLES + CPP_SAMPLES


def _sha256(data: bytes) -> str:
    """Return the lowercase hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _rel_path(lang: str, entry: dict) -> str:
    """Return the fixture-relative path a sample is written to."""
    ext = entry.get("ext") or LANG_EXTS[lang]
    return f"{LANG_DIRS[lang]}/{entry['sample_id']}_{entry['slug']}{ext}"


def _materialise(entry: dict) -> tuple[bytes, str]:
    """Return ``(bytes, encoding)`` for one sample entry."""
    if "body_bytes" in entry:
        return entry["body_bytes"], "raw-bytes"
    text = textwrap.dedent(entry["body"])
    if entry.get("pad_trailing"):
        text = _with_trailing_whitespace(text)
    text = text.lstrip("\n").rstrip("\n") + "\n"
    return text.encode("utf-8"), "utf-8"


def build() -> list[dict]:
    """Write every sample file and return the manifest rows."""
    rows = []
    for lang, entries in GROUPS:
        for entry in entries:
            rel_path = _rel_path(lang, entry)
            target = FIXTURE_ROOT / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            data, encoding = _materialise(entry)
            target.write_bytes(data)
            rows.append(
                {
                    "sample_id": entry["sample_id"],
                    "lang": lang,
                    "path": rel_path,
                    "repo_name": entry["repo_name"],
                    "repo_path": entry["repo_path"],
                    "license": entry["license"],
                    "encoding": encoding,
                    "size_bytes": len(data),
                    "content_sha256": _sha256(data),
                    "duplicate_group": entry.get("duplicate_group"),
                    "expected": {
                        "decision": entry["decision"],
                        "rules": list(entry["rules"]),
                        "notes": entry["notes"],
                    },
                }
            )
    return rows


def main() -> None:
    """Regenerate every sample file plus ``manifest.jsonl``."""
    rows = build()
    manifest_path = FIXTURE_ROOT / MANIFEST_NAME
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    total_bytes = sum(row["size_bytes"] for row in rows)
    print(f"wrote {len(rows)} samples ({total_bytes} B) -> {manifest_path}")


if __name__ == "__main__":
    main()
