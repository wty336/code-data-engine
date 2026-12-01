from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXC_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))(?::.*)?$")


@dataclass
class SandboxOutcome:
    passed: bool
    error_type: str | None
    stderr: str

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "error_type": self.error_type, "stderr": self.stderr}


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore") + "...[truncated]"


def parse_error_type(stderr: str) -> str:
    for line in reversed(stderr.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        m = EXC_LINE_RE.match(stripped)
        if m:
            return m.group(1)
    return "RuntimeError"


def wrap_with_sentinel(code: str, test_harness: str) -> tuple[str, str]:
    """Append a per-run random sentinel print after all tests so an early exit cannot look like a pass.

    A process that exits 0 without reaching this line is reported as SentinelMissingError. Measured
    on the delivered Stage 2 data: a solution whose first statement was `raise SystemExit(0)` made
    run_in_sandbox return passed=True, because returncode 0 was the only completion signal.
    """
    if not isinstance(test_harness, str):
        # A list/tuple of asserts renders as a valid Python list literal, so the script would run
        # nothing and still print the sentinel: a silent false pass from a caller typo.
        raise TypeError(f"test_harness must be a single source string, got {type(test_harness).__name__}")
    if not test_harness.strip():
        raise ValueError("test_harness is empty; a sentinel-only run would prove nothing.")
    sentinel = f"__CDE_PASS_{uuid.uuid4().hex}__"
    script = f"{code}\n\n{test_harness}\n\nprint({sentinel!r}, flush=True)\n"
    return script, sentinel


def run_in_sandbox(
    code: str,
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    expected_stdout_sentinel: str | None = None,
    require_sentinel: bool = False,
) -> SandboxOutcome:
    """Execute Python code in an isolated (-I) subprocess inside a temporary working directory.

    require_sentinel=True makes "exited 0" insufficient: the script must also reach the sentinel
    print, so `sys.exit(0)`, `os._exit(0)` and `raise SystemExit(0)` cannot masquerade as success.
    Callers that verify unit tests should always pass it.
    """
    if require_sentinel and not expected_stdout_sentinel:
        raise ValueError("require_sentinel=True needs expected_stdout_sentinel (use wrap_with_sentinel).")

    safe_env = {"PYTHONIOENCODING": "utf-8"}
    for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH"):
        if key in os.environ:
            safe_env[key] = os.environ[key]

    with tempfile.TemporaryDirectory(prefix="cde_sandbox_") as tmp_dir:
        script_path = Path(tmp_dir) / "main.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(script_path)],
                cwd=tmp_dir,
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return SandboxOutcome(passed=False, error_type="TimeoutError", stderr=f"Execution timed out after {timeout_sec}s")

    if proc.returncode == 0:
        if expected_stdout_sentinel is not None:
            stdout_tail = (proc.stdout or "").rstrip()
            if not stdout_tail.endswith(expected_stdout_sentinel):
                return SandboxOutcome(
                    passed=False,
                    error_type="SentinelMissingError",
                    stderr=(
                        "Execution exited 0 before reaching the test-completion sentinel "
                        f"(stdout tail: {stdout_tail[-120:]!r})."
                    ),
                )
        return SandboxOutcome(passed=True, error_type=None, stderr="")

    stderr_text = _truncate_utf8((proc.stderr or proc.stdout or "").strip(), max_output_bytes)
    return SandboxOutcome(passed=False, error_type=parse_error_type(stderr_text), stderr=stderr_text)


def run_batch_in_sandbox(
    jobs: list[tuple[str, str]],
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    max_workers: int = 8,
    expected_sentinels: dict[str, str] | None = None,
    require_sentinel: bool = False,
) -> dict[str, SandboxOutcome]:
    if not jobs:
        return {}
    sentinels = expected_sentinels or {}
    if require_sentinel:
        missing = [slot_id for slot_id, _ in jobs if not sentinels.get(slot_id)]
        if missing:
            raise ValueError(f"require_sentinel=True but no sentinel was supplied for {len(missing)} job(s), e.g. {missing[:3]}")
    results: dict[str, SandboxOutcome] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        futures = {
            slot_id: pool.submit(
                run_in_sandbox,
                code,
                timeout_sec,
                max_output_bytes,
                sentinels.get(slot_id),
                require_sentinel,
            )
            for slot_id, code in jobs
        }
        for slot_id, fut in futures.items():
            results[slot_id] = fut.result()
    return results