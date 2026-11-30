from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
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


def run_in_sandbox(
    code: str,
    timeout_sec: float = 10.0,
    max_output_bytes: int = 4096,
    expected_stdout_sentinel: str | None = None,
) -> SandboxOutcome:
    """Execute Python code in an isolated (-I) subprocess inside a temporary working directory."""
    safe_env = {"PYTHONIOENCODING": "utf-8"}
    for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH"):
        if key in os.environ:
            safe_env[key] = os.environ[key]

    with tempfile.TemporaryDirectory(prefix="cde_sandbox_") as tmp_dir:
        script_path = Path(tmp_dir) / "main.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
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
                    stderr="Execution exited 0 before reaching test completion sentinel.",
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
) -> dict[str, SandboxOutcome]:
    if not jobs:
        return {}
    sentinels = expected_sentinels or {}
    results: dict[str, SandboxOutcome] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(jobs)))) as pool:
        futures = {
            slot_id: pool.submit(run_in_sandbox, code, timeout_sec, max_output_bytes, sentinels.get(slot_id))
            for slot_id, code in jobs
        }
        for slot_id, fut in futures.items():
            results[slot_id] = fut.result()
    return results
