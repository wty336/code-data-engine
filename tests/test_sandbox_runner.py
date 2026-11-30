from __future__ import annotations

from src.synthesis.sandbox_runner import run_batch_in_sandbox, run_in_sandbox


def test_sandbox_passes_valid_code_and_captures_assertion_error() -> None:
    ok = run_in_sandbox("def f(x):\n    return x * 2\nassert f(3) == 6\n", timeout_sec=2.0)
    assert ok.passed is True
    assert ok.error_type is None

    fail = run_in_sandbox("def f(x):\n    return x + 1\nassert f(3) == 6\n", timeout_sec=2.0)
    assert fail.passed is False
    assert fail.error_type == "AssertionError"
    assert "AssertionError" in fail.stderr


def test_sandbox_kills_infinite_loop_and_truncates_output() -> None:
    timeout_res = run_in_sandbox("while True:\n    pass\n", timeout_sec=0.5)
    assert timeout_res.passed is False
    assert timeout_res.error_type == "TimeoutError"

    noisy = run_in_sandbox("raise RuntimeError('x' * 10000)\n", timeout_sec=2.0, max_output_bytes=512)
    assert noisy.passed is False
    assert noisy.error_type == "RuntimeError"
    assert len(noisy.stderr.encode("utf-8")) <= 600


def test_sandbox_batch_runner_preserves_order() -> None:
    jobs = [
        ("id_1", "assert 1 + 1 == 2"),
        ("id_2", "assert 1 + 1 == 3"),
    ]
    results = run_batch_in_sandbox(jobs, timeout_sec=2.0, max_workers=2)
    assert results["id_1"].passed is True
    assert results["id_2"].passed is False
    assert results["id_2"].error_type == "AssertionError"


def test_sandbox_rejects_early_exit_when_sentinel_is_required() -> None:
    outcome = run_in_sandbox(
        "import sys\nsys.exit(0)\nprint('__CDE_SENTINEL__')",
        timeout_sec=1.0,
        expected_stdout_sentinel="__CDE_SENTINEL__",
    )
    assert outcome.passed is False
    assert outcome.error_type == "SentinelMissingError"
