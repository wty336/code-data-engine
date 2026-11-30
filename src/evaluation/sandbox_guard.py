from __future__ import annotations

import ast
import uuid

from src.synthesis.ast_auditor import _find_dangerous_patterns


def check_safe_python_ast(code: str) -> tuple[bool, list[str]]:
    """Verify Python syntax and block dangerous imports/calls (sys, os, subprocess, eval, exec, etc.)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}"]
    dangerous = _find_dangerous_patterns(tree)
    # Also block direct SystemExit / BaseException termination shortcuts or builtins/sys getattr tricks
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in {"SystemExit", "exit", "quit"}:
            dangerous.append(f"dangerous_name:{node.id}")
    return len(dangerous) == 0, sorted(set(dangerous))


def wrap_with_sentinel(code: str, test_harness: str) -> tuple[str, str]:
    """Append a per-run random sentinel print after all tests to defeat sys.exit(0)/os._exit(0) hacks."""
    sentinel = f"__CDE_PASS_{uuid.uuid4().hex}__"
    script = f"{code}\n\n{test_harness}\n\nprint({sentinel!r}, flush=True)\n"
    return script, sentinel
