from __future__ import annotations

import ast

from src.synthesis.ast_auditor import (
    FORBIDDEN_ATTRS,
    FORBIDDEN_CALLS,
    TERMINATION_NAMES,
    _find_dangerous_patterns,
    _fold_string,
)
from src.synthesis.sandbox_runner import wrap_with_sentinel as _wrap_with_sentinel

__all__ = ["check_safe_python_ast", "wrap_with_sentinel"]


def wrap_with_sentinel(code: str, test_harness: str) -> tuple[str, str]:
    """Re-export of the synthesis composer so both judging paths share one sentinel protocol."""
    return _wrap_with_sentinel(code, test_harness)


def check_safe_python_ast(code: str, strict: bool = True) -> tuple[bool, list[str]]:
    """Verify Python syntax and block the AST patterns that let a solution escape the judge.

    strict=True (synthesis): also blocks `sys`, `pathlib`, `pytest`, dunder module handles — a
    generated reference solution has no business touching the host.
    strict=False (judging): allows `sys`/`pathlib`/`typing`, because `sys.setrecursionlimit` and
    `sys.stdin` are normal competitive-programming usage and blocking them scored correct
    solutions as failures. Termination shortcuts are blocked in both modes: `sys.exit(0)` (or
    `raise SystemExit(0)`) is what made an early exit look like a pass.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"syntax_error:{exc.msg}"]

    dangerous = _find_dangerous_patterns(tree, strict=strict)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in TERMINATION_NAMES:
            dangerous.append(f"dangerous_name:{node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in {"_exit", "exit"}:
            # Narrow to the module-level forms (sys.exit / os._exit) so a class method named
            # `exit` in an ordinary solution is not a false positive.
            base = node.value
            root = base.id if isinstance(base, ast.Name) else (base.attr if isinstance(base, ast.Attribute) else None)
            if root in {"sys", "os", "builtins"}:
                dangerous.append(f"dangerous_call:{root}.{node.attr}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2:
                literal = _fold_string(node.args[1])
                if literal in FORBIDDEN_ATTRS | FORBIDDEN_CALLS | {"exit", "_exit", "SystemExit"}:
                    dangerous.append(f"dangerous_getattr:{literal}")
        elif isinstance(node, ast.Raise) and node.exc is not None:
            # `raise SystemExit(0)` and `raise BaseException()` both end the run without a failure.
            exc_name = node.exc.func.id if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name) else (
                node.exc.id if isinstance(node.exc, ast.Name) else None
            )
            if exc_name in TERMINATION_NAMES:
                dangerous.append(f"dangerous_raise:{exc_name}")
    return len(dangerous) == 0, sorted(set(dangerous))