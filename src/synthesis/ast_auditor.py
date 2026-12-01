from __future__ import annotations

import ast
from typing import Any

# Strict mode gates *synthesis*: generated reference solutions and their unit tests must be able to
# run in the judging sandbox and nothing else, so every import that can touch the host is refused.
FORBIDDEN_MODULES = frozenset(
    {
        "os",
        "subprocess",
        "shutil",
        "socket",
        "urllib",
        "http",
        "requests",
        "ctypes",
        "multiprocessing",
        "signal",
        "pathlib",
        "tempfile",
        "sys",
        "pytest",
        "unittest",
        "importlib",
        "builtins",
        "io",
        "gc",
        "atexit",
        "resource",
        "mmap",
    }
)
# Judging mode gates *candidate solutions*. `sys` is legitimate competitive-programming usage
# (`sys.setrecursionlimit`, `sys.stdin`), and blocking it scored correct solutions as failures.
JUDGE_ALLOWED_MODULES = frozenset({"sys", "pathlib", "typing", "collections", "itertools", "functools"})
JUDGE_EXTRA_FORBIDDEN_MODULES = frozenset({"importlib", "builtins", "io", "gc", "atexit", "resource", "mmap"})

FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "input", "breakpoint"})
# Names that terminate the interpreter; used to defeat `raise SystemExit(0)` as a "pass".
TERMINATION_NAMES = frozenset({"SystemExit", "exit", "quit", "BaseException", "KeyboardInterrupt"})
# getattr(x, "<these>") reaches the same capability through a string indirection.
FORBIDDEN_ATTRS = frozenset({"system", "popen", "remove", "unlink", "rmtree", "_exit", "exit"})
STRICT_ONLY_NAMES = frozenset({"__builtins__", "__loader__", "__spec__", "__file__"})


def _forbidden_modules(strict: bool) -> frozenset[str]:
    if strict:
        return FORBIDDEN_MODULES
    return (FORBIDDEN_MODULES - JUDGE_ALLOWED_MODULES) | JUDGE_EXTRA_FORBIDDEN_MODULES


def _fold_string(node: ast.AST) -> str | None:
    """Recover a constant string from `"o" "s"` / `"o" + "s"` style obfuscation."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _fold_string(node.left), _fold_string(node.right)
        if left is not None and right is not None:
            return left + right
    if isinstance(node, ast.JoinedStr) and all(isinstance(v, ast.Constant) for v in node.values):
        return "".join(str(v.value) for v in node.values)
    return None


def _find_dangerous_patterns(tree: ast.AST, strict: bool = True) -> list[str]:
    reasons: list[str] = []
    blocked_modules = _forbidden_modules(strict)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in blocked_modules:
                    reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in blocked_modules:
                reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in FORBIDDEN_CALLS:
                    reasons.append(f"dangerous_call:{node.func.id}")
                elif node.func.id == "open":
                    reasons.append("dangerous_call:open")
                elif node.func.id == "getattr" and len(node.args) >= 2:
                    literal = _fold_string(node.args[1])
                    if literal in FORBIDDEN_ATTRS | FORBIDDEN_CALLS:
                        reasons.append(f"dangerous_getattr:{literal}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                # Only reachable after importing os/subprocess, which is refused above; flag it so
                # the reason string names the real capability rather than just the import.
                reasons.append(f"dangerous_call:{node.func.attr}")
        elif isinstance(node, ast.Name) and strict and node.id in STRICT_ONLY_NAMES:
            reasons.append(f"dangerous_name:{node.id}")
    return sorted(set(reasons))


def _calls_entry_point(expr: ast.AST, entry_point: str) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == entry_point:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == entry_point:
                return True
    return False


def _const_truth(node: ast.AST) -> bool | None:
    """Statically decide whether an expression is a constant truthy/falsy literal."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return len(node.elts) > 0
    if isinstance(node, ast.Dict):
        return len(node.keys) > 0
    return None


def _is_tautological_assert(test_expr: ast.AST) -> bool:
    """Detect assertions whose truth does not depend on the code under test.

    `assert f(x) == 1 or True` is the exact shape that let the Stage 2 audit report
    `audit passed=True, assert_count=5` over five vacuous assertions, so this walks the whole test
    expression instead of only looking at its top level.
    """
    if isinstance(test_expr, ast.Constant):
        return True
    if (
        isinstance(test_expr, ast.Compare)
        and len(test_expr.comparators) == 1
        and ast.unparse(test_expr.left) == ast.unparse(test_expr.comparators[0])
    ):
        return True  # x == x
    for node in ast.walk(test_expr):
        if isinstance(node, ast.BoolOp):
            rendered = [ast.unparse(v) for v in node.values]
            if len(rendered) != len(set(rendered)):
                return True  # X or X / X and X
            for value in node.values:
                truth = _const_truth(value)
                if truth is None:
                    continue
                if isinstance(node.op, ast.Or) and truth:
                    return True  # X or True
                if isinstance(node.op, ast.And) and not truth:
                    return True  # X and False
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            if _const_truth(node.operand) is not None:
                return True  # not <literal>
        elif isinstance(node, ast.IfExp):
            for branch in (node.body, node.orelse):
                if _const_truth(branch) is not None:
                    return True  # <literal> if X else <literal>
    return False


def audit_synthesis_code(
    solution_code: str,
    unit_tests: str,
    entry_point: str,
    min_asserts: int = 5,
) -> dict[str, Any]:
    reasons: list[str] = []
    try:
        sol_tree = ast.parse(solution_code)
    except SyntaxError as exc:
        return {"passed": False, "assert_count": 0, "reasons": [f"solution_syntax_error:{exc.msg}"]}

    try:
        test_tree = ast.parse(unit_tests)
    except SyntaxError as exc:
        return {"passed": False, "assert_count": 0, "reasons": [f"tests_syntax_error:{exc.msg}"]}

    defined_names = {
        n.name
        for n in ast.walk(sol_tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    if entry_point not in defined_names:
        reasons.append(f"missing_entry_point:{entry_point}")

    reasons.extend(_find_dangerous_patterns(sol_tree, strict=True))
    reasons.extend(_find_dangerous_patterns(test_tree, strict=True))

    unique_valid_asserts: set[str] = set()
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Assert):
            if _is_tautological_assert(node.test):
                continue
            if not _calls_entry_point(node.test, entry_point):
                continue
            unique_valid_asserts.add(ast.unparse(node.test))

    assert_count = len(unique_valid_asserts)
    if assert_count < min_asserts:
        reasons.append(f"insufficient_valid_asserts:{assert_count}<{min_asserts}")

    dedup_reasons = sorted(set(reasons))
    return {"passed": len(dedup_reasons) == 0, "assert_count": assert_count, "reasons": dedup_reasons}