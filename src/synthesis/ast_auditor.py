from __future__ import annotations

import ast
from typing import Any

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
    }
)
FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "input", "breakpoint"})


def _find_dangerous_patterns(tree: ast.AST) -> list[str]:
    reasons: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in FORBIDDEN_MODULES:
                reasons.append(f"dangerous_import:{root}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                reasons.append(f"dangerous_call:{node.func.id}")
            elif node.func.id == "open":
                reasons.append("dangerous_call:open")
    return sorted(set(reasons))


def _calls_entry_point(expr: ast.AST, entry_point: str) -> bool:
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == entry_point:
                return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == entry_point:
                return True
    return False


def _is_tautological_assert(test_expr: ast.AST) -> bool:
    if isinstance(test_expr, ast.Constant):
        return True
    if isinstance(test_expr, ast.Compare) and len(test_expr.comparators) == 1:
        return ast.unparse(test_expr.left) == ast.unparse(test_expr.comparators[0])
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

    reasons.extend(_find_dangerous_patterns(sol_tree))
    reasons.extend(_find_dangerous_patterns(test_tree))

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
