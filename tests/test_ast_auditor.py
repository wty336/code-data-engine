from __future__ import annotations

from src.synthesis.ast_auditor import audit_synthesis_code


def test_ast_auditor_passes_valid_solution_and_tests() -> None:
    sol = "def add(a: int, b: int) -> int:\n    return a + b\n"
    tests = (
        "assert add(1, 2) == 3\n"
        "assert add(0, 0) == 0\n"
        "assert add(-1, 1) == 0\n"
        "assert add(-5, -3) == -8\n"
        "assert add(100, 200) == 300\n"
    )
    res = audit_synthesis_code(sol, tests, entry_point="add", min_asserts=5)
    assert res["passed"] is True
    assert res["assert_count"] == 5
    assert res["reasons"] == []


def test_ast_auditor_blocks_tautology_duplicates_missing_ep_and_dangerous_calls() -> None:
    sol_bad_import = "import os\ndef f(x):\n    os.system('echo hi')\n    return x\n"
    tests_ok = "\n".join(f"assert f({i}) == {i}" for i in range(5))
    r1 = audit_synthesis_code(sol_bad_import, tests_ok, entry_point="f", min_asserts=5)
    assert r1["passed"] is False
    assert any("dangerous" in r for r in r1["reasons"])

    sol_ok = "def f(x):\n    return x\n"
    tests_tautology = "assert True\nassert 1 == 1\nassert f(1) == 1\nassert f(1) == 1\nassert f(2) == 2\n"
    r2 = audit_synthesis_code(sol_ok, tests_tautology, entry_point="f", min_asserts=5)
    assert r2["passed"] is False
    assert r2["assert_count"] == 2

    sol_open_write = "def f(x):\n    open('a.txt', 'w').write('x')\n    return x\n"
    r3 = audit_synthesis_code(sol_open_write, tests_ok, entry_point="f", min_asserts=5)
    assert r3["passed"] is False
    assert any("open" in r or "dangerous" in r for r in r3["reasons"])

    r4 = audit_synthesis_code("def wrong_name(x): return x", tests_ok, entry_point="f", min_asserts=5)
    assert r4["passed"] is False
    assert any("entry_point" in r for r in r4["reasons"])

    r5 = audit_synthesis_code(sol_ok, "import pytest\n" + tests_ok, entry_point="f", min_asserts=5)
    assert r5["passed"] is False
    assert any("pytest" in r for r in r5["reasons"])
