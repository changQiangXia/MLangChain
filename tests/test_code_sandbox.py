"""Tests for AST + isolated subprocess CodeSandbox."""

import os

from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    extract_api_signature,
    extract_interface_stub,
    extract_python_code,
)


def test_extract_python_code_picks_main_block():
    md = "简介\n```python\nx = 1\n```\n完整实现：\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    code = extract_python_code(md)
    assert code is not None
    assert "def add" in code


def test_valid_code_and_passing_unit_tests():
    sandbox = CodeSandbox(timeout=3.0)
    code = """
def fib(n: int) -> int:
    if n < 0:
        raise ValueError("n must be >= 0")
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""
    tests = """
assert fib(0) == 0
assert fib(1) == 1
assert fib(10) == 55
"""
    res = sandbox.validate(code, test_code=tests)
    assert res.syntax_valid is True
    assert res.safety_passed is True
    assert res.can_execute is True
    assert res.tests_executed is True
    assert res.tests_passed is True
    assert res.passed is True
    assert res.function_count == 1


def test_unit_test_assertion_failure_detected():
    sandbox = CodeSandbox(timeout=3.0)
    code = "def add(a, b):\n    return a - b  # buggy\n"
    tests = "assert add(2, 3) == 5\n"
    res = sandbox.validate(code, test_code=tests)
    assert res.syntax_valid is True
    assert res.safety_passed is True
    assert res.can_execute is True
    assert res.tests_executed is True
    assert res.tests_passed is False
    assert res.passed is False
    assert res.error and "AssertionError" in res.error


def test_dangerous_imports_and_dunder_escape_blocked():
    sandbox = CodeSandbox(timeout=3.0)

    r1 = sandbox.validate("import os\nos.system('echo pwned')")
    assert r1.safety_passed is False
    assert r1.passed is False

    r2 = sandbox.validate("x = ().__class__.__bases__[0].__subclasses__()")
    assert r2.safety_passed is False
    assert r2.passed is False

    r3 = sandbox.validate("open('/etc/passwd').read()")
    assert r3.safety_passed is False
    assert r3.passed is False


def test_timeout_enforced_cleanly():
    sandbox = CodeSandbox(timeout=1.0)
    res = sandbox.validate("while True:\n    pass\n")
    assert res.syntax_valid is True
    assert res.safety_passed is True
    assert res.can_execute is False
    assert res.error and "超时" in res.error


def test_sandbox_scrubs_host_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-do-not-leak")
    # Even if someone tries printing safe code without os, verify os is blocked
    sandbox = CodeSandbox(timeout=2.0)
    res = sandbox.validate("import os\nprint(os.environ.get('DEEPSEEK_API_KEY'))")
    assert res.safety_passed is False
    assert "sk-secret" not in res.stdout
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-secret-do-not-leak"


def test_validate_suite_reports_partial_pass_rate_across_tiers():
    sandbox = CodeSandbox(timeout=3.0)
    # Buggy merge_sort_count: fails empty input and wrong on duplicate pairs
    code = """
def count_inversions(nums):
    if not nums:
        raise IndexError("empty not handled")
    # Intentionally buggy: misses equal vs greater edge case
    cnt = 0
    for i in range(len(nums)):
        for j in range(i + 1, len(nums)):
            if nums[i] >= nums[j]:
                cnt += 1
    return cnt
"""
    cases = [
        CodeTestCase(name="basic_distinct", tier="functional", code="assert count_inversions([3, 1, 2]) == 2"),
        CodeTestCase(name="empty_list", tier="edge", code="assert count_inversions([]) == 0"),
        CodeTestCase(
            name="oracle_duplicates",
            tier="oracle",
            code=(
                "import random\n"
                "rng = random.Random(42)\n"
                "for _ in range(5):\n"
                "    arr = [rng.randint(0, 3) for _ in range(8)]\n"
                "    expected = sum(1 for i in range(len(arr)) for j in range(i+1, len(arr)) if arr[i] > arr[j])\n"
                "    assert count_inversions(arr) == expected\n"
            ),
        ),
    ]
    res = sandbox.validate_suite(code, cases)
    assert res.syntax_valid is True
    assert res.safety_passed is True
    assert res.can_execute is True
    assert res.tests_executed is True
    assert res.tests_total == 3
    assert res.tests_passed_count == 1
    assert res.tests_passed is False
    assert abs(res.test_pass_rate - (1 / 3)) < 1e-6
    failed_tiers = {c.tier for c in res.failed_cases}
    assert failed_tiers == {"edge", "oracle"}


def test_extract_api_signature_summarizes_public_symbols():
    code = """
class _Helper:
    pass

class LRUCache:
    def __init__(self, cap): ...
    def get(self, k): ...
    def put(self, k, v): ...
    def _remove(self): ...

def solve(nums, k): ...
"""
    sig = extract_api_signature(code)
    assert "class LRUCache[__init__,get,put]" in sig
    assert "def solve(nums, k)" in sig
    assert "_Helper" not in sig
    assert "_remove" not in sig


def test_interface_stub_strips_internals_and_classifies_interface_mismatch():
    code = """
class LFUCache:
    def __init__(self, capacity: int) -> None:
        self._secret_map = {}
    def get(self, key: int) -> int:
        return -1
    def put(self, key: int, value: int) -> None:
        pass
    def __len__(self) -> int:
        return len(self._secret_map)
"""
    stub = extract_interface_stub(code)
    assert "class LFUCache:" in stub
    assert "def __init__(self, capacity): ..." in stub
    assert "def get(self, key): ..." in stub
    assert "def put(self, key, value): ..." in stub
    # Implementation body, private attrs, and optional __len__ MUST NOT leak!
    assert "_secret_map" not in stub
    assert "__len__" not in stub

    # Now verify sandbox classifies missing len() as interface_mismatch, NOT logic_fail
    code_no_len = """
class LFUCache:
    def __init__(self, capacity: int) -> None:
        pass
    def get(self, key: int) -> int:
        return -1
    def put(self, key: int, value: int) -> None:
        pass
"""
    cases = [
        CodeTestCase(name="bad_len_test", tier="edge", code="c = LFUCache(2); assert len(c) == 0"),
        CodeTestCase(name="real_logic_fail", tier="functional", code="c = LFUCache(2); c.put(1, 1); assert c.get(1) == 1"),
    ]
    res = CodeSandbox(timeout=3.0).validate_suite(code_no_len, cases)
    assert len(res.interface_failed_cases) == 1
    assert res.interface_failed_cases[0].name == "bad_len_test"
    assert len(res.logic_failed_cases) == 1
    assert res.logic_failed_cases[0].name == "real_logic_fail"
