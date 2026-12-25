"""Tests for AST + isolated subprocess CodeSandbox."""

import os

from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    extract_interface_stub,
    extract_python_code,
)


def test_extract_python_code_picks_main_block():
    md = "简介\n```python\nx = 1\n```\n完整实现：\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    code = extract_python_code(md)
    assert code is not None and "def add" in code


def test_valid_code_and_passing_unit_tests():
    sandbox = CodeSandbox(timeout=3.0)
    code = """
def fib(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a
"""
    cases = [CodeTestCase(name="fib_basic", tier="functional", code="assert fib(0)==0 and fib(10)==55")]
    res = sandbox.validate(code, cases)
    assert res.passed is True
    assert res.tests_passed_count == 1


def test_unit_test_assertion_failure_detected():
    sandbox = CodeSandbox(timeout=3.0)
    res = sandbox.validate(
        "def add(a, b):\n    return a - b\n",
        [CodeTestCase(name="basic", tier="functional", code="assert add(2, 3) == 5")],
    )
    assert res.can_execute is True and res.tests_passed is False
    assert res.error and "AssertionError" in res.error


def test_dangerous_imports_exit_and_dunder_escape_blocked():
    sandbox = CodeSandbox(timeout=3.0)
    assert sandbox.validate("import os\nos.system('echo pwned')").safety_passed is False
    assert sandbox.validate("x = ().__class__.__bases__[0].__subclasses__()").safety_passed is False
    assert sandbox.validate("open('/etc/passwd').read()").safety_passed is False
    assert sandbox.validate("exit(0)").safety_passed is False


def test_timeout_and_memory_cap_enforced():
    sandbox = CodeSandbox(timeout=1.0, memory_mb=256)
    r_to = sandbox.validate("while True:\n    pass\n")
    assert r_to.can_execute is False and r_to.error and "超时" in r_to.error
    r_mem = sandbox.validate("x = bytearray(512 * 1024 * 1024)")
    assert r_mem.can_execute is False


def test_sandbox_scrubs_host_api_key(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-secret-do-not-leak")
    res = CodeSandbox(timeout=2.0).validate("import os\nprint(os.environ.get('DEEPSEEK_API_KEY'))")
    assert res.safety_passed is False and "sk-secret" not in res.stdout
    assert os.environ["DEEPSEEK_API_KEY"] == "sk-secret-do-not-leak"


def test_validate_reports_partial_pass_rate_across_tiers():
    sandbox = CodeSandbox(timeout=3.0)
    code = """
def count_inversions(nums):
    if not nums:
        raise IndexError("empty")
    return sum(1 for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] >= nums[j])
"""
    cases = [
        CodeTestCase(name="basic", tier="functional", code="assert count_inversions([3, 1, 2]) == 2"),
        CodeTestCase(name="empty", tier="edge", code="assert count_inversions([]) == 0"),
        CodeTestCase(
            name="oracle",
            tier="oracle",
            code=(
                "import random\nrng = random.Random(42)\n"
                "for _ in range(5):\n"
                "    a = [rng.randint(0, 3) for _ in range(8)]\n"
                "    exp = sum(1 for i in range(len(a)) for j in range(i+1, len(a)) if a[i] > a[j])\n"
                "    assert count_inversions(a) == exp\n"
            ),
        ),
    ]
    res = sandbox.validate(code, cases)
    assert res.tests_total == 3 and res.tests_passed_count == 1
    assert {c.tier for c in res.logic_failed_cases} == {"edge", "oracle"}


def test_interface_stub_strips_internals_and_classifies_interface_mismatch():
    code = """
class LFUCache:
    def __init__(self, capacity: int) -> None:
        self._secret = {}
    def get(self, key: int) -> int:
        return -1
    def put(self, key: int, value: int) -> None:
        pass
    def __len__(self) -> int:
        return len(self._secret)
"""
    stub = extract_interface_stub(code)
    assert "class LFUCache:" in stub and "def get(self, key): ..." in stub
    assert "_secret" not in stub and "__len__" not in stub

    no_len = "class LFUCache:\n    def __init__(self, cap): pass\n    def get(self, k): return -1\n    def put(self, k, v): pass\n"
    res = CodeSandbox(timeout=3.0).validate(
        no_len,
        [
            CodeTestCase(name="bad_len", tier="edge", code="assert len(LFUCache(2)) == 0"),
            CodeTestCase(name="real_bug", tier="functional", code="c = LFUCache(2); c.put(1,1); assert c.get(1)==1"),
        ],
    )
    assert [c.name for c in res.interface_failed_cases] == ["bad_len"]
    assert [c.name for c in res.logic_failed_cases] == ["real_bug"]
