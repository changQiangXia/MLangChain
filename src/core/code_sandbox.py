"""Lean defense-in-depth Python code execution sandbox and black-box API stub extractor.

Provides:
1. AST static safety policy (blocks dangerous imports, calls, and dunder escape chains)
2. Black-box public interface stub extraction (prevents test-to-candidate leakage)
3. Isolated subprocess with scrubbed env, TempDir cleanup, and POSIX RLIMIT caps
4. Per-case multi-tier test runner (`functional`, `edge`, `oracle`) + failure taxonomy
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import List, Literal, Optional, Sequence, Tuple
from pydantic import BaseModel, Field

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None  # type: ignore[assignment]

BLOCKED_MODULES = frozenset(
    {
        "os", "sys", "subprocess", "shutil", "pathlib", "socket", "ssl", "http",
        "urllib", "requests", "httpx", "ctypes", "importlib", "builtins", "pickle",
        "marshal", "multiprocessing", "threading", "concurrent", "signal", "pty",
        "fcntl", "resource", "tempfile", "glob", "webbrowser", "inspect", "gc",
    }
)
BLOCKED_CALLS = frozenset(
    {
        "eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
        "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
        "memoryview", "exit", "quit",
    }
)
BLOCKED_ATTRS = frozenset(
    {
        "__subclasses__", "__globals__", "__builtins__", "__class__", "__bases__",
        "__base__", "__mro__", "__code__", "__closure__", "__dict__", "__loader__",
    }
)
_INTERFACE_TYPEERROR_HINTS = (
    "has no len", "unexpected keyword argument", "positional argument",
    "missing ", "not callable",
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_REPORT_MARKER = "___MLC_SUITE_REPORT___:"

TestTier = Literal["functional", "edge", "oracle"]
FailureKind = Literal["logic_fail", "interface_mismatch"]


def _classify_failure(error: Optional[str]) -> Optional[FailureKind]:
    if not error:
        return None
    if error.startswith(("AttributeError:", "NameError:")):
        return "interface_mismatch"
    if error.startswith("TypeError:") and any(h in error for h in _INTERFACE_TYPEERROR_HINTS):
        return "interface_mismatch"
    return "logic_fail"


class CodeTestCase(BaseModel):
    name: str
    tier: TestTier = "functional"
    code: str


class CodeTestCaseResult(BaseModel):
    name: str
    tier: TestTier = "functional"
    passed: bool = False
    error: Optional[str] = None
    failure_kind: Optional[FailureKind] = None


class CodeValidationResult(BaseModel):
    syntax_valid: bool = False
    safety_passed: bool = False
    can_execute: bool = False
    tests_executed: bool = False
    tests_passed: bool = False
    tests_total: int = 0
    tests_passed_count: int = 0
    case_results: List[CodeTestCaseResult] = Field(default_factory=list)
    stdout: str = ""
    error: Optional[str] = None
    safety_violations: List[str] = Field(default_factory=list)

    @property
    def test_pass_rate(self) -> float:
        if self.tests_total <= 0:
            return 1.0 if (self.syntax_valid and self.safety_passed and self.can_execute) else 0.0
        return self.tests_passed_count / self.tests_total

    @property
    def logic_failed_cases(self) -> List[CodeTestCaseResult]:
        return [c for c in self.case_results if not c.passed and c.failure_kind == "logic_fail"]

    @property
    def interface_failed_cases(self) -> List[CodeTestCaseResult]:
        return [c for c in self.case_results if not c.passed and c.failure_kind == "interface_mismatch"]

    @property
    def has_genuine_failure(self) -> bool:
        return (not self.syntax_valid) or (not self.safety_passed) or (not self.can_execute) or bool(self.logic_failed_cases)

    @property
    def passed(self) -> bool:
        base = self.syntax_valid and self.safety_passed and self.can_execute
        return (base and self.tests_passed) if self.tests_executed else base


def extract_python_code(text: str) -> Optional[str]:
    """Extract the main Python code block from markdown text."""
    if not text:
        return None
    for pattern in (_PY_BLOCK_RE, _ANY_BLOCK_RE):
        blocks = [m.group(1).strip() for m in pattern.finditer(text) if m.group(1).strip()]
        if blocks:
            return max(blocks, key=len)
    stripped = text.strip()
    return stripped if re.search(r"^\s*(def |class |import |from )", stripped, re.MULTILINE) else None


def extract_interface_stub(code: str) -> str:
    """Extract an implementation-free public API stub (black-box contract & canonical key)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    lines: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = ", ".join(a.arg for a in node.args.args)
            lines.append(f"def {node.name}({args}): ...")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            lines.append(f"class {node.name}:")
            methods = [
                n for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not n.name.startswith("_") or n.name == "__init__")
            ]
            for m in methods:
                args = ", ".join(a.arg for a in m.args.args)
                lines.append(f"    def {m.name}({args}): ...")
            if not methods:
                lines.append("    ...")
    return "\n".join(lines)


def check_ast_safety(code: str) -> Tuple[bool, List[str], Optional[ast.AST]]:
    """Parse code into AST and enforce static safety policy."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"语法错误 (line {exc.lineno}): {exc.msg}"], None

    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in BLOCKED_MODULES:
                    violations.append(f"禁止导入模块: {a.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in BLOCKED_MODULES:
                violations.append(f"禁止导入模块: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                violations.append(f"禁止调用危险函数: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_CALLS:
                violations.append(f"禁止调用危险属性方法: .{node.func.attr}()")
        elif isinstance(node, ast.Attribute) and node.attr in BLOCKED_ATTRS:
            violations.append(f"禁止访问受限属性: .{node.attr}")
        elif isinstance(node, ast.Name) and node.id in {"__builtins__", "__import__", "__loader__"}:
            violations.append(f"禁止访问受限标识符: {node.id}")
    return len(violations) == 0, violations, tree


class CodeSandbox:
    """Isolated Python subprocess sandbox supporting standalone or multi-tier suite execution."""

    def __init__(self, timeout: float = 5.0, memory_mb: int = 256):
        self.timeout = timeout
        self.memory_mb = memory_mb

    def _build_preexec(self):
        if resource is None:  # pragma: no cover
            return None
        cpu_limit = max(1, int(self.timeout) + 1)
        mem_bytes = self.memory_mb * 1024 * 1024

        def _limits() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass

        return _limits

    def validate(
        self,
        code: str,
        cases: Optional[Sequence[CodeTestCase]] = None,
    ) -> CodeValidationResult:
        """Validate syntax, AST safety, runtime execution, and optional multi-tier test cases."""
        res = CodeValidationResult()
        safe, violations, tree = check_ast_safety(code)
        if tree is None:
            res.error = violations[0] if violations else "语法解析失败"
            return res
        res.syntax_valid = True
        if not safe:
            res.safety_violations = violations
            res.error = "; ".join(violations)
            return res
        res.safety_passed = True

        valid_cases = [
            tc for tc in (cases or [])
            if tc.code.strip() and check_ast_safety(tc.code)[0]
        ]

        if valid_cases:
            parts = [code, "\nimport json as __mlc_json", "__mlc_results = []"]
            for idx, tc in enumerate(valid_cases):
                body = textwrap.indent(tc.code.strip(), "    ")
                parts.append(f"def __mlc_case_{idx}():\n{body}")
                parts.append(
                    f"try:\n    __mlc_case_{idx}()\n"
                    f"    __mlc_results.append({{'name': {tc.name!r}, 'tier': {tc.tier!r}, 'passed': True, 'error': None}})\n"
                    f"except Exception as __e:\n"
                    f"    __mlc_results.append({{'name': {tc.name!r}, 'tier': {tc.tier!r}, 'passed': False, 'error': f'{{type(__e).__name__}}: {{__e}}'}})"
                )
            parts.append(f"print({_REPORT_MARKER!r} + __mlc_json.dumps(__mlc_results, ensure_ascii=False))")
            script = "\n\n".join(parts) + "\n"
            res.tests_executed = True
            res.tests_total = len(valid_cases)
        else:
            script = code

        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        with tempfile.TemporaryDirectory(prefix="mlc_sandbox_") as tmpdir:
            script_path = os.path.join(tmpdir, "solution.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script)
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", script_path],
                    cwd=tmpdir,
                    env=clean_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout,
                    preexec_fn=self._build_preexec(),
                )
            except subprocess.TimeoutExpired:
                res.error = f"执行超时（超过 {self.timeout:g} 秒）"
                return res
            except Exception as exc:
                res.error = f"沙箱启动失败: {exc}"
                return res

        if not valid_cases:
            res.stdout = (proc.stdout or "")[:800]
            if proc.returncode == 0:
                res.can_execute = True
            else:
                res.error = (proc.stderr or "").strip()[-500:] or f"非零退出码: {proc.returncode}"
            return res

        payload = None
        stdout_lines: List[str] = []
        for ln in (proc.stdout or "").splitlines():
            if ln.startswith(_REPORT_MARKER):
                payload = ln[len(_REPORT_MARKER) :].strip()
            else:
                stdout_lines.append(ln)
        res.stdout = "\n".join(stdout_lines)[:800]

        if proc.returncode != 0 or payload is None:
            res.error = (proc.stderr or "").strip()[-500:] or f"非零退出码: {proc.returncode}"
            return res

        res.can_execute = True
        try:
            parsed = json.loads(payload)
            results: List[CodeTestCaseResult] = []
            for item in parsed:
                cr = CodeTestCaseResult.model_validate(item)
                if not cr.passed:
                    cr.failure_kind = _classify_failure(cr.error)
                results.append(cr)
        except Exception as exc:
            res.error = f"测试报告解析失败: {exc}"
            return res

        res.case_results = results
        res.tests_total = len(results)
        res.tests_passed_count = sum(1 for c in results if c.passed)
        res.tests_passed = res.tests_total > 0 and res.tests_passed_count == res.tests_total
        if not res.tests_passed:
            res.error = " | ".join(f"[{c.tier}] {c.name}: {c.error}" for c in results if not c.passed)[:500]
        return res
