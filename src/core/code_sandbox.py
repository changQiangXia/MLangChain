"""Defense-in-depth Python code execution sandbox and multi-tier test runner.

Combines:
1. AST-based static safety policy (blocks dangerous imports, calls, and dunder escapes)
2. Isolated subprocess inside a guaranteed-cleaned TemporaryDirectory
3. Scrubbed environment variables (never leaks API keys to executed code)
4. POSIX resource limits (CPU time, virtual memory, file writes = 0, open files)
5. Per-case multi-tier test execution (`functional`, `edge`, `oracle`) with exact pass rate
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
except ImportError:  # pragma: no cover - Windows fallback
    resource = None  # type: ignore[assignment]


BLOCKED_MODULES = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "shutil",
        "pathlib",
        "socket",
        "ssl",
        "http",
        "urllib",
        "requests",
        "httpx",
        "ftplib",
        "smtplib",
        "ctypes",
        "importlib",
        "builtins",
        "pickle",
        "marshal",
        "shelve",
        "multiprocessing",
        "threading",
        "concurrent",
        "signal",
        "pty",
        "fcntl",
        "resource",
        "tempfile",
        "glob",
        "webbrowser",
        "inspect",
        "gc",
        "code",
        "pdb",
    }
)

BLOCKED_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "dir",
        "getattr",
        "setattr",
        "delattr",
        "memoryview",
        "exit",
        "quit",
    }
)

BLOCKED_ATTRS = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__class__",
        "__bases__",
        "__base__",
        "__mro__",
        "__code__",
        "__closure__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
    }
)

_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_BLOCK_RE = re.compile(r"```\s*\n(.*?)```", re.DOTALL)
_REPORT_MARKER = "___MLC_SUITE_REPORT___:"

TestTier = Literal["functional", "edge", "oracle"]
FailureKind = Literal["logic_fail", "interface_mismatch"]

_INTERFACE_TYPEERROR_HINTS = (
    "has no len",
    "unexpected keyword argument",
    "positional argument",
    "missing ",
    "not callable",
)


def _classify_failure(error: Optional[str]) -> Optional[FailureKind]:
    if not error:
        return None
    if error.startswith(("AttributeError:", "NameError:")):
        return "interface_mismatch"
    if error.startswith("TypeError:") and any(h in error for h in _INTERFACE_TYPEERROR_HINTS):
        return "interface_mismatch"
    return "logic_fail"


class CodeTestCase(BaseModel):
    """One self-contained verification case (functional, edge, or differential oracle)."""

    name: str
    tier: TestTier = "functional"
    code: str


class CodeTestCaseResult(BaseModel):
    """Execution outcome of a single CodeTestCase."""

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
    function_count: int = 0
    class_count: int = 0
    line_count: int = 0

    @property
    def test_pass_rate(self) -> float:
        if self.tests_total <= 0:
            return 1.0 if (self.syntax_valid and self.safety_passed and self.can_execute) else 0.0
        return self.tests_passed_count / self.tests_total

    @property
    def failed_cases(self) -> List[CodeTestCaseResult]:
        return [c for c in self.case_results if not c.passed]

    @property
    def logic_failed_cases(self) -> List[CodeTestCaseResult]:
        return [c for c in self.case_results if not c.passed and c.failure_kind == "logic_fail"]

    @property
    def interface_failed_cases(self) -> List[CodeTestCaseResult]:
        return [
            c for c in self.case_results if not c.passed and c.failure_kind == "interface_mismatch"
        ]

    @property
    def has_genuine_failure(self) -> bool:
        """True if code failed syntax/safety/execution or at least one logic test (not mere API mismatch)."""
        if not self.syntax_valid or not self.safety_passed or not self.can_execute:
            return True
        return len(self.logic_failed_cases) > 0

    @property
    def passed(self) -> bool:
        if self.tests_executed:
            return self.syntax_valid and self.safety_passed and self.can_execute and self.tests_passed
        return self.syntax_valid and self.safety_passed and self.can_execute


def extract_python_code(text: str) -> Optional[str]:
    """Extract Python code blocks from markdown text (preferring the main implementation)."""
    if not text:
        return None
    py_blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if py_blocks:
        return max(py_blocks, key=len)

    any_blocks = [m.group(1).strip() for m in _ANY_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if any_blocks:
        return max(any_blocks, key=len)

    stripped = text.strip()
    if re.search(r"^\s*(def |class |import |from )", stripped, re.MULTILINE):
        return stripped
    return None


def extract_api_signature(code: str) -> str:
    """Return a compact, canonical summary of top-level public functions & classes via AST."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    items: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args]
            items.append(f"def {node.name}({', '.join(args)})")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            methods = [
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and (not n.name.startswith("_") or n.name == "__init__")
            ]
            items.append(f"class {node.name}[{','.join(methods)}]")
    return "; ".join(items)


def extract_interface_stub(code: str) -> str:
    """Extract an implementation-free public API stub (black-box contract only).

    Strips all function bodies, private helpers, private attributes, and optional dunders
    like `__len__` / `__contains__` so generated tests cannot overfit to one candidate's internals.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""

    lines: List[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.args]
            lines.append(f"def {node.name}({', '.join(args)}): ...")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            lines.append(f"class {node.name}:")
            added_method = False
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not sub.name.startswith("_") or sub.name == "__init__"
                ):
                    args = [a.arg for a in sub.args.args]
                    lines.append(f"    def {sub.name}({', '.join(args)}): ...")
                    added_method = True
            if not added_method:
                lines.append("    ...")
    return "\n".join(lines)


def check_ast_safety(code: str) -> Tuple[bool, List[str], Optional[ast.AST]]:
    """Parse code into AST and enforce static safety rules."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, [f"语法错误 (line {exc.lineno}): {exc.msg}"], None

    violations: List[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_MODULES:
                    violations.append(f"禁止导入模块: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BLOCKED_MODULES:
                    violations.append(f"禁止导入模块: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                violations.append(f"禁止调用危险函数: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_CALLS:
                violations.append(f"禁止调用危险属性方法: .{node.func.attr}()")
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRS:
                violations.append(f"禁止访问受限属性: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__import__", "__loader__"}:
                violations.append(f"禁止访问受限标识符: {node.id}")

    return len(violations) == 0, violations, tree


class CodeSandbox:
    """Isolated Python execution sandbox for verifying generated code and multi-tier tests."""

    def __init__(self, timeout: float = 5.0, memory_mb: int = 256):
        self.timeout = timeout
        self.memory_mb = memory_mb

    def _build_preexec(self):
        if resource is None:  # pragma: no cover
            return None
        cpu_limit = max(1, int(self.timeout) + 1)
        mem_bytes = self.memory_mb * 1024 * 1024

        def _apply_limits() -> None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
            try:
                resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            except (ValueError, OSError):
                pass

        return _apply_limits

    def _run_subprocess(self, script_source: str) -> Tuple[Optional[subprocess.CompletedProcess[str]], Optional[str]]:
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        with tempfile.TemporaryDirectory(prefix="mlc_sandbox_") as tmpdir:
            script_path = os.path.join(tmpdir, "solution.py")
            with open(script_path, "w", encoding="utf-8") as f:
                f.write(script_source)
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
                return proc, None
            except subprocess.TimeoutExpired:
                return None, f"执行超时（超过 {self.timeout:g} 秒）"
            except Exception as exc:
                return None, f"沙箱启动失败: {exc}"

    def _preflight(self, code: str) -> Tuple[CodeValidationResult, bool]:
        res = CodeValidationResult()
        safe, violations, tree = check_ast_safety(code)
        if tree is None:
            res.syntax_valid = False
            res.error = violations[0] if violations else "语法解析失败"
            return res, False

        res.syntax_valid = True
        res.line_count = sum(1 for ln in code.splitlines() if ln.strip())
        res.function_count = sum(
            1 for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        res.class_count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))

        if not safe:
            res.safety_passed = False
            res.safety_violations = violations
            res.error = "; ".join(violations)
            return res, False

        res.safety_passed = True
        return res, True

    def validate(self, code: str, test_code: Optional[str] = None) -> CodeValidationResult:
        """Validate syntax, AST safety, runtime execution, and an optional single test block."""
        if test_code and test_code.strip():
            return self.validate_suite(
                code,
                [CodeTestCase(name="unit_tests", tier="functional", code=test_code.strip())],
            )

        res, ok = self._preflight(code)
        if not ok:
            return res

        proc, run_err = self._run_subprocess(code)
        if run_err or proc is None:
            res.can_execute = False
            res.error = run_err
            return res

        res.stdout = (proc.stdout or "")[:800]
        if proc.returncode == 0:
            res.can_execute = True
        else:
            stderr = (proc.stderr or "").strip()
            res.can_execute = False
            res.error = stderr[-500:] if stderr else f"非零退出码: {proc.returncode}"
        return res

    def validate_suite(
        self,
        code: str,
        cases: Sequence[CodeTestCase],
    ) -> CodeValidationResult:
        """Run a multi-tier suite of test cases inside a single isolated sandbox process.

        Each case runs independently so partial pass rates (e.g. 4/6) and exact failing
        tiers (`edge`, `oracle`) are reported cleanly.
        """
        res, ok = self._preflight(code)
        if not ok:
            return res

        # Filter out malformed or unsafe generated test cases before assembling harness
        valid_cases: List[CodeTestCase] = []
        for tc in cases:
            if not tc.code.strip():
                continue
            t_safe, _, t_tree = check_ast_safety(tc.code)
            if t_tree is not None and t_safe:
                valid_cases.append(tc)

        if not valid_cases:
            return self.validate(code, test_code=None)

        # Build isolated harness wrapping each test case in its own function
        harness_parts = [
            code,
            "\n# === MLangChain Sandbox Multi-Case Harness ===",
            "import json as __mlc_json",
            "__mlc_results = []",
        ]
        for idx, tc in enumerate(valid_cases):
            indented_body = textwrap.indent(tc.code.strip(), "    ")
            harness_parts.append(f"def __mlc_case_{idx}():\n{indented_body}")
            harness_parts.append(
                f"try:\n"
                f"    __mlc_case_{idx}()\n"
                f"    __mlc_results.append({{'name': {tc.name!r}, 'tier': {tc.tier!r}, 'passed': True, 'error': None}})\n"
                f"except Exception as __e:\n"
                f"    __mlc_results.append({{'name': {tc.name!r}, 'tier': {tc.tier!r}, 'passed': False, 'error': f'{{type(__e).__name__}}: {{__e}}'}})"
            )
        harness_parts.append(
            f"print({_REPORT_MARKER!r} + __mlc_json.dumps(__mlc_results, ensure_ascii=False))"
        )
        combined_script = "\n\n".join(harness_parts) + "\n"

        res.tests_executed = True
        res.tests_total = len(valid_cases)

        proc, run_err = self._run_subprocess(combined_script)
        if run_err or proc is None:
            res.can_execute = False
            res.tests_passed = False
            res.error = run_err
            return res

        raw_stdout = proc.stdout or ""
        report_payload = None
        clean_stdout_lines: List[str] = []
        for line in raw_stdout.splitlines():
            if line.startswith(_REPORT_MARKER):
                report_payload = line[len(_REPORT_MARKER) :].strip()
            else:
                clean_stdout_lines.append(line)
        res.stdout = "\n".join(clean_stdout_lines)[:800]

        if proc.returncode != 0 or report_payload is None:
            # Solution crashed before reaching test harness
            stderr = (proc.stderr or "").strip()
            res.can_execute = False
            res.tests_passed = False
            res.error = stderr[-500:] if stderr else f"非零退出码: {proc.returncode}"
            return res

        res.can_execute = True
        try:
            parsed_cases = json.loads(report_payload)
            case_results: List[CodeTestCaseResult] = []
            for item in parsed_cases:
                cr = CodeTestCaseResult.model_validate(item)
                if not cr.passed:
                    cr.failure_kind = _classify_failure(cr.error)
                case_results.append(cr)
        except Exception as exc:
            res.tests_passed = False
            res.error = f"测试报告解析失败: {exc}"
            return res

        res.case_results = case_results
        res.tests_total = len(case_results)
        res.tests_passed_count = sum(1 for c in case_results if c.passed)
        res.tests_passed = res.tests_total > 0 and res.tests_passed_count == res.tests_total

        if not res.tests_passed:
            failed_msgs = [
                f"[{c.tier}] {c.name}: {c.error}" for c in case_results if not c.passed
            ]
            res.error = " | ".join(failed_msgs)[:500]

        return res
