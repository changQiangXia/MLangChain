"""Tests for safe JSON extraction and parsing (including zero-eval security check)."""

from src.core.json_parser import safe_json_loads


def test_direct_and_fenced_json():
    assert safe_json_loads('{"a": 1, "b": "hello"}') == {"a": 1, "b": "hello"}

    fenced = '这是结果：\n```json\n{"instruction": "Q", "output": "line1\\nline2"}\n```\n完成。'
    parsed = safe_json_loads(fenced)
    assert parsed["output"] == "line1\nline2"


def test_raw_newlines_and_trailing_comma_in_llm_json():
    messy = """{
  "instruction": "解释快速排序",
  "output": "第一行
第二行
第三行",
}"""
    parsed = safe_json_loads(messy)
    assert parsed is not None
    assert "第一行\n第二行\n第三行" == parsed["output"]


def test_invalid_latex_escape_is_repaired():
    raw = r'{"output": "公式为 \sqrt{d_k} 且 \alpha > 0"}'
    parsed = safe_json_loads(raw)
    assert parsed is not None
    assert r"\sqrt{d_k}" in parsed["output"]


def test_never_executes_python_expressions_or_eval():
    triggered = False

    def boom():
        nonlocal triggered
        triggered = True
        return {}

    # Python expression that old eval() fallback could attempt to evaluate
    payload = "().__class__.__bases__[0].__subclasses__()"
    assert safe_json_loads(payload, default=None) is None
    assert not triggered
