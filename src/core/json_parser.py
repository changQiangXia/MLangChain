"""Safe, deterministic JSON extraction and parsing for LLM responses.

Strictly avoids `eval()` or dynamic code execution.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional


_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_INVALID_ESCAPE_RE = re.compile(r'\\(?!["\\/bfnrt]|u[0-9a-fA-F]{4})')


def _extract_balanced_json(text: str) -> Optional[str]:
    """Extract the first balanced JSON object `{...}` or standalone JSON array `[...]`."""
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        search_from = 0
        while True:
            start = text.find(open_ch, search_from)
            if start == -1:
                break
            # Avoid mistaking indexing expressions like `bases[0]` for a JSON array
            if open_ch == "[" and start > 0 and (text[start - 1].isalnum() or text[start - 1] in "_)]}"):
                search_from = start + 1
                continue
            depth = 0
            in_string = False
            escape = False
            for idx in range(start, len(text)):
                ch = text[idx]
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_string:
                    escape = True
                    continue
                if ch == '"':
                    in_string = not in_string
                    continue
                if in_string:
                    continue
                if ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        return text[start : idx + 1]
            break
    return None


def _escape_raw_newlines_in_strings(text: str) -> str:
    """Escape raw newline/tab characters that appear inside JSON string literals."""
    out: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if escape:
            out.append(ch)
            escape = False
            continue
        if ch == "\\" and in_string:
            out.append(ch)
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string:
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
        out.append(ch)
    return "".join(out)


def _clean_candidate(text: str) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
    cleaned = _escape_raw_newlines_in_strings(cleaned)
    cleaned = _INVALID_ESCAPE_RE.sub(r"\\\\", cleaned)
    cleaned = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    return cleaned


def safe_json_loads(raw: Any, default: Any = None) -> Any:
    """Safely parse JSON from raw LLM output with deterministic fallbacks.

    Never executes `eval()` or `exec()`.
    """
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw

    text = str(raw).strip()
    if not text:
        return default

    candidates: list[str] = [text]

    for match in _FENCE_RE.finditer(text):
        block = match.group(1).strip()
        if block:
            candidates.append(block)

    balanced = _extract_balanced_json(text)
    if balanced:
        candidates.append(balanced)

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        try:
            return json.loads(_clean_candidate(cand))
        except json.JSONDecodeError:
            pass

    return default
