"""Zero-cost local knowledge grounding using pure-Python BM25.

Replaces paid external search APIs (e.g., Tavily) when generating domain-grounded
SFT data from local `.txt` / `.md` documentation or notes.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Tuple


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")


def _tokenize(text: str) -> List[str]:
    """Tokenize mixed Chinese/English text using words + CJK character bigrams."""
    tokens: List[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
        else:
            # Unigrams + bigrams give solid recall & precision for Chinese without jieba
            tokens.extend(list(seg))
            if len(seg) >= 2:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


class LocalContextRetriever:
    """Lightweight in-memory BM25 retriever over local text/markdown files."""

    def __init__(self, chunks: List[Tuple[str, str]], k1: float = 1.5, b: float = 0.75):
        """
        Args:
            chunks: List of `(source_name, chunk_text)`.
        """
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = [_tokenize(text) for _, text in chunks]
        self._doc_freqs: List[Dict[str, int]] = []
        self._df: Dict[str, int] = {}

        for toks in self._doc_tokens:
            freq: Dict[str, int] = {}
            for t in toks:
                freq[t] = freq.get(t, 0) + 1
            self._doc_freqs.append(freq)
            for t in freq:
                self._df[t] = self._df.get(t, 0) + 1

        self._avgdl = (
            sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)
            if self._doc_tokens
            else 1.0
        )

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        chunk_size: int = 600,
        overlap: int = 80,
    ) -> "LocalContextRetriever":
        target = Path(path)
        files: List[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(
                p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md"}
            )

        chunks: List[Tuple[str, str]] = []
        step = max(1, chunk_size - overlap)
        for fp in files:
            text = fp.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
            for start in range(0, len(text), step):
                piece = text[start : start + chunk_size].strip()
                if piece:
                    chunks.append((fp.name, piece))
        return cls(chunks)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, str, float]]:
        if not self.chunks:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        n_docs = len(self.chunks)
        scored: List[Tuple[int, float]] = []

        for idx, freq in enumerate(self._doc_freqs):
            dl = len(self._doc_tokens[idx]) or 1
            score = 0.0
            for qt in q_tokens:
                tf = freq.get(qt, 0)
                if tf == 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0:
                scored.append((idx, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i][0], self.chunks[i][1], round(s, 4)) for i, s in scored[:top_k]]

    def format_context(self, query: str, top_k: int = 3) -> str:
        hits = self.retrieve(query, top_k=top_k)
        if not hits:
            return ""
        parts = [f"[{idx}] ({src})\n{text}" for idx, (src, text, _) in enumerate(hits, 1)]
        return "\n\n".join(parts)
