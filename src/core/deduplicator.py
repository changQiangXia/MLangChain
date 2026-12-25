"""Fast MinHash + LSH near-duplicate detector for Chinese/English/Code datasets.

Replaces O(N^2) SequenceMatcher scans with:
1. Exact normalized SHA-1 check
2. Character n-gram shingling (language-agnostic, works for CJK + English + code)
3. MinHash signature + Locality-Sensitive Hashing (LSH) bucket lookup
4. Exact Jaccard verification on candidate collisions
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Dict, List, Set, Tuple


_WS_RE = re.compile(r"\s+")
# Large Mersenne prime 2^61 - 1 for fast universal hashing
_MERSENNE_PRIME = (1 << 61) - 1


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _shingle(text: str, k: int = 5) -> Set[str]:
    norm = _normalize_text(text)
    if not norm:
        return set()
    if len(norm) <= k:
        return {norm}
    return {norm[i : i + k] for i in range(len(norm) - k + 1)}


def _hash_shingle(s: str) -> int:
    digest = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _MERSENNE_PRIME


class MinHashDeduplicator:
    """Incremental near-duplicate filter using MinHash + LSH."""

    def __init__(
        self,
        threshold: float = 0.80,
        *,
        shingle_size: int = 3,
        num_perm: int = 64,
        bands: int = 16,
    ):
        if num_perm % bands != 0:
            raise ValueError("num_perm 必须能被 bands 整除")
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands

        # Deterministic universal hash coefficients (a*x + b) mod p
        self._coeffs: List[Tuple[int, int]] = []
        for i in range(num_perm):
            seed_a = hashlib.sha256(f"mlc_a_{i}".encode()).digest()
            seed_b = hashlib.sha256(f"mlc_b_{i}".encode()).digest()
            a = (int.from_bytes(seed_a[:8], "big") % (_MERSENNE_PRIME - 1)) + 1
            b = int.from_bytes(seed_b[:8], "big") % _MERSENNE_PRIME
            self._coeffs.append((a, b))

        self._exact_hashes: Set[str] = set()
        self._shingle_sets: List[Set[str]] = []
        self._buckets: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)

    def _signature(self, shingles: Set[str]) -> List[int]:
        if not shingles:
            return [0] * self.num_perm
        hashed = [_hash_shingle(s) for s in shingles]
        sig: List[int] = []
        for a, b in self._coeffs:
            min_h = min(((a * h + b) % _MERSENNE_PRIME) for h in hashed)
            sig.append(min_h)
        return sig

    @staticmethod
    def jaccard(a: Set[str], b: Set[str]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    def is_duplicate_and_add(self, text: str) -> Tuple[bool, float]:
        """Check whether `text` is a near-duplicate of previously added items.

        If unique, adds it to the index and returns `(False, max_similarity)`.
        If duplicate, does NOT add it and returns `(True, max_similarity)`.
        """
        norm = _normalize_text(text)
        if not norm:
            return True, 1.0

        exact = hashlib.sha1(norm.encode("utf-8")).hexdigest()
        if exact in self._exact_hashes:
            return True, 1.0

        shingles = _shingle(norm, k=self.shingle_size)
        sig = self._signature(shingles)

        # Gather LSH candidate indices
        candidate_ids: Set[int] = set()
        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            key = (band_idx, tuple(sig[start : start + self.rows_per_band]))
            if key in self._buckets:
                candidate_ids.update(self._buckets[key])

        max_sim = 0.0
        for cid in candidate_ids:
            sim = self.jaccard(shingles, self._shingle_sets[cid])
            if sim > max_sim:
                max_sim = sim
            if sim >= self.threshold:
                return True, round(sim, 4)

        # Register as unique
        doc_id = len(self._shingle_sets)
        self._exact_hashes.add(exact)
        self._shingle_sets.append(shingles)
        for band_idx in range(self.bands):
            start = band_idx * self.rows_per_band
            key = (band_idx, tuple(sig[start : start + self.rows_per_band]))
            self._buckets[key].append(doc_id)

        return False, round(max_sim, 4)

    def __len__(self) -> int:
        return len(self._shingle_sets)
