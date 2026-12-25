"""Tests for MinHash + LSH near-duplicate detector."""

from src.core.deduplicator import MinHashDeduplicator


def test_minhash_detects_exact_and_near_duplicates():
    dedup = MinHashDeduplicator(threshold=0.75)

    doc1 = "Transformer 的核心机制是自注意力（Self-Attention），通过计算 Query 与 Key 的缩放点积得到权重分布。"
    doc2 = "Transformer 的核心机制是自注意力（Self-Attention），通过计算 Query 和 Key 的缩放点积获得权重分布。"
    doc3 = "归并排序是一种基于分治思想的稳定排序算法，时间复杂度恒为 O(n log n)，空间复杂度为 O(n)。"

    assert dedup.is_duplicate_and_add(doc1)[0] is False
    is_dup_exact, sim_exact = dedup.is_duplicate_and_add(doc1)
    assert is_dup_exact is True and sim_exact == 1.0

    is_dup2, sim2 = dedup.is_duplicate_and_add(doc2)
    assert is_dup2 is True and sim2 >= 0.75

    assert dedup.is_duplicate_and_add(doc3)[0] is False
    assert len(dedup) == 2
