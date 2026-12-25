"""Tests for MinHash LSH deduplicator and pure-Python BM25 local context retriever."""

from pathlib import Path

from src.core.deduplicator import MinHashDeduplicator
from src.core.local_context import LocalContextRetriever


def test_minhash_detects_exact_and_near_duplicates():
    dedup = MinHashDeduplicator(threshold=0.75)

    doc1 = "Transformer 的核心机制是自注意力（Self-Attention），通过计算 Query 与 Key 的缩放点积得到权重分布。"
    doc2 = "Transformer 的核心机制是自注意力（Self-Attention），通过计算 Query 和 Key 的缩放点积获得权重分布。"
    doc3 = "归并排序是一种基于分治思想的稳定排序算法，时间复杂度恒为 O(n log n)，空间复杂度为 O(n)。"

    is_dup1, _ = dedup.is_duplicate_and_add(doc1)
    assert is_dup1 is False

    # Exact duplicate
    is_dup_exact, sim_exact = dedup.is_duplicate_and_add(doc1)
    assert is_dup_exact is True
    assert sim_exact == 1.0

    # Near duplicate
    is_dup2, sim2 = dedup.is_duplicate_and_add(doc2)
    assert is_dup2 is True
    assert sim2 >= 0.75

    # Distinct document
    is_dup3, _ = dedup.is_duplicate_and_add(doc3)
    assert is_dup3 is False
    assert len(dedup) == 2


def test_local_bm25_retriever(tmp_path: Path):
    (tmp_path / "ml.md").write_text(
        "LoRA（Low-Rank Adaptation）通过冻结预训练权重并注入低秩矩阵 A 和 B 来显著降低微调显存占用。",
        encoding="utf-8",
    )
    (tmp_path / "sys.md").write_text(
        "B+ 树在数据库索引中广泛使用，所有数据记录均存储在叶子节点并通过双向链表相连以支持范围查询。",
        encoding="utf-8",
    )

    retriever = LocalContextRetriever.from_path(tmp_path)
    hits = retriever.retrieve("LoRA 低秩微调显存", top_k=1)
    assert len(hits) == 1
    assert hits[0][0] == "ml.md"
    assert "LoRA" in hits[0][1]
