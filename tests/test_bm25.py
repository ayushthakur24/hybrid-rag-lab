"""Unit tests for Step 2 (BM25 sparse keyword search)."""

from __future__ import annotations

import pytest

from hybrid_rag.bm25 import BM25Index, tokenize
from hybrid_rag.chunking import Chunk


def _make_chunks() -> list[Chunk]:
    return [
        Chunk(
            chunk_id="c0",
            source="doc.md",
            heading="Error Codes",
            text="Code ERR-4092 means TLS certificate mismatch in payment proxy.",
            start_char=0,
            end_char=63,
        ),
        Chunk(
            chunk_id="c1",
            source="doc.md",
            heading="Rollbacks",
            text="Automated rollback restores the previous immutable container tag.",
            start_char=64,
            end_char=129,
        ),
        Chunk(
            chunk_id="c2",
            source="doc.md",
            heading="Rate Limits",
            text="Free tier accounts are capped at 60 requests per minute.",
            start_char=130,
            end_char=186,
        ),
    ]


def test_tokenize_preserves_hyphenated_error_codes() -> None:
    assert tokenize("Fix ERR-4092 in checkout-api!") == ["fix", "err-4092", "in", "checkout-api"]


def test_bm25_finds_exact_error_code_first() -> None:
    index = BM25Index(_make_chunks(), k1=1.5, b=0.75)
    hits = index.search("ERR-4092", top_k=2)
    assert hits[0].chunk_id == "c0"
    assert hits[0].score > hits[1].score
    assert hits[1].score == 0.0  # No lexical overlap in the other chunks.


def test_bm25_scores_zero_on_synonym_only_query() -> None:
    # Demonstrates BM25's blind spot: zero overlap with "rollback" / "container".
    index = BM25Index(_make_chunks())
    hits = index.search("undo broken deploy", top_k=3)
    assert all(h.score == 0.0 for h in hits)


def test_bm25_validates_hyperparameters() -> None:
    chunks = _make_chunks()
    with pytest.raises(ValueError):
        BM25Index(chunks, k1=-0.1)
    with pytest.raises(ValueError):
        BM25Index(chunks, b=1.5)
