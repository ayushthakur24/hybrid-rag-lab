"""Unit tests for Step 1 (chunking strategies)."""

from __future__ import annotations

import pytest

from hybrid_rag.chunking import (
    chunk_by_heading,
    chunk_fixed,
    chunk_recursive,
    compute_stats,
)

SAMPLE_MD = (
    "# Handbook\n\n"
    "## Error Codes\n"
    "Code ERR-4092 means TLS mismatch between ingress and proxy. Check cert-manager logs first.\n\n"
    "## Rollbacks\n"
    "Canary starts at 5% traffic and rolls back automatically if 5xx error rate exceeds 1.5%.\n"
)


def test_chunk_fixed_overlap_and_validation() -> None:
    chunks = chunk_fixed("abcdefghijklmnopqrstuvwxyz", chunk_size=10, overlap=2)
    # 26 chars with chunk_size=10, overlap=2 (step=8): [0:10], [8:18], [16:26] -> 3 chunks.
    assert len(chunks) == 3
    assert chunks[0].text == "abcdefghij"
    assert chunks[1].text == "ijklmnopqr"  # 2-char overlap ("ij") preserved.

    with pytest.raises(ValueError):
        chunk_fixed("abc", chunk_size=5, overlap=5)  # overlap must be < chunk_size.


def test_chunk_by_heading_preserves_metadata() -> None:
    chunks = chunk_by_heading(SAMPLE_MD)
    assert [c.heading for c in chunks] == ["Error Codes", "Rollbacks"]
    assert "ERR-4092" in chunks[0].text
    assert "5%" in chunks[1].text


def test_chunk_recursive_respects_max_chars_and_word_boundaries() -> None:
    long_text = " ".join(f"token{i}" for i in range(40))
    chunks = chunk_recursive(long_text, max_chars=50, overlap_words=2)
    assert len(chunks) > 1
    assert all(len(c.text) <= 50 for c in chunks)
    stats = compute_stats("recursive", long_text, chunks)
    assert stats.chunk_count == len(chunks)
