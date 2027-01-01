"""Unit tests for Step 4 (RRF fusion + LLM reranker)."""

from __future__ import annotations

import json

import httpx
import pytest

from hybrid_rag.bm25 import SearchHit
from hybrid_rag.chunking import Chunk
from hybrid_rag.fusion_rerank import llm_rerank, reciprocal_rank_fusion


def _hit(rank: int, chunk_id: str, score: float) -> SearchHit:
    return SearchHit(rank=rank, chunk_id=chunk_id, heading=chunk_id, score=score, snippet=chunk_id)


def test_rrf_boosts_consensus_chunk_and_ignores_raw_score_scale() -> None:
    # c0 has a huge raw BM25 score (999.0), c1 is #2 in BM25 and #1 in vectors -> c1 wins or ties high!
    bm25 = [_hit(1, "c0", 999.0), _hit(2, "c1", 1.0)]
    vec = [_hit(1, "c1", 0.9), _hit(2, "c2", 0.8), _hit(3, "c0", 0.1)]
    fused = reciprocal_rank_fusion(bm25, vec, rrf_k=60, top_k=3)

    assert fused[0].chunk_id == "c1"  # #2 + #1 beats #1 + #3!
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 1
    assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61, abs=1e-4)


def test_rrf_weights_shift_winner() -> None:
    bm25 = [_hit(1, "a", 5.0), _hit(2, "b", 1.0)]
    vec = [_hit(1, "b", 0.9), _hit(2, "a", 0.2)]
    # Heavily weighting BM25 should make "a" beat "b".
    fused = reciprocal_rank_fusion(bm25, vec, bm25_weight=3.0, vector_weight=1.0, top_k=2)
    assert fused[0].chunk_id == "a"


def test_llm_rerank_reorders_by_model_score() -> None:
    chunks = {
        "c0": Chunk(chunk_id="c0", source="d.md", heading="A", text="unrelated", start_char=0, end_char=9),
        "c1": Chunk(chunk_id="c1", source="d.md", heading="B", text="exact answer", start_char=10, end_char=22),
    }
    bm25 = [_hit(1, "c0", 1.0), _hit(2, "c1", 0.5)]
    fused = reciprocal_rank_fusion(bm25, [], top_k=2)
    scores = iter([{"score": 2.0, "reason": "weak"}, {"score": 9.5, "reason": "exact"}])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "llama3.2:3b", "response": json.dumps(next(scores))})

    reranked = llm_rerank("question", fused, chunks, transport=httpx.MockTransport(handler))
    assert [h.chunk_id for h in reranked] == ["c1", "c0"]
    assert reranked[0].rank == 1
    assert reranked[0].rerank_score == 9.5
