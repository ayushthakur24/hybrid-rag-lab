"""Unit tests for Step 5 (eval_rag: Recall@k, MRR, generation & faithfulness)."""

from __future__ import annotations

import json

import httpx
import pytest

from hybrid_rag.bm25 import BM25Index
from hybrid_rag.chunking import Chunk
from hybrid_rag.eval_rag import (
    EvalCase,
    check_faithfulness,
    evaluate_retrievers,
    generate_grounded_answer,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.vector_search import VectorIndex


def test_recall_at_k_and_reciprocal_rank() -> None:
    headings = ["Intro", "Error Code Reference", "Rollbacks"]
    assert recall_at_k(headings, "Error Code Reference", k=2) == 1.0
    assert recall_at_k(headings, "Error Code Reference", k=1) == 0.0
    assert reciprocal_rank(headings, "Error Code Reference", k=3) == pytest.approx(0.5)
    assert reciprocal_rank(headings, "Missing", k=3) == 0.0


def test_evaluate_retrievers_returns_all_three() -> None:
    chunks = [
        Chunk(chunk_id="c0", source="d.md", heading="Errors", text="ERR-4092 TLS mismatch", start_char=0, end_char=21),
        Chunk(chunk_id="c1", source="d.md", heading="Rollbacks", text="canary rollback safely", start_char=22, end_char=44),
    ]
    bm25 = BM25Index(chunks)
    vec = VectorIndex(chunks, [[1.0, 0.0], [0.0, 1.0]])
    cases = [EvalCase(question="ERR-4092", expected_heading="Errors", expected_answer_substring="TLS")]
    metrics = evaluate_retrievers(bm25, vec, cases, [[1.0, 0.0]], k=1)

    assert [m.retriever for m in metrics] == ["bm25", "vector", "hybrid_rrf"]
    assert all(m.recall_at_k == 1.0 and m.mrr == 1.0 for m in metrics)


def test_generate_and_check_faithfulness_with_mock() -> None:
    chunk = Chunk(chunk_id="c0", source="d.md", heading="Errors", text="ERR-4092 is a TLS mismatch.", start_char=0, end_char=27)

    def gen_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "ERR-4092 indicates a TLS mismatch."})

    def judge_handler(request: httpx.Request) -> httpx.Response:
        verdict = {"reason": "Directly stated in context.", "grounded": True}
        return httpx.Response(200, json={"response": json.dumps(verdict)})

    ans = generate_grounded_answer("What is ERR-4092?", [chunk], transport=httpx.MockTransport(gen_handler))
    verdict = check_faithfulness("What is ERR-4092?", ans, [chunk], transport=httpx.MockTransport(judge_handler))
    assert "TLS mismatch" in ans
    assert verdict.grounded is True
