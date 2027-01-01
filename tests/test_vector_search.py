"""Unit tests for Step 3 (vector_search) using mocked Ollama /api/embed responses."""

from __future__ import annotations

import json

import httpx
import pytest

from hybrid_rag.chunking import Chunk
from hybrid_rag.vector_search import OllamaEmbedClient, VectorIndex, cosine_similarity


def test_cosine_similarity_identities() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    with pytest.raises(ValueError):
        cosine_similarity([1.0, 0.0], [1.0])


def test_embed_client_batches_input_and_parses_vectors() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"model": "nomic-embed-text", "embeddings": [[1.0, 0.0], [0.0, 1.0]]},
        )

    with OllamaEmbedClient(transport=httpx.MockTransport(handler)) as client:
        vecs = client.embed(["first", "second"])

    assert captured["path"] == "/api/embed"
    assert captured["body"]["input"] == ["first", "second"]
    assert len(vecs) == 2


def test_vector_index_ranks_and_applies_min_score() -> None:
    chunks = [
        Chunk(chunk_id="c0", source="d.md", heading="A", text="rollback", start_char=0, end_char=8),
        Chunk(chunk_id="c1", source="d.md", heading="B", text="rate limit", start_char=9, end_char=19),
    ]
    embeddings = [
        [0.9, 0.1],  # Points close to query [1.0, 0.0].
        [0.0, 1.0],  # Orthogonal (similarity ~ 0.0).
    ]
    index = VectorIndex(chunks, embeddings)
    hits = index.search([1.0, 0.0], top_k=2, min_score=0.5)
    assert len(hits) == 1  # Orthogonal chunk dropped by min_score=0.5.
    assert hits[0].chunk_id == "c0"
    assert hits[0].score > 0.9
