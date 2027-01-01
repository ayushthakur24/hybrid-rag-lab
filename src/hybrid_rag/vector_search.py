"""Step 3: Dense semantic vector search using Ollama /api/embed + cosine similarity."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser.
import math  # sqrt() for vector L2 norms in cosine similarity.
from collections.abc import Sequence  # Accept any ordered sequence of floats/chunks.
from pathlib import Path  # Cross-platform filesystem paths.

import httpx  # Lightweight sync HTTP client (with built-in MockTransport for CI tests).
from pydantic import BaseModel, Field  # Typed results and JSON report export.

from hybrid_rag.bm25 import DEFAULT_QUERIES, SearchHit  # Reuse same queries & SearchHit schema for fair comparison!
from hybrid_rag.chunking import Chunk, chunk_by_heading  # Reuse Step 1 heading chunks.


# Cosine similarity measures the ANGLE between two embedding vectors (ignoring length):
#   cos(a, b) = (a . b) / (||a|| * ||b||)
# Range: -1.0 (opposite meaning), 0.0 (unrelated), +1.0 (identical meaning).
# Using pure Python keeps the exact math visible with zero numpy/vector-DB magic!
def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Vector dimension mismatch: {len(vec_a)} vs {len(vec_b)}")
    if not vec_a:
        return 0.0

    dot = sum(a * b for a, b in zip(vec_a, vec_b))  # Inner product measures alignment.
    norm_a = math.sqrt(sum(a * a for a in vec_a))  # Length (L2 norm) of vector A.
    norm_b = math.sqrt(sum(b * b for b in vec_b))  # Length (L2 norm) of vector B.
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0  # Avoid division by zero on empty/zero vectors.
    return dot / (norm_a * norm_b)


# Thin httpx client for Ollama's /api/embed endpoint. Batching multiple strings into
# one request (`"input": texts`) is dramatically faster than calling /api/embed once per chunk.
class OllamaEmbedClient:
    """Minimal HTTP client wrapping Ollama's /api/embed endpoint."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "nomic-embed-text",  # Purpose-built retrieval embedding model (~274 MB).
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,  # Swap in MockTransport for fast tests.
    ) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OllamaEmbedClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of strings and return one float vector per string."""
        if not texts:
            return []
        resp = self._client.post(
            "/api/embed",
            json={"model": self.model, "input": list(texts)},
        )
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise RuntimeError(
                f"Unexpected /api/embed response: expected {len(texts)} vectors."
            )
        return embeddings


# In-memory brute-force dense vector index. Real vector DBs (FAISS, HNSW, Qdrant)
# approximate this exact cosine-similarity scan when you have millions of chunks;
# for a small handbook, exact brute-force search is instant and 100% accurate!
class VectorIndex:
    """Exact cosine-similarity index over chunk embeddings."""

    def __init__(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks: list[Chunk] = list(chunks)
        self.embeddings: list[list[float]] = [list(e) for e in embeddings]
        self.dims: int = len(self.embeddings[0]) if self.embeddings else 0

    @classmethod
    def from_client(
        cls,
        chunks: Sequence[Chunk],
        client: OllamaEmbedClient,
    ) -> VectorIndex:
        """Embed all chunks via Ollama and build the index."""
        vectors = client.embed([c.text for c in chunks])
        return cls(chunks, vectors)

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 3,
        min_score: float = -1.0,  # Optional similarity threshold to drop weak semantic matches.
    ) -> list[SearchHit]:
        """Rank indexed chunks by cosine similarity to `query_embedding`."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self.chunks:
            return []

        scored = [
            (cosine_similarity(query_embedding, emb), idx)
            for idx, emb in enumerate(self.embeddings)
        ]
        # Highest cosine similarity first; tie-break by original chunk index.
        scored.sort(key=lambda item: (-item[0], item[1]))

        hits: list[SearchHit] = []
        for rank, (score, idx) in enumerate(scored[:top_k], start=1):
            if score < min_score:
                continue  # Filter out low-similarity noise if threshold is set.
            chunk = self.chunks[idx]
            snippet = chunk.text.replace("\n", " ")[:110]
            hits.append(
                SearchHit(
                    rank=rank,
                    chunk_id=chunk.chunk_id,
                    heading=chunk.heading,
                    score=round(score, 4),
                    snippet=snippet,
                )
            )
        return hits


# Saved report for results/vector_step3.json.
class VectorReport(BaseModel):
    """Dense vector search benchmark results."""

    model: str
    embedding_dims: int
    min_score: float
    queries: dict[str, list[SearchHit]] = Field(default_factory=dict)


def save_report(report: VectorReport, output_path: Path) -> Path:
    """Persist the Step 3 vector search report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 3: Dense Vector Search Lab (Ollama /api/embed)")
    parser.add_argument("--input", type=Path, default=Path("data/sample_docs.md"))
    parser.add_argument("--model", default="nomic-embed-text", help="Ollama embedding model tag.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results per query.")
    parser.add_argument("--min-score", type=float, default=-1.0, help="Drop hits below this cosine similarity.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/vector_step3.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    text = args.input.read_text(encoding="utf-8")
    chunks = chunk_by_heading(text, source=args.input.name)

    with OllamaEmbedClient(model=args.model) as client:
        index = VectorIndex.from_client(chunks, client)
        print(
            f"=== Step 3: Dense Vector Search ({len(chunks)} chunks, "
            f"model={args.model}, dims={index.dims}, min_score={args.min_score}) ===\n"
        )

        query_vecs = client.embed(DEFAULT_QUERIES)  # Batch-embed all queries in one call.
        query_results: dict[str, list[SearchHit]] = {}
        for q, q_vec in zip(DEFAULT_QUERIES, query_vecs):
            hits = index.search(q_vec, top_k=args.top_k, min_score=args.min_score)
            query_results[q] = hits
            print(f"Query: {q!r}")
            for h in hits:
                print(f"  #{h.rank} cos={h.score:6.4f} | {h.chunk_id} ({h.heading}) -> {h.snippet}...")
            print()

    if args.save:
        report = VectorReport(
            model=args.model,
            embedding_dims=index.dims,
            min_score=args.min_score,
            queries=query_results,
        )
        out = save_report(report, Path("results/vector_step3.json"))
        print(f"Saved report to {out}")


if __name__ == "__main__":
    main()
