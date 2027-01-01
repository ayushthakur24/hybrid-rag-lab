"""Step 4: Reciprocal Rank Fusion (RRF) + lightweight LLM reranking."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser.
import json  # Parse structured reranker JSON returned by Ollama.
from collections.abc import Sequence  # Accept any ordered list/tuple of SearchHits.
from pathlib import Path  # Cross-platform filesystem paths.

import httpx  # Raw httpx client (with MockTransport support for fast CI tests).
from pydantic import BaseModel, Field  # Typed fusion results and JSON reports.

from hybrid_rag.bm25 import BM25Index, DEFAULT_QUERIES, SearchHit  # Sparse retriever + shared queries.
from hybrid_rag.chunking import Chunk, chunk_by_heading  # Step 1 heading chunks.
from hybrid_rag.vector_search import OllamaEmbedClient, VectorIndex  # Step 3 dense retriever.


# One fused search hit showing BOTH individual retriever ranks and the final RRF score.
# Showing `bm25_rank` and `vector_rank` side by side makes it crystal clear why a chunk won!
class FusedHit(BaseModel):
    """A candidate chunk scored by Reciprocal Rank Fusion (and optional reranker)."""

    rank: int  # Final 1-indexed rank after fusion (or reranking).
    chunk_id: str  # Original Chunk.chunk_id.
    heading: str | None = None  # Section title for human-readable output.
    rrf_score: float  # Combined Reciprocal Rank Fusion score.
    bm25_rank: int | None = None  # Rank in BM25 (None if not in BM25 top-k).
    vector_rank: int | None = None  # Rank in vector search (None if not in vector top-k).
    rerank_score: float | None = None  # Optional 0–10 LLM relevance score.
    snippet: str  # Short preview of the chunk text.


# Why Reciprocal Rank Fusion (RRF) instead of simply adding BM25 + cosine scores?
# Because BM25 scores are unbounded (e.g. 0.0 to 12.0+) while cosine similarity is
# bounded (-1.0 to 1.0)! Adding raw scores lets BM25 drown out vectors completely.
# RRF ignores raw score scales and uses ONLY each chunk's RANK:
#   RRF(doc) = sum( weight_i / (rrf_k + rank_i) )
# Rewarding chunks that rank near the top in EITHER or BOTH retrievers!
def reciprocal_rank_fusion(
    bm25_hits: Sequence[SearchHit],
    vector_hits: Sequence[SearchHit],
    *,
    rrf_k: int = 60,  # Smoothing constant (60 is the classic default from Cormack et al. 2009).
    bm25_weight: float = 1.0,  # Relative trust in keyword (BM25) ranking.
    vector_weight: float = 1.0,  # Relative trust in semantic (vector) ranking.
    top_k: int = 3,  # How many fused results to return.
) -> list[FusedHit]:
    """Merge BM25 and dense vector ranked lists using Reciprocal Rank Fusion."""
    if rrf_k < 1:
        raise ValueError("rrf_k must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    scores: dict[str, float] = {}
    meta: dict[str, SearchHit] = {}
    bm25_ranks: dict[str, int] = {}
    vector_ranks: dict[str, int] = {}

    for hit in bm25_hits:
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + bm25_weight / (rrf_k + hit.rank)
        meta[hit.chunk_id] = hit
        bm25_ranks[hit.chunk_id] = hit.rank

    for hit in vector_hits:
        scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + vector_weight / (rrf_k + hit.rank)
        meta.setdefault(hit.chunk_id, hit)
        vector_ranks[hit.chunk_id] = hit.rank

    # Sort highest RRF score first; tie-break deterministically by chunk_id.
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    results: list[FusedHit] = []
    for rank, (chunk_id, rrf_score) in enumerate(ordered[:top_k], start=1):
        h = meta[chunk_id]
        results.append(
            FusedHit(
                rank=rank,
                chunk_id=chunk_id,
                heading=h.heading,
                rrf_score=round(rrf_score, 5),
                bm25_rank=bm25_ranks.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
                snippet=h.snippet,
            )
        )
    return results


# Structured score emitted by the lightweight LLM reranker (Project 1 Step 2 pattern!).
class RerankVerdict(BaseModel):
    """LLM relevance judgment for a single (query, chunk) pair."""

    score: float = Field(..., ge=0.0, le=10.0, description="Relevance from 0 (irrelevant) to 10 (exact answer).")
    reason: str = Field(..., description="One-sentence justification.")


# Second-stage reranker: reads the FULL query + chunk together (cross-encoder style)
# and scores relevance from 0 to 10. Much more accurate than bi-encoder vectors alone,
# because the model can compare query words and chunk sentences directly — so in
# production you only run it on the small top-k shortlist produced by fast hybrid RRF!
def llm_rerank(
    query: str,
    candidates: Sequence[FusedHit],
    chunks_by_id: dict[str, Chunk],
    *,
    base_url: str = "http://127.0.0.1:11434",
    chat_model: str = "llama3.2:3b",
    timeout: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> list[FusedHit]:
    """Re-score fused candidates with a local LLM using native JSON Schema."""
    schema = RerankVerdict.model_json_schema()
    reranked: list[FusedHit] = []

    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport) as client:
        for cand in candidates:
            full_text = chunks_by_id[cand.chunk_id].text
            prompt = (
                "Rate how well the passage below directly answers the question.\n"
                "Scale: 0 = completely unrelated, 5 = partially related, 10 = exact direct answer.\n\n"
                f"Question: {query}\n\n"
                f"Passage:\n{full_text}"
            )
            resp = client.post(
                "/api/generate",
                json={
                    "model": chat_model,
                    "prompt": prompt,
                    "stream": False,
                    "format": schema,  # Grammar-constrained JSON (Project 1 Step 2!).
                    "options": {"temperature": 0.0, "num_predict": 80, "seed": 42},
                },
            )
            resp.raise_for_status()
            verdict = RerankVerdict.model_validate(json.loads(resp.json()["response"]))
            reranked.append(cand.model_copy(update={"rerank_score": round(verdict.score, 2)}))

    # Sort highest LLM rerank score first; tie-break by original RRF score.
    reranked.sort(key=lambda h: (-(h.rerank_score or 0.0), -h.rrf_score))
    return [h.model_copy(update={"rank": i}) for i, h in enumerate(reranked, start=1)]


# Saved report for results/fusion_step4.json.
class FusionReport(BaseModel):
    """Step 4 hybrid RRF (+ optional rerank) results."""

    embed_model: str
    chat_model: str | None = None
    rrf_k: int
    bm25_weight: float
    vector_weight: float
    queries: dict[str, list[FusedHit]] = Field(default_factory=dict)


def save_report(report: FusionReport, output_path: Path) -> Path:
    """Persist the Step 4 fusion report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 4: Hybrid RRF Fusion + LLM Reranker Lab")
    parser.add_argument("--input", type=Path, default=Path("data/sample_docs.md"))
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="llama3.2:3b")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF rank smoothing constant (default 60).")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="Weight for BM25 ranks.")
    parser.add_argument("--vector-weight", type=float, default=1.0, help="Weight for dense vector ranks.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of final results per query.")
    parser.add_argument("--rerank", action="store_true", help="Enable second-stage LLM reranking.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/fusion_step4.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    text = args.input.read_text(encoding="utf-8")
    chunks = chunk_by_heading(text, source=args.input.name)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    bm25 = BM25Index(chunks)

    with OllamaEmbedClient(model=args.embed_model) as embed_client:
        vec_index = VectorIndex.from_client(chunks, embed_client)
        q_vecs = embed_client.embed(DEFAULT_QUERIES)

    mode = f"RRF + LLM rerank ({args.chat_model})" if args.rerank else "RRF only"
    print(
        f"=== Step 4: Hybrid Search ({mode}, rrf_k={args.rrf_k}, "
        f"w_bm25={args.bm25_weight}, w_vec={args.vector_weight}) ===\n"
    )

    results: dict[str, list[FusedHit]] = {}
    for q, q_vec in zip(DEFAULT_QUERIES, q_vecs):
        b_hits = bm25.search(q, top_k=len(chunks))
        v_hits = vec_index.search(q_vec, top_k=len(chunks))
        fused = reciprocal_rank_fusion(
            b_hits,
            v_hits,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            vector_weight=args.vector_weight,
            top_k=args.top_k,
        )
        if args.rerank:
            fused = llm_rerank(q, fused, chunks_by_id, chat_model=args.chat_model)
        results[q] = fused

        print(f"Query: {q!r}")
        for h in fused:
            rr_str = f" | rerank={h.rerank_score:4.1f}" if h.rerank_score is not None else ""
            print(
                f"  #{h.rank} rrf={h.rrf_score:.5f} (bm25=#{h.bm25_rank}, vec=#{h.vector_rank})"
                f"{rr_str} | {h.chunk_id} ({h.heading})"
            )
        print()

    if args.save:
        report = FusionReport(
            embed_model=args.embed_model,
            chat_model=args.chat_model if args.rerank else None,
            rrf_k=args.rrf_k,
            bm25_weight=args.bm25_weight,
            vector_weight=args.vector_weight,
            queries=results,
        )
        out = save_report(report, Path("results/fusion_step4.json"))
        print(f"Saved report to {out}")


if __name__ == "__main__":
    main()
