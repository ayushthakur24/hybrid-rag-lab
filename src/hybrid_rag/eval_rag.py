"""Step 5: End-to-end RAG evaluation — Recall@k, MRR, grounded answer & faithfulness."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser.
import json  # Parse structured judge JSON returned by Ollama.
from collections.abc import Sequence  # Accept any ordered sequence of rankings/cases.
from pathlib import Path  # Cross-platform filesystem paths.

import httpx  # Raw httpx client (with MockTransport support for fast CI tests).
from pydantic import BaseModel, Field  # Typed eval datasets, metrics, and JSON reports.

from hybrid_rag.bm25 import BM25Index  # Step 2 sparse retriever.
from hybrid_rag.chunking import Chunk, chunk_by_heading  # Step 1 heading chunks.
from hybrid_rag.fusion_rerank import reciprocal_rank_fusion  # Step 4 hybrid fusion.
from hybrid_rag.vector_search import OllamaEmbedClient, VectorIndex  # Step 3 dense retriever.


# One golden QA test case pairing a user question with the exact section heading that
# contains the true answer (`expected_heading`) and a substring expected in the generated reply.
class EvalCase(BaseModel):
    """Labeled question for automated retrieval and answer evaluation."""

    question: str
    expected_heading: str
    expected_answer_substring: str


# Five golden questions covering exact error codes, numbers, and paraphrased semantics.
DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        question="What does error code ERR-4092 mean?",
        expected_heading="Error Code Reference",
        expected_answer_substring="TLS",
    ),
    EvalCase(
        question="How many minutes of monthly downtime is Checkout API allowed?",
        expected_heading="Service SLOs and Error Budgets",
        expected_answer_substring="21.6",
    ),
    EvalCase(
        question="How do we undo a bad production deployment safely?",
        expected_heading="Canary Rollouts and Safe Rollbacks",
        expected_answer_substring="rollback",
    ),
    EvalCase(
        question="What is the request cap for free-tier API users?",
        expected_heading="API Rate Limiting Tiers",
        expected_answer_substring="60",
    ),
    EvalCase(
        question="What should a readiness probe check vs a liveness probe?",
        expected_heading="Observability and Logging Standards",
        expected_answer_substring="Postgres",
    ),
]


# Recall@k measures: "Did the right chunk appear anywhere inside the top k results?"
# Returns 1.0 if found, 0.0 if missed. Averaging across queries gives the fraction
# of questions where the retriever actually handed the right evidence to the LLM.
def recall_at_k(ranked_headings: Sequence[str | None], expected_heading: str, k: int) -> float:
    """Return 1.0 if `expected_heading` appears in the first `k` retrieved headings."""
    if k < 1:
        raise ValueError("k must be >= 1")
    target = expected_heading.strip().lower()
    for h in ranked_headings[:k]:
        if h and h.strip().lower() == target:
            return 1.0
    return 0.0


# Reciprocal Rank (RR) rewards ranking the right chunk HIGHER:
#   #1 -> 1/1 = 1.00,  #2 -> 1/2 = 0.50,  #3 -> 1/3 = 0.33,  miss -> 0.00
# Mean Reciprocal Rank (MRR) is simply the average RR across all eval queries.
def reciprocal_rank(ranked_headings: Sequence[str | None], expected_heading: str, k: int) -> float:
    """Return 1/rank if `expected_heading` appears in top `k`, else 0.0."""
    if k < 1:
        raise ValueError("k must be >= 1")
    target = expected_heading.strip().lower()
    for rank, h in enumerate(ranked_headings[:k], start=1):
        if h and h.strip().lower() == target:
            return 1.0 / rank
    return 0.0


# Aggregate retrieval score summary for one retriever (BM25, Vector, or Hybrid RRF).
class RetrieverMetrics(BaseModel):
    """Aggregate Recall@k and MRR for a single retrieval strategy."""

    retriever: str
    k: int
    recall_at_k: float
    mrr: float


# Reason-FIRST structured judge verdict! Learned from Step 4 (`rerank=0.0`): putting
# `reason` BEFORE `grounded` lets the LLM write out its evidence check first and only
# then decide `true`/`false`, dramatically improving calibration on small 3B models!
class FaithfulnessVerdict(BaseModel):
    """LLM-as-a-Judge faithfulness check (reason-first ordering)."""

    reason: str = Field(..., description="First check whether each fact in the answer appears in context.")
    grounded: bool = Field(..., description="True only if every claim in the answer is supported by context.")


# Result of running end-to-end RAG generation + faithfulness check on one question.
class RAGAnswerEval(BaseModel):
    """End-to-end grounded answer and automated faithfulness score for one query."""

    question: str
    top_heading: str | None = None
    answer: str
    contains_expected: bool
    faithful: bool | None = None
    faithfulness_reason: str | None = None


# Top-level report saved to results/eval_rag_step5.json.
class RAGEvalReport(BaseModel):
    """Full Step 5 retrieval + generation evaluation report."""

    embed_model: str
    chat_model: str | None = None
    k: int
    retrieval_metrics: list[RetrieverMetrics] = Field(default_factory=list)
    answer_evals: list[RAGAnswerEval] = Field(default_factory=list)
    answer_accuracy: float | None = None
    faithfulness_rate: float | None = None


# Evaluates BM25, Vector, and Hybrid RRF head-to-head on the exact same golden QA set.
def evaluate_retrievers(
    bm25: BM25Index,
    vec_index: VectorIndex,
    cases: Sequence[EvalCase],
    query_embeddings: Sequence[Sequence[float]],
    *,
    k: int = 3,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
) -> list[RetrieverMetrics]:
    """Compute Recall@k and MRR for BM25, dense vectors, and Hybrid RRF."""
    totals = {
        "bm25": {"recall": 0.0, "rr": 0.0},
        "vector": {"recall": 0.0, "rr": 0.0},
        "hybrid_rrf": {"recall": 0.0, "rr": 0.0},
    }
    n_docs = len(bm25.chunks)
    for case, q_vec in zip(cases, query_embeddings):
        b_hits = bm25.search(case.question, top_k=n_docs)
        v_hits = vec_index.search(q_vec, top_k=n_docs)
        h_hits = reciprocal_rank_fusion(
            b_hits,
            v_hits,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            top_k=n_docs,
        )
        for name, hits in (("bm25", b_hits), ("vector", v_hits), ("hybrid_rrf", h_hits)):
            headings = [h.heading for h in hits]
            totals[name]["recall"] += recall_at_k(headings, case.expected_heading, k)
            totals[name]["rr"] += reciprocal_rank(headings, case.expected_heading, k)

    n = len(cases) or 1
    return [
        RetrieverMetrics(
            retriever=name,
            k=k,
            recall_at_k=round(vals["recall"] / n, 4),
            mrr=round(vals["rr"] / n, 4),
        )
        for name, vals in totals.items()
    ]


# Generates a concise answer strictly grounded in the retrieved chunks.
def generate_grounded_answer(
    question: str,
    context_chunks: Sequence[Chunk],
    *,
    base_url: str = "http://127.0.0.1:11434",
    chat_model: str = "llama3.2:3b",
    timeout: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Ask the local chat LLM to answer using ONLY the retrieved chunks."""
    context_text = "\n\n".join(c.text for c in context_chunks)
    prompt = (
        "Answer the question concisely in 1-2 sentences using ONLY the context below.\n"
        "If the context does not contain the answer, say 'I don't know'.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}"
    )
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport) as client:
        resp = client.post(
            "/api/generate",
            json={
                "model": chat_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 120, "seed": 42},
            },
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()


# LLM-as-a-Judge faithfulness verifier using reason-first native JSON Schema.
def check_faithfulness(
    question: str,
    answer: str,
    context_chunks: Sequence[Chunk],
    *,
    base_url: str = "http://127.0.0.1:11434",
    chat_model: str = "llama3.2:3b",
    timeout: float = 120.0,
    transport: httpx.BaseTransport | None = None,
) -> FaithfulnessVerdict:
    """Judge whether every claim in `answer` is supported by `context_chunks`."""
    context_text = "\n\n".join(c.text for c in context_chunks)
    schema = FaithfulnessVerdict.model_json_schema()
    prompt = (
        "You are a strict faithfulness judge.\n"
        "First explain in `reason` whether the answer's facts appear in the context.\n"
        "Then set `grounded` to true ONLY if every fact in the answer is supported by the context.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}"
    )
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout, transport=transport) as client:
        resp = client.post(
            "/api/generate",
            json={
                "model": chat_model,
                "prompt": prompt,
                "stream": False,
                "format": schema,
                "options": {"temperature": 0.0, "num_predict": 140, "seed": 42},
            },
        )
        resp.raise_for_status()
        return FaithfulnessVerdict.model_validate(json.loads(resp.json()["response"]))


def save_report(report: RAGEvalReport, output_path: Path) -> Path:
    """Persist the Step 5 eval report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 5: End-to-End Hybrid RAG Evaluation")
    parser.add_argument("--input", type=Path, default=Path("data/sample_docs.md"))
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="llama3.2:3b")
    parser.add_argument("--k", type=int, default=3, help="Cutoff k for Recall@k and MRR.")
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--generate", action="store_true", help="Also generate answers & run faithfulness judge.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/eval_rag_step5.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    text = args.input.read_text(encoding="utf-8")
    chunks = chunk_by_heading(text, source=args.input.name)
    chunks_by_id = {c.chunk_id: c for c in chunks}
    bm25 = BM25Index(chunks)

    with OllamaEmbedClient(model=args.embed_model) as embed_client:
        vec_index = VectorIndex.from_client(chunks, embed_client)
        q_vecs = embed_client.embed([c.question for c in DEFAULT_EVAL_CASES])

    print(f"=== Step 5: Hybrid RAG Evaluation (k={args.k}, {len(DEFAULT_EVAL_CASES)} golden QA cases) ===\n")
    metrics = evaluate_retrievers(bm25, vec_index, DEFAULT_EVAL_CASES, q_vecs, k=args.k, rrf_k=args.rrf_k)
    print(f"{'Retriever':<14} {f'Recall@{args.k}':<12} {'MRR':<8}")
    print("-" * 34)
    for m in metrics:
        print(f"{m.retriever:<14} {m.recall_at_k:<12.4f} {m.mrr:<8.4f}")

    answer_evals: list[RAGAnswerEval] = []
    ans_acc: float | None = None
    faith_rate: float | None = None

    if args.generate:
        print(f"\n--- Grounded Generation & Faithfulness ({args.chat_model}) ---")
        for case, q_vec in zip(DEFAULT_EVAL_CASES, q_vecs):
            b_hits = bm25.search(case.question, top_k=len(chunks))
            v_hits = vec_index.search(q_vec, top_k=len(chunks))
            top = reciprocal_rank_fusion(b_hits, v_hits, rrf_k=args.rrf_k, top_k=2)
            ctx_chunks = [chunks_by_id[h.chunk_id] for h in top]

            ans = generate_grounded_answer(case.question, ctx_chunks, chat_model=args.chat_model)
            verdict = check_faithfulness(case.question, ans, ctx_chunks, chat_model=args.chat_model)
            hit_sub = case.expected_answer_substring.lower() in ans.lower()
            answer_evals.append(
                RAGAnswerEval(
                    question=case.question,
                    top_heading=top[0].heading if top else None,
                    answer=ans,
                    contains_expected=hit_sub,
                    faithful=verdict.grounded,
                    faithfulness_reason=verdict.reason,
                )
            )
            print(f"\nQ: {case.question}")
            print(f"  top_chunk: {top[0].heading if top else None}")
            print(f"  answer:    {ans}")
            print(f"  expected_hit={hit_sub} | faithful={verdict.grounded} | reason={verdict.reason}")

        n = len(answer_evals) or 1
        ans_acc = round(sum(1 for e in answer_evals if e.contains_expected) / n, 4)
        faith_rate = round(sum(1 for e in answer_evals if e.faithful) / n, 4)
        print(f"\nAnswer accuracy:   {ans_acc * 100:.1f}%")
        print(f"Faithfulness rate: {faith_rate * 100:.1f}%")

    if args.save:
        report = RAGEvalReport(
            embed_model=args.embed_model,
            chat_model=args.chat_model if args.generate else None,
            k=args.k,
            retrieval_metrics=metrics,
            answer_evals=answer_evals,
            answer_accuracy=ans_acc,
            faithfulness_rate=faith_rate,
        )
        out = save_report(report, Path("results/eval_rag_step5.json"))
        print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
