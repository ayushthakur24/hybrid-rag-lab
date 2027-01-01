"""Step 2: Sparse lexical search (Okapi BM25) implemented completely from scratch."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser for running Step 2 directly.
import math  # log() for Inverse Document Frequency (IDF).
import re  # Regex tokenizer that preserves hyphenated codes like "ERR-4092".
from collections import Counter  # Fast term-frequency counts per chunk.
from collections.abc import Sequence  # Accept lists/tuples of chunks.
from pathlib import Path  # Cross-platform filesystem paths.

from pydantic import BaseModel, Field  # Typed search results and report export.

from hybrid_rag.chunking import Chunk, chunk_by_heading  # Reuse Step 1 heading-aware chunks.

# Tokenizer regex designed for technical docs: keeps hyphenated identifiers like
# "ERR-4092" or "checkout-api" intact as ONE token instead of splitting them on "-".
# Splitting "ERR-4092" into ["err", "4092"] would weaken exact error-code retrieval!
_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")


# Lowercases text and extracts searchable word/code tokens. Both indexed chunks and
# incoming user queries MUST pass through the exact same tokenizer so tokens match.
def tokenize(text: str) -> list[str]:
    """Split text into lowercase tokens while keeping hyphenated IDs intact."""
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


# Represents a single ranked search hit returned by BM25Index.search().
class SearchHit(BaseModel):
    """One ranked chunk returned by a retriever."""

    rank: int  # 1-indexed position (1 = best match).
    chunk_id: str  # Original Chunk.chunk_id.
    heading: str | None = None  # Section heading for human-readable citations.
    score: float  # Higher score = stronger lexical relevance.
    snippet: str  # Short preview of the chunk text.


# Saved report for results/bm25_step2.json.
class BM25Report(BaseModel):
    """Benchmark results across exact-code and paraphrased queries."""

    k1: float
    b: float
    queries: dict[str, list[SearchHit]] = Field(default_factory=dict)


# Okapi BM25 scores each document for a query using three intuitive ideas:
# 1. IDF (Inverse Document Frequency): rare words like "err-4092" matter much more
#    than common words that appear in every chunk (like "the" or "service").
# 2. Term-frequency saturation (`k1`): repeating a keyword 10 times is better than
#    once, but NOT 10x better — the score levels off as count grows.
# 3. Length normalization (`b`): prevents long rambling chunks from beating short,
#    focused chunks just because they contain more total words.
class BM25Index:
    """In-memory Okapi BM25 inverted index built with pure Python math."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        *,
        k1: float = 1.5,  # Term-frequency saturation knob (typical range: 1.2 - 2.0).
        b: float = 0.75,  # Length normalization knob: 0.0 = ignore length, 1.0 = full penalty.
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not (0.0 <= b <= 1.0):
            raise ValueError("b must be between 0.0 and 1.0")

        self.chunks: list[Chunk] = list(chunks)
        self.k1 = k1
        self.b = b
        self.num_docs = len(self.chunks)  # N in the BM25 formula.

        # Tokenize every chunk once at index build time so queries run fast.
        self.doc_tokens: list[list[str]] = [tokenize(c.text) for c in self.chunks]
        self.doc_tfs: list[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens: list[int] = [len(toks) for toks in self.doc_tokens]
        self.avg_doc_len: float = (
            sum(self.doc_lens) / self.num_docs if self.num_docs > 0 else 0.0
        )

        # Document frequency (df): how many distinct chunks contain each token.
        df: Counter[str] = Counter()
        for tf_map in self.doc_tfs:
            for term in tf_map:
                df[term] += 1

        # Precompute Lucene-style non-negative BM25 IDF:
        #   IDF(term) = ln(1 + (N - df + 0.5) / (df + 0.5))
        # The "+ 1" inside ln() guarantees IDF is always >= 0, even for words appearing
        # in more than half of all chunks (tiny corpora like ours!).
        self.idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_doc(self, query_tokens: Sequence[str], doc_idx: int) -> float:
        """Compute the BM25 relevance score for one chunk given query tokens."""
        tf_map = self.doc_tfs[doc_idx]
        doc_len = self.doc_lens[doc_idx]
        if doc_len == 0 or self.avg_doc_len == 0.0:
            return 0.0

        # Length normalization denominator factor: 1 - b + b * (|D| / avgdl).
        len_norm = 1.0 - self.b + self.b * (doc_len / self.avg_doc_len)
        score = 0.0
        for term in query_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue  # Term absent from this chunk contributes 0.
            term_idf = self.idf.get(term, 0.0)
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * len_norm
            score += term_idf * (numerator / denominator)
        return score

    def search(self, query: str, *, top_k: int = 3) -> list[SearchHit]:
        """Rank all indexed chunks against `query` and return the top_k hits."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        scored = [
            (self.score_doc(q_tokens, idx), idx)
            for idx in range(self.num_docs)
        ]
        # Sort highest score first; tie-break deterministically by original chunk index.
        scored.sort(key=lambda item: (-item[0], item[1]))

        hits: list[SearchHit] = []
        for rank, (score, idx) in enumerate(scored[:top_k], start=1):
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


# Three deliberately chosen demo queries:
# 1. Exact error code ("ERR-4092") -> BM25's superpower!
# 2. Exact number/service ("checkout api 99.95") -> strong keyword overlap.
# 3. Paraphrased synonym query ("undo a bad release") -> exposes BM25's blind spot
#    because the handbook uses the words "rollback" and "deployment", NOT "undo" or "release"!
DEFAULT_QUERIES: list[str] = [
    "ERR-4092 TLS mismatch",
    "checkout api downtime budget",
    "how do we undo a bad release",
]


def save_report(report: BM25Report, output_path: Path) -> Path:
    """Persist the Step 2 BM25 report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 2: Pure-Python BM25 Search Lab")
    parser.add_argument("--input", type=Path, default=Path("data/sample_docs.md"))
    parser.add_argument("--k1", type=float, default=1.5, help="TF saturation parameter (typical: 1.2–2.0).")
    parser.add_argument("--b", type=float, default=0.75, help="Length normalization (0.0=off, 1.0=full).")
    parser.add_argument("--top-k", type=int, default=3, help="Number of results to print per query.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/bm25_step2.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    text = args.input.read_text(encoding="utf-8")
    chunks = chunk_by_heading(text, source=args.input.name)  # Use Step 1's cleanest chunks!
    index = BM25Index(chunks, k1=args.k1, b=args.b)

    print(f"=== Step 2: BM25 Sparse Search ({len(chunks)} heading chunks, k1={args.k1}, b={args.b}) ===\n")
    query_results: dict[str, list[SearchHit]] = {}
    for q in DEFAULT_QUERIES:
        hits = index.search(q, top_k=args.top_k)
        query_results[q] = hits
        print(f"Query: {q!r}")
        for h in hits:
            print(f"  #{h.rank} score={h.score:6.4f} | {h.chunk_id} ({h.heading}) -> {h.snippet}...")
        print()

    if args.save:
        out = save_report(BM25Report(k1=args.k1, b=args.b, queries=query_results), Path("results/bm25_step2.json"))
        print(f"Saved report to {out}")


if __name__ == "__main__":
    main()
