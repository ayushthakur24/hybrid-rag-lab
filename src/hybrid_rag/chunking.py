"""Step 1: Document chunking strategies — fixed-size vs recursive vs heading-aware."""

from __future__ import annotations  # Enable modern union type syntax (e.g. X | None).

import argparse  # Standard-library CLI parser with zero extra dependencies.
import re  # Regex for splitting markdown headings and blank-line paragraphs cleanly.
from collections.abc import Sequence  # Accept any ordered sequence of chunks.
from pathlib import Path  # Cross-platform filesystem paths.

from pydantic import BaseModel, Field  # Typed chunk objects and clean JSON export.


# Every retrieval strategy (BM25, dense vectors, RRF) operates on Chunk objects rather
# than raw strings. Storing heading metadata and character offsets lets us trace every
# retrieved answer straight back to the exact section of the source document.
class Chunk(BaseModel):
    """A single retrievable unit carved out of a source document."""

    chunk_id: str  # Deterministic identifier (e.g. "heading-001").
    source: str  # Source filename or document key.
    heading: str | None = None  # Nearest markdown heading for citation/context.
    text: str  # Exact chunk content indexed by BM25 and embeddings.
    start_char: int  # Starting character offset in the original document.
    end_char: int  # Ending character offset (exclusive) in the original document.


# Summary metrics that expose the tradeoffs between chunking strategies:
# - Too small -> fragmented facts, high chunk count, lost surrounding context.
# - Too large -> diluted embeddings, wasted context tokens, noisy retrieval.
# - Mid-word splits -> broken keywords like "ERR-40" / "92" that ruin BM25 exact match!
class ChunkStats(BaseModel):
    """Diagnostic statistics comparing chunking strategies."""

    strategy: str
    chunk_count: int
    min_chars: int
    avg_chars: float
    max_chars: int
    mid_word_splits: int  # Number of chunks that cut directly through a word or code token.


# Top-level report saved to results/chunking_step1.json.
class ChunkReport(BaseModel):
    """Full Step 1 comparison report."""

    source: str
    stats: list[ChunkStats] = Field(default_factory=list)
    samples: dict[str, list[Chunk]] = Field(default_factory=dict)


# Strategy 1 (Naive Fixed-Size Sliding Window): cuts strictly every `chunk_size` chars,
# stepping forward by `chunk_size - overlap`. Fast and simple, but blind to word and
# sentence boundaries—so error codes (like "ERR-4092") or numbers ("99.95%") can be
# sliced in half unless you add generous overlap.
def chunk_fixed(
    text: str,
    *,
    source: str = "sample_docs.md",
    chunk_size: int = 240,
    overlap: int = 40,
) -> list[Chunk]:
    """Slice text into fixed-length character windows with optional overlap."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")  # Prevent infinite loop.

    step = chunk_size - overlap  # Advance strictly forward each iteration.
    chunks: list[Chunk] = []
    idx = 0
    pos = 0
    while pos < len(text):
        end = min(pos + chunk_size, len(text))  # Clamp final chunk to end of document.
        piece = text[pos:end]
        if piece.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"fixed-{idx:03d}",
                    source=source,
                    heading=None,  # Fixed slicing ignores document structure entirely.
                    text=piece.strip(),
                    start_char=pos,
                    end_char=end,
                )
            )
            idx += 1
        if end == len(text):
            break  # Stop once we have reached the end of the text.
        pos += step
    return chunks


# Strategy 2 (Heading-Aware Section Chunking): splits on markdown "## " headings so
# every logical topic (SLOs, Error Codes, Rollbacks) stays intact inside one chunk.
# Preserving the heading prefix inside `text` also gives both BM25 and embeddings the
# section title as high-signal context!
_HEADING_RE = re.compile(r"(?m)^##\s+(.+)$")


def chunk_by_heading(text: str, *, source: str = "sample_docs.md") -> list[Chunk]:
    """Split a markdown document into one coherent chunk per `## ` heading."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        stripped = text.strip()
        return (
            [
                Chunk(
                    chunk_id="heading-000",
                    source=source,
                    heading=None,
                    text=stripped,
                    start_char=0,
                    end_char=len(text),
                )
            ]
            if stripped
            else []
        )

    chunks: list[Chunk] = []
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()  # Extract clean section title without "## ".
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        chunks.append(
            Chunk(
                chunk_id=f"heading-{idx:03d}",
                source=source,
                heading=heading,
                text=body,
                start_char=start,
                end_char=end,
            )
        )
    return chunks


# Strategy 3 (Recursive Paragraph/Word-Safe Chunking): respects paragraph boundaries
# first (`\n\n`), merges small paragraphs up to `max_chars`, and only splits a long
# paragraph on whitespace word boundaries if it exceeds `max_chars`. Zero mid-word cuts!
def chunk_recursive(
    text: str,
    *,
    source: str = "sample_docs.md",
    max_chars: int = 240,
    overlap_words: int = 6,
) -> list[Chunk]:
    """Pack paragraphs up to max_chars, falling back to word-safe splitting."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if overlap_words < 0:
        raise ValueError("overlap_words must be >= 0")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []  # Atomic word-safe pieces guaranteed <= max_chars.
    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            # Split oversized paragraph on whitespace so words/error codes stay intact.
            words = para.split()
            buf: list[str] = []
            for word in words:
                candidate = " ".join(buf + [word])
                if buf and len(candidate) > max_chars:
                    units.append(" ".join(buf))
                    tail = buf[-overlap_words:] if overlap_words else []  # Carry context across boundary.
                    buf = tail + [word]
                else:
                    buf.append(word)
            if buf:
                units.append(" ".join(buf))

    chunks: list[Chunk] = []
    search_cursor = 0  # Tracks approximate source offsets for debugging.
    for idx, unit in enumerate(units):
        found = text.find(unit[: min(24, len(unit))], search_cursor)
        start = found if found != -1 else search_cursor
        end = min(start + len(unit), len(text))
        search_cursor = max(start, 0)
        chunks.append(
            Chunk(
                chunk_id=f"recursive-{idx:03d}",
                source=source,
                heading=None,
                text=unit,
                start_char=start,
                end_char=end,
            )
        )
    return chunks


# Heuristic detector that counts chunks whose raw slice boundary landed directly
# between two non-whitespace characters (e.g. splitting "ERR-4092" into "ERR-40" + "92").
def count_mid_word_splits(original_text: str, chunks: Sequence[Chunk]) -> int:
    """Count chunks whose start_char or end_char splits a contiguous word token."""
    bad = 0
    for c in chunks:
        starts_mid = (
            0 < c.start_char < len(original_text)
            and not original_text[c.start_char - 1].isspace()
            and not original_text[c.start_char].isspace()
        )
        ends_mid = (
            0 < c.end_char < len(original_text)
            and not original_text[c.end_char - 1].isspace()
            and not original_text[c.end_char].isspace()
        )
        if starts_mid or ends_mid:
            bad += 1
    return bad


def compute_stats(strategy: str, original_text: str, chunks: Sequence[Chunk]) -> ChunkStats:
    """Compute size distribution and boundary-split diagnostics for one strategy."""
    if not chunks:
        return ChunkStats(
            strategy=strategy,
            chunk_count=0,
            min_chars=0,
            avg_chars=0.0,
            max_chars=0,
            mid_word_splits=0,
        )
    lengths = [len(c.text) for c in chunks]
    return ChunkStats(
        strategy=strategy,
        chunk_count=len(chunks),
        min_chars=min(lengths),
        avg_chars=round(sum(lengths) / len(lengths), 1),
        max_chars=max(lengths),
        mid_word_splits=count_mid_word_splits(original_text, chunks),
    )


def save_report(report: ChunkReport, output_path: Path) -> Path:
    """Persist the Step 1 chunking report as pretty-printed UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1: Compare Document Chunking Strategies")
    parser.add_argument("--input", type=Path, default=Path("data/sample_docs.md"), help="Input markdown file.")
    parser.add_argument("--chunk-size", type=int, default=240, help="Target max chars for fixed/recursive.")
    parser.add_argument("--overlap", type=int, default=40, help="Char overlap for fixed-size window.")
    parser.add_argument("--overlap-words", type=int, default=6, help="Word overlap for recursive splitting.")
    parser.add_argument("--save", action="store_true", help="Save JSON report to results/chunking_step1.json.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    text = args.input.read_text(encoding="utf-8")
    source = args.input.name

    fixed = chunk_fixed(text, source=source, chunk_size=args.chunk_size, overlap=args.overlap)
    recursive = chunk_recursive(text, source=source, max_chars=args.chunk_size, overlap_words=args.overlap_words)
    heading = chunk_by_heading(text, source=source)

    groups = [("fixed", fixed), ("recursive", recursive), ("heading", heading)]
    stats = [compute_stats(name, text, chunks) for name, chunks in groups]

    print(f"=== Step 1: Chunking Lab ({source}, {len(text)} chars) ===\n")
    print(f"{'Strategy':<12} {'Chunks':<8} {'Min':<6} {'Avg':<8} {'Max':<6} {'Mid-Word Splits':<16}")
    print("-" * 60)
    for s in stats:
        print(f"{s.strategy:<12} {s.chunk_count:<8} {s.min_chars:<6} {s.avg_chars:<8.1f} {s.max_chars:<6} {s.mid_word_splits:<16}")

    print("\n--- Sample Boundary Preview ---")
    print(f"[fixed-001]     ...{fixed[1].text[:90]!r}...")
    print(f"[recursive-001] ...{recursive[1].text[:90]!r}...")
    print(f"[heading-001]   heading={heading[1].heading!r} -> {heading[1].text[:70]!r}...")

    if args.save:
        report = ChunkReport(
            source=source,
            stats=stats,
            samples={name: chunks for name, chunks in groups},
        )
        out = save_report(report, Path("results/chunking_step1.json"))
        print(f"\nSaved report to {out}")


if __name__ == "__main__":
    main()
