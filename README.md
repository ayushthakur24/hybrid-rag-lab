# hybrid-rag-lab

Hybrid RAG built **from scratch in Python** — zero LangChain, LlamaIndex, or vector DB wrappers. Configured for local Ollama (`nomic-embed-text` + `llama3.2:3b`), with paragraph-style + inline comments explaining *why* behind every step and **16 mocked pytest unit tests**.

## Roadmap

- [x] **Step 1 (`chunking.py`)** — Fixed-size vs overlapping vs heading-aware chunking
- [x] **Step 2 (`bm25.py`)** — Sparse lexical search (BM25) from scratch (`k1`, `b`, IDF)
- [x] **Step 3 (`vector_search.py`)** — Dense embeddings (Ollama `/api/embed`) + cosine similarity
- [x] **Step 4 (`fusion_rerank.py`)** — Reciprocal Rank Fusion (RRF) + lightweight LLM reranker
- [x] **Step 5 (`eval_rag.py`)** — Recall@k, MRR, grounded generation & reason-first faithfulness judge

## Benchmark Summary (Measured Locally on `sample_docs.md`)

| Step | Component | Key Measured Result | Core Engineering Takeaway |
| :--- | :--- | :--- | :--- |
| **Step 1** | Chunking (`chunk_size=240`) | `fixed`: 10 chunks (**9 mid-word splits**) · `recursive`: 11 chunks (1 split) · `heading`: 5 chunks (**0 splits**) | Blind fixed-size slicing chops codes/words in half; heading-aware chunking keeps topics whole. |
| **Step 2** | BM25 (`k1=1.5, b=0.75`) | `'ERR-4092 TLS mismatch'` `#1` (`4.3914`); `'checkout api downtime budget'` `#1` (`5.3543`); `'undo a bad release'` `#1` (`2.5531` via `"a"`/`"release"` only) | Hyphen-safe tokenization nails exact IDs, but BM25 cannot understand synonyms. |
| **Step 3** | Vector Search (`nomic-embed-text`, 768 dims) | `'ERR-4092'` `#1` (`cos=0.7425`); `'checkout api'` `#1` (`cos=0.7267`); `'undo a bad release'` `#1` (**`cos=0.6262`**) | Dense embeddings match paraphrased meaning even with weak keyword overlap. Batching is for speed, not vector quality. |
| **Step 4** | Hybrid RRF (`k=60`) + LLM Rerank (`llama3.2:3b`) | RRF ranked all 3 queries `#1` (`rrf=0.03279`); `score`-first reranker collapsed to `0.0` | RRF solves raw-score scale mismatch. Putting `score` before `reason` hurts small-model calibration. |
| **Step 5** | End-to-End Eval (5 QA cases, `k=3`) | `Recall@3 = 1.0000`, `MRR = 1.0000` (BM25 / Vector / RRF); **Answer accuracy `100.0%`**, **Faithfulness `100.0%`** | Flipping the judge schema to **`reason`-first** fixed calibration and grounded verification on `llama3.2:3b`. |

Raw JSON outputs live in [`results/`](results/).

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
ollama pull nomic-embed-text
pytest -v

python -m hybrid_rag.chunking --save
python -m hybrid_rag.bm25 --save
python -m hybrid_rag.vector_search --save
python -m hybrid_rag.fusion_rerank --rerank --save
python -m hybrid_rag.eval_rag --generate --save
```
