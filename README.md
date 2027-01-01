# hybrid-rag-lab

Hybrid RAG built **from scratch in Python** (no LangChain, LlamaIndex, or vector DB wrappers).

## Roadmap

- [x] **Step 1 (`chunking.py`)** — Fixed-size vs overlapping vs heading-aware chunking
- [x] **Step 2 (`bm25.py`)** — Sparse lexical search (BM25) from scratch (`k1`, `b`, IDF)
- [x] **Step 3 (`vector_search.py`)** — Dense embeddings (Ollama `/api/embed`) + cosine similarity
- [x] **Step 4 (`fusion_rerank.py`)** — Reciprocal Rank Fusion (RRF) + lightweight LLM reranker
- [x] **Step 5 (`eval_rag.py`)** — Recall@k, MRR, grounded generation & faithfulness checks

## Quickstart

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
python -m hybrid_rag.chunking --save
python -m hybrid_rag.bm25 --save
ollama pull nomic-embed-text
python -m hybrid_rag.vector_search --save
python -m hybrid_rag.fusion_rerank --save
python -m hybrid_rag.fusion_rerank --rerank --save
python -m hybrid_rag.eval_rag --generate --save
```
