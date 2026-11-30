# 3GPP 5G RAG Chatbot

> ⚠️ Temporary README. It will be updated as the project progresses.

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about 5G in English, grounded in the 3GPP Release 18 specifications, with citations (spec + section).

Mini-project for *Futurs Réseaux Mobiles*, RT5, INSAT (2026/2027). Team: Hanine, Farah.

## Documentation

| Document | What it is |
|---|---|
| [`docs/Projet-Contrôle_Continu-5G.pdf`](docs/Projet-Contrôle_Continu-5G.pdf) | The project brief (in French): requirements, test set, metrics, grading |
| [`docs/BEFORE_WE_START.md`](docs/BEFORE_WE_START.md) | Background to read first: 5G and RAG basics, where things are in the specs, papers to read, tools, day-1 decisions, traps |
| [`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md) | Who does what, what can run in parallel, the data formats (contracts), parsing/chunking rules, project rules |

## Corpus

| Spec | Title | Version | File |
|------|-------|---------|------|
| TS 23.501 (Stage 2) | System architecture for the 5G System (5GS) | V18.12.0 (Rel-18) | `Data/23501-ic0.zip` |
| TS 24.501 (Stage 3) | Non-Access-Stratum (NAS) protocol for 5GS | V18.14.0 (Rel-18) | `Data/24501-ie0.zip` |

Source: <https://www.3gpp.org/ftp/Specs/archive/>

## Reference papers (`Data/`)

- `2005.11401v4.pdf`: Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*
- `2309.15217v2.pdf`: Es et al. (2023), *RAGAS: Automated Evaluation of Retrieval Augmented Generation*
- `2402.03216v5.pdf`: Chen et al. (2024), *BGE M3-Embedding*
- `foundations_bm25_review.pdf`: Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*

## Installation

Requires Python 3.12.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

All commands run from the project root, inside `.venv`.

**1. Parsing**: `Data/*.zip` → `artifacts/parsed/ts_23501.json`, `artifacts/parsed/ts_24501.json`

```bash
python -m src.rag.parsing
```

**2. Chunking**: parsed specs → `artifacts/chunks/chunks.jsonl` (5,051 chunks)

```bash
python -m src.rag.chunking
```

To regenerate the chunk sample used by the other modules:

```bash
python -m src.rag.chunking --input tests/fixtures/parsed_sample_ts23501.json tests/fixtures/parsed_sample_ts24501.json --output tests/fixtures/chunks_sample.jsonl
```

**3. Indexing**: chunks → `artifacts/index/` (Chroma vector database + BM25 index)

```bash
python -m src.rag.indexing
```

The first run downloads the embedding model (`BAAI/bge-base-en-v1.5`, ~440 MB) and embeds all chunks on the CPU.

**4. Retrieval**: hybrid search (vector + BM25, fused with RRF). Each part can be switched off:

```bash
python -m src.rag.retrieval "What does cause #9 mean in 5GMM?"
python -m src.rag.retrieval "What does cause #9 mean in 5GMM?" --no-hybrid --no-rerank --no-routing
```

From code: `from src.rag.retrieval import retrieve` then `retrieve(question, k=5, hybrid=True, rerank=True, routing=True)`. Routing and reranking are skipped (with a warning) until `src/rag/routing.py` and `src/rag/reranking.py` exist.

**Tests**

```bash
python -m pytest
```

## Status

- [x] Corpus downloaded (TS 23.501 V18.12.0, TS 24.501 V18.14.0)
- [x] Parsing: 1,062 + 1,331 sections, 54 + 541 tables
- [x] Chunking: 1,772 + 3,279 chunks, all ≤ 350 words
- [ ] Test set + routing
- [x] Indexing + hybrid retrieval: 5,051 chunks indexed (bge-base-en-v1.5 + BM25)
