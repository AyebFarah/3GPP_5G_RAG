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

**1. Parsing (T1)**: `Data/*.zip` → `artifacts/parsed/ts_23501.json`, `artifacts/parsed/ts_24501.json`

```bash
python -m src.rag.parsing
```

**2. Chunking (H1)**: parsed specs → `artifacts/chunks/chunks.jsonl` (5,051 chunks)

```bash
python -m src.rag.chunking
```

To regenerate the chunk sample used by the other modules:

```bash
python -m src.rag.chunking --input tests/fixtures/parsed_sample_ts23501.json tests/fixtures/parsed_sample_ts24501.json --output tests/fixtures/chunks_sample.jsonl
```

**Tests**

```bash
python -m pytest
```

## Status

- [x] Corpus downloaded (TS 23.501 V18.12.0, TS 24.501 V18.14.0)
- [x] T1 Parsing (Farah): 1,062 + 1,331 sections, 54 + 541 tables
- [x] H1 Chunking (Hanine): 1,772 + 3,279 chunks, all ≤ 350 words
- [ ] T2 Test set + routing (Farah): sample test set done
- [ ] H2 Indexing + hybrid retrieval (Hanine)
