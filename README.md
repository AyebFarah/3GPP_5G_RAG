# 3GPP 5G RAG Chatbot

> ⚠️ Temporary README. It will be updated as the project progresses.

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about 5G in English, grounded in the 3GPP Release 18 specifications, with citations (spec + section).

Mini-project for *Futurs Réseaux Mobiles*, RT5, INSAT (2026/2027). Brief: `Projet-Contrôle_Continu-5G.pdf`.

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

## Status

- [x] Corpus downloaded (TS 23.501 V18.12.0, TS 24.501 V18.14.0)
