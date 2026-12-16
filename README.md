# 3GPP 5G RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about 5G in English, grounded in the 3GPP Release 18 specifications, with citations (spec + section). When the answer is not in the documents, it replies: *"I could not find this information in the documents."*

Subject: *Future Mobile Networks* , RT5

Academic Year: 2026/2027

School: INSAT

Team: Hanine BEN AMOR , Farah Ayeb

## How it works

```
question → router → hybrid search (vector + BM25, RRF) → reranker → top 5 chunks → LLM → answer + citations
```

| Step | What it does | Code |
|---|---|---|
| Parsing | Reads the spec `.docx` files: sections, titles, tables | `src/rag/parsing.py` |
| Chunking | Splits sections into chunks of ≤ 350 words (50 words overlap); tables are separate chunks with their header repeated | `src/rag/chunking.py` |
| Indexing | `BAAI/bge-base-en-v1.5` embeddings in Chroma + a BM25 index | `src/rag/indexing.py` |
| Routing | Keyword clues (5GMM, NAS, T3xxx, cause #… → TS 24.501; architecture, QoS, slicing, UPF… → TS 23.501). Soft: both specs are always searched, the routed spec gets two extra rankings | `src/rag/routing.py` |
| Retrieval | Vector + BM25 rankings fused with Reciprocal Rank Fusion (k = 60) | `src/rag/retrieval.py` |
| Reranking | Cross-encoder `BAAI/bge-reranker-base` on the 60 best candidates; at most 2 chunks per section in the final top 5 | `src/rag/reranking.py` |
| Generation | `qwen2.5:3b` through Ollama (temperature 0); the answer must cite `[TS xx.xxx §x.x]`; citations are checked against the context, one retry if none is valid | `src/rag/generation.py`, `src/rag/llm.py` |
| Demo app | Streamlit chat showing the answer, its citations and the retrieved sources; hybrid / rerank / routing / k can be changed in the sidebar | `src/app/app.py` |

All settings are in `src/rag/config.py`.

**Retrieval** (one question, from the app to the top 5 chunks):

![Sequence diagram: retrieval](docs/figures/sequence_retrieval.png)

**Generation and citation check:**

![Sequence diagram: generation](docs/figures/sequence_generation.png)

## Documentation

| Document | What it is |
|---|---|
| [`docs/Projet-Contrôle_Continu-5G.pdf`](docs/Projet-Contrôle_Continu-5G.pdf) | The project brief (in French): requirements, test set, metrics, grading |
| [`presentation/3GPP_5G_RAG_presentation.pptx`](presentation/3GPP_5G_RAG_presentation.pptx) | Project presentation |

## Corpus

| Spec | Title | Version | File |
|------|-------|---------|------|
| TS 23.501 (Stage 2) | System architecture for the 5G System (5GS) | V18.12.0 (Rel-18) | `Data/23501-ic0.zip` |
| TS 24.501 (Stage 3) | Non-Access-Stratum (NAS) protocol for 5GS | V18.14.0 (Rel-18) | `Data/24501-ie0.zip` |

Source: <https://www.3gpp.org/ftp/Specs/archive/>

Reference papers in `Data/`: Lewis et al. 2020 (RAG), Es et al. 2023 (RAGAS), Chen et al. 2024 (BGE M3), Robertson & Zaragoza 2009 (BM25).

## Installation

Requires Python 3.12 and [Ollama](https://ollama.com).

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt

ollama pull qwen2.5:3b
```

## Usage

All commands run from the project root, inside `.venv`.

**1. Build the index** (once; the first run downloads the embedding model, ~440 MB, and embeds on the CPU)

```bash
python -m src.rag.parsing     # Data/*.zip -> artifacts/parsed/
python -m src.rag.chunking    # -> artifacts/chunks/chunks.jsonl (5,051 chunks)
python -m src.rag.indexing    # -> artifacts/index/ (Chroma + BM25)
```

**2. Start Ollama** (in another terminal, if it is not already running)

```bash
ollama serve
```

**3. Run the demo app**

```bash
streamlit run src/app/app.py
```

**Command line**

```bash
python -m src.rag.retrieval "What does cause #9 mean in 5GMM?"                                       # retrieved chunks only
python -m src.rag.retrieval "What does cause #9 mean in 5GMM?" --no-hybrid --no-rerank --no-routing   # without the components
python -m src.rag.pipeline "What does cause #9 mean in 5GMM?"                                        # full answer
```

**Evaluation**

```bash
python -m eval.eval_retrieval              # recall@k, MRR for each configuration -> results/retrieval.csv
python -m eval.run_generation              # answers the test set -> results/answers/
python -m eval.eval_generation --judge     # faithfulness, correctness, citations, refusals -> results/generation.csv
```

**Tests**

```bash
python -m pytest
```

## Results

Retrieval, 26 answerable questions of `eval/testset.json` (`results/retrieval.csv`):

| Configuration | Recall@1 | Recall@5 | MRR |
|---|---|---|---|
| Vector only | 0.500 | 0.808 | 0.625 |
| Full (hybrid + routing + rerank) | 0.577 | 0.923 | 0.730 |
| Full without hybrid | 0.577 | 0.962 | 0.744 |
| Full without routing | 0.615 | 0.923 | 0.749 |
| Full without rerank | 0.462 | 0.769 | 0.609 |

![Recall@5 per configuration](docs/figures/recall_at_5.png)

Generation, dev set of 8 questions (`results/generation_final_judge.csv`): citation correctness 0.857, refusal accuracy 1.0, false refusals 0, faithfulness 1.0, answer correctness 0.857 (judged by the same 3B model).

## Limitations

- Small test set (26 + 3 questions): differences of one question are 4 points.
- The LLM judge is the same small model as the generator.
- A 3B model sometimes cites the wrong section or misreads tables.
- Routing uses hand-written keyword rules.
- Figures in the specs are not indexed.
