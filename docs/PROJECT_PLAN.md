# Project Plan: 3GPP 5G RAG Chatbot

Brief: [`Projet-Contrôle_Continu-5G.pdf`](Projet-Contrôle_Continu-5G.pdf) (*Futurs Réseaux Mobiles*, RT5, INSAT 2026/2027)

Contents:
1. What we are building
2. Basic concepts
3. Work split (two parallel tracks, 50 / 50)
4. What each of us can do now and what we must wait for
5. Contracts (formats we both obey)
6. What we found in the specs (and the parsing/chunking rules that follow)
7. Project rules (repo, code, git, evaluation, definition of done)

---

## 1. What we are building

We are building a chatbot that answers questions about 5G **in English**. It uses only two official 3GPP specifications (Release 18) and must:

- **cite** its sources (spec + section), for example `[TS 24.501 §9.11.3.2]`
- **refuse** when the answer is not in the documents, using exactly this sentence: *"I could not find this information in the documents"*
- be **evaluated** on a test set of 28–33 questions

Anything made up and any wrong citation costs points.

| Spec | Title | Version | File |
|------|-------|---------|------|
| TS 23.501 (Stage 2) | System architecture for the 5G System (5GS) | V18.12.0 (Rel-18) | `Data/23501-ic0.zip` |
| TS 24.501 (Stage 3) | Non-Access-Stratum (NAS) protocol for 5GS | V18.14.0 (Rel-18) | `Data/24501-ie0.zip` |

---

## 2. Basic concepts

### 2.1 The 5G side

| Concept | Meaning |
|---|---|
| **3GPP** | The organisation that writes the mobile network standards (4G, 5G…). Its documents are called **TS** (Technical Specifications). |
| **Release 18 (Rel-18)** | A version of the 5G standard. Each TS has a version number inside a release, e.g. V18.12.0. |
| **Clause / section** | A TS is a tree of numbered sections (`5`, `5.5`, `5.5.1`, `5.5.1.2`…). Annexes use letters (`Annex A`, `A.1`…). We cite these numbers. |
| **Stage 2 / Stage 3** | Stage 2 says *what* happens and why (architecture, procedures). Stage 3 says *exactly how* it happens (bits, messages, timers). |
| **TS 23.501** (Stage 2) | 5G system architecture: network functions, reference points, mobility, sessions, QoS, network slicing. |
| **TS 24.501** (Stage 3) | The NAS protocol: the messages exchanged between the phone and the core network. |
| **UE** | User Equipment, i.e. the phone. |
| **5G Core (5GC)** | The "brain" of the network, made of **Network Functions (NFs)**. |
| **AMF** | Access and Mobility Management Function: handles registration, connection and mobility of the UE. |
| **SMF** | Session Management Function: creates and manages data sessions (PDU sessions). |
| **UPF** | User Plane Function: forwards the user's actual data traffic. |
| **NAS** | Non-Access Stratum: signalling between the UE and the core (AMF/SMF), carried transparently through the radio. |
| **5GMM** | 5G Mobility Management: NAS messages for registration, authentication, mobility (UE ↔ AMF). |
| **5GSM** | 5G Session Management: NAS messages for PDU sessions (UE ↔ SMF, relayed by the AMF). |
| **Cause code** | A number in a NAS message that explains why something was rejected, e.g. 5GMM cause #9 "UE identity cannot be derived by the network" (TS 24.501 §9.11.3.2 and Annex A.1). |
| **IE** | Information Element: a field inside a NAS message. |
| **Timer** | A NAS timer (e.g. T3510) that limits how long the UE or network waits for a response (TS 24.501 §10.2 and §10.3). |

Why use both specs: a question like *"Describe the registration procedure and the NAS messages exchanged with the AMF"* needs the **why/flow** from 23.501 and the **exact messages** from 24.501.

### 2.2 The AI side

| Concept | Meaning |
|---|---|
| **LLM** | Large Language Model (GPT, Claude, Llama…). It generates text, but it can **hallucinate**, i.e. confidently invent facts. |
| **RAG** | Retrieval-Augmented Generation. **Step 1:** find the relevant passages in our documents. **Step 2:** give them to the LLM and tell it to answer *only* from them. |
| **Parsing** | Reading the `.docx` and pulling out clean text with its structure (headings, section numbers, tables). |
| **Chunking** | Cutting the document into small pieces (chunks) that can be retrieved. **Structural chunking** cuts along the section boundaries of the spec instead of every N characters, so each chunk belongs to one section. |
| **Metadata** | Labels attached to each chunk: `spec`, `release`, `section`, `title`. They are what lets us cite sources. |
| **Embedding** | A model turns a text into a vector (a list of numbers). Texts with similar meaning get vectors that are close together. |
| **Vector database** | Stores the embeddings of all chunks and quickly finds the ones closest to the question's embedding (**semantic search**). |
| **BM25** | Classic **keyword** search, which scores chunks by shared words weighted by rarity. Very good for exact terms like `T3510`, `cause #9`, `REGISTRATION REQUEST`, which embeddings often miss. |
| **Hybrid search** | Vector search + BM25, with the two result lists merged (e.g. **RRF**, Reciprocal Rank Fusion). This gives the best of meaning and exact keywords. |
| **Reranker** | A second, more precise model (cross-encoder) that reads *question + chunk* together and re-scores the top ~50 candidates to keep the best ~5. |
| **Query routing** | Deciding which spec(s) to search: an architecture question goes to 23.501, a NAS message/cause/timer question goes to 24.501, a mixed question goes to both. |
| **Top-k** | The k best chunks returned by retrieval. |
| **Recall@k** | The % of questions where the correct section is in the top-k results. |
| **MRR** | Mean Reciprocal Rank: if the correct section is ranked 1st the score is 1, 2nd is 0.5, 3rd is 0.33… averaged over the questions. |
| **Faithfulness** | Whether the answer only says things that are in the retrieved context (no hallucination). |
| **Ablation** | Turning one component off (hybrid, reranker, routing) to measure how much it actually helps. |
| **Fixture / mock** | A small fake input or fake function with the agreed format, used to build and test a module before the real one is ready. |

### 2.3 Pipeline

```
 .docx ─► Parsing ─► Structural chunking + metadata ─► Embeddings ─► Vector DB
                                                   └─► BM25 index
 Question ─► Routing ─► Hybrid search ─► Reranker ─► top-k chunks ─► LLM ─► Answer + citations
                                                                        ▲
                                                           Prompt (grounding, citations, refusal)
```

---

## 3. Work split: two parallel tracks, 50 / 50

We work **at the same time**, each on our own track, and only meet at a few **sync points** (§4.2). Each of us owns core parts of the system **and evaluates what they built**.

> Not counted in the split, done together on day 1: shared setup (repo, environment, dependencies, API keys, LLM choice, `config.py`), the contracts in §5 with their fixtures, and the presentation (each of us presents our own parts).

### Hanine: the search engine (50%)

| ID | Task | Weight | Main files |
|:--:|------|:------:|------------|
| H1 | **Structural chunking + metadata** for both specs (rules in §6.3) | 17% | `src/rag/chunking.py` |
| H2 | **Indexing + hybrid retrieval**: English embeddings + vector database, BM25, RRF fusion, `retrieve()` with on/off switches, router and reranker plugged in | 23% | `src/rag/indexing.py`, `src/rag/retrieval.py` |
| H3 | **Retrieval evaluation**: recall@k and MRR, comparison table over the 5 configs (§7.5) | 10% | `eval/eval_retrieval.py` |

### Farah: the layers around it and the answers (50%)

| ID | Task | Weight | Main files |
|:--:|------|:------:|------------|
| T1 | **Parsing** of both `.docx` into structured JSON (rules in §6.2) | 10% | `src/rag/parsing.py` |
| T2 | **Test set + query routing**: 28–33 questions with expected sections; `route()` sending each question to 23.501 / 24.501 / both, checked against the test set | 13% | `eval/testset.json`, `src/rag/routing.py` |
| T3 | **Reranker + generation**: cross-encoder `rerank()`; prompt + LLM call with citations and the exact refusal | 17% | `src/rag/reranking.py`, `src/rag/generation.py` |
| T4 | **Generation evaluation + demo app**: faithfulness, answer correctness, citation correctness, refusal accuracy; chat UI showing the sources | 10% | `eval/eval_generation.py`, `src/app/` |

**Bonus** (TS 23.502/33.501, multi-release, FR→EN with bge-m3, comparing LLMs and embedding models): only if time allows, split later.

---

## 4. What each of us can do now and what we must wait for

### 4.1 Per task

| Task | Who | Start on day 1? | Works with until the real input is ready | Must wait for |
|---|---|:---:|---|---|
| T1 Parsing | Farah | ✅ | Needs nothing | Nothing |
| H1 Chunking | Hanine | ⚠️ Partly | `tests/fixtures/parsed_sample_ts2350*.json` (real sections, including tables, a duplicate number and an annex) | **T1 done** to run on the real specs. *This is the only real wait.* |
| T2 Test set | Farah | ✅ | Section numbers read from the specs' own table of contents | Nothing (final check against the chunks at S2) |
| T2 Routing | Farah | ✅ | Only needs question text | Nothing |
| H2 Indexing + hybrid | Hanine | After H1 | `chunks_sample.jsonl` for writing the code | **H1 done** for the real index. Router and reranker plug in later through the flags |
| T3 Reranker | Farah | ✅ | `chunks_sample.jsonl` | **H2 done** to plug into `retrieve()` |
| T3 Generation | Farah | ✅ | Hand-picked chunks from `chunks_sample.jsonl` | **H2 + reranker done** for end-to-end runs |
| H3 Retrieval eval | Hanine | ✅ | Fake `retrieve()` returning sample chunks + draft test set | **T2 + H2 + reranker done** for real numbers |
| T4 Generation eval | Farah | ✅ | `answer_sample.json` | **T3 done** end to end |
| T4 Demo app | Farah | ✅ | `answer_sample.json` | **T3 done** to connect the real pipeline |

### 4.2 Timeline and sync points

```
Day 1      Both: setup + contracts (§5) + fixtures
           │
Hanine:    H1 chunking (on fixture) ──S1──► H1 real ──S2──► H2 index + hybrid ──S3──► H3 retrieval eval ──S4
Farah:     T1 parsing ──────────────S1──► T2 test set + routing ──S2──► T3 reranker + generation ──S3──► T4 eval + demo ──S4
```

| Sync | When | What happens |
|:---:|---|---|
| **S1** | T1 done | Hanine runs chunking on the real parsed specs |
| **S2** | H1 done | Farah switches to real chunks and checks that every test set section exists in the chunks |
| **S3** | H2 + routing + reranker done | Router and reranker plugged into `retrieve()`; first end-to-end answer |
| **S4** | Everything connected | Both run the final evaluations, fill the results tables, prepare the presentation |

At each sync point: a short call, both push to `main`, and a check that `main` runs end to end.

---

## 5. Contracts (formats we both obey)

The field names and types below are the contract; the values in the examples only show the shape and are not copied from the specs.

These formats are **fixed on day 1**. Changing one needs: (1) both of us agree, (2) this file, the fixture and the code are updated **in the same commit**.

The **producer** of each format writes its fixture in `tests/fixtures/` on day 1, so the consumer can start immediately:

| Fixture | Written by | Used by |
|---|---|---|
| `parsed_sample.json` (Farah, `python -m src.rag.parsing --sample …`); `parsed_sample_ts23501.json`, `parsed_sample_ts24501.json` (sections picked from the parser's output for the chunking tests) | Farah | Hanine (H1) |
| `chunks_sample.jsonl` (made with `python -m src.rag.chunking`, see README) | Hanine | Farah (T2, T3), Hanine (H2) |
| `testset_sample.json` (5 questions) | Farah | Hanine (H3) |
| `answer_sample.json` | Farah | Farah (T4) |

### 5.1 Naming

| Item | Format | Example |
|---|---|---|
| `spec` | `"TS 23.501"` / `"TS 24.501"` | `"TS 24.501"` |
| `release` | `"Rel-18"` | `"Rel-18"` |
| `version` | `"18.12.0"` / `"18.14.0"` | `"18.14.0"` |
| `section` | Exactly the number in the heading, as a string. Annex top level: `"Annex A"`. Annex subsections as written: `"A.1"` | `"5.5.1.2.4"`, `"4.2.5a"`, `"Annex A"`, `"A.1"` |
| Citation in answers | `[<spec> §<section>]` | `[TS 24.501 §9.11.3.2]` |
| Refusal | Exactly `I could not find this information in the documents.`, stored once as the constant `REFUSAL` in `src/rag/config.py` | |

### 5.2 Parsed spec (T1 → H1): `artifacts/parsed/ts_23501.json`, `artifacts/parsed/ts_24501.json`

```json
{
  "spec": "TS 24.501",
  "release": "Rel-18",
  "version": "18.14.0",
  "source_file": "24501-ie0.docx",
  "sections": [
    {
      "section": "9.11.3.2",
      "title": "5GMM cause",
      "level": 4,
      "parent": "9.11.3",
      "order": 812,
      "blocks": [
        {"type": "paragraph", "text": "The purpose of the 5GMM cause information element is ..."},
        {"type": "list_item", "level": 1, "text": "..."},
        {"type": "note", "text": "NOTE: ..."},
        {"type": "table", "caption": "Table 9.11.3.2.1: 5GMM cause information element",
         "rows": [["header 1", "header 2"], ["cell", "cell"]]},
        {"type": "figure", "caption": "Figure 9.11.3.2.1: ..."}
      ]
    }
  ]
}
```

- `type` is one of `paragraph`, `list_item`, `note`, `editors_note`, `table`, `figure`, `code`.
- `order` is the position of the section in the document (0, 1, 2…). It keeps duplicate section numbers distinct.
- `rows[0]` is the table header. `caption` may be `""` if the table has none.

### 5.3 Chunk (H1 → H2, T2, T3): `artifacts/chunks/chunks.jsonl` (one JSON object per line)

```json
{
  "chunk_id": "TS24.501_9.11.3.2_0",
  "spec": "TS 24.501",
  "release": "Rel-18",
  "version": "18.14.0",
  "section": "9.11.3.2",
  "title": "5GMM cause",
  "section_path": ["9 General message format and information elements coding", "9.11 Information elements", "9.11.3 5GS mobility management (5GMM) information elements", "9.11.3.2 5GMM cause"],
  "type": "text",
  "part": 0,
  "n_parts": 2,
  "text": "[TS 24.501 §9.11.3.2 5GMM cause]\nThe purpose of the 5GMM cause information element is ...",
  "n_words": 212
}
```

- `chunk_id` = `<spec without space>_<section with spaces as ->_<part>`, e.g. `TS24.501_9.11.3.2_0`, `TS23.501_Annex-A_0`. It must be **unique**. If a section number appears twice (see §6.1), the second one gets `-dup<order>` after the section: `TS24.501_8.2.6.35-dup649_0`.
- `type` is `text` or `table`.
- `text` always starts with the header line `[<spec> §<section> <title>]` so both BM25 and the embedding see where the chunk comes from.

### 5.4 Test set (T2 → H3, T4): `eval/testset.json`

```json
[
  {
    "id": "S24-01",
    "question": "What does cause #9 mean in 5GMM?",
    "type": "simple",
    "expected": [{"spec": "TS 24.501", "section": "9.11.3.2"}, {"spec": "TS 24.501", "section": "A.1"}],
    "reference_answer": "Cause #9 'UE identity cannot be derived by the network' ...",
    "notes": ""
  }
]
```

- IDs: `S23-01…S23-10` (simple, 23.501), `S24-01…S24-10` (simple, 24.501), `X-01…X-10` (cross-spec, 5 to 10 of them), `O-01…O-03` (out-of-corpus).
- `type` is `simple`, `cross` or `out_of_corpus`. Out-of-corpus questions have `"expected": []`.
- `expected` lists **every** section that fully answers the question (a cause code is often in a table *and* an annex).
- `reference_answer` is written **from the spec text**, never from memory or from an LLM.

### 5.5 Function signatures

```python
# src/rag/routing.py (Farah)
def route(question: str) -> list[str]:
    """Returns the specs to search, e.g. ["TS 24.501"] or ["TS 23.501", "TS 24.501"]."""

# src/rag/reranking.py (Farah)
def rerank(question: str, chunks: list[dict], top_n: int) -> list[dict]:
    """Same chunk dicts, re-ordered, with an added "rerank_score". Returns top_n."""

# src/rag/retrieval.py (Hanine)
def retrieve(question: str, k: int = 5, *, hybrid: bool = True,
             rerank: bool = True, routing: bool = True) -> list[dict]:
    """Chunk dicts (§5.3) + "score" and "rank" (1 = best). Length k."""

# src/rag/generation.py (Farah)
def answer(question: str, chunks: list[dict]) -> dict:
    """Answer dict (§5.6)."""
```

### 5.6 Answer (T3 → T4, app): fixture `tests/fixtures/answer_sample.json`

```json
{
  "question": "What does cause #9 mean in 5GMM?",
  "answer": "Cause #9 means ... [TS 24.501 §9.11.3.2]",
  "refused": false,
  "citations": [{"spec": "TS 24.501", "section": "9.11.3.2", "chunk_id": "TS24.501_9.11.3.2_0"}],
  "context_chunk_ids": ["TS24.501_9.11.3.2_0", "TS24.501_A.1_0"],
  "model": "<llm name>",
  "config": {"hybrid": true, "rerank": true, "routing": true, "k": 5}
}
```

When `refused` is `true`, `answer` is exactly `REFUSAL` and `citations` is empty.

### 5.7 Results (H3, T4): `results/`

- `results/retrieval.csv`: `config, hybrid, rerank, routing, k, recall@1, recall@3, recall@5, recall@10, mrr, n_questions`
- `results/generation.csv`: `config, hybrid, rerank, routing, k, faithfulness, answer_correctness, citation_correctness, refusal_accuracy, n_questions`
- Per-question details: `results/retrieval_per_question.jsonl`, `results/generation_per_question.jsonl`
- The first 5 columns are identical in both files, so they can be joined into one final table.

---

## 6. What we found in the specs (and the parsing/chunking rules that follow)

### 6.1 Facts (measured on the `.docx` files)

| | TS 23.501 | TS 24.501 |
|---|---:|---:|
| Sections (headings) | 1081 | 1371 |
| Tables | 57 | 544 |
| Median section size | 161 words | 53 words |
| Sections > 800 words | 119 | 144 |
| Largest normal section | §5.6.7.1: 5,425 words (one big table) | §5.5.1.3.4: 24,545 words |
| Near-empty sections (< 5 words, heading only) | 219 | 250 |
| "Void" / "(moved)" sections | 17 | 40 |
| Duplicate section numbers | none | `8.2.6.35` appears twice |
| Change history annex (to skip) | Annex R: 16,218 words | Annex F: 30,288 words |

Structure:
- Headings use the Word styles `Heading1`…`Heading8` and `H6`. The heading text is **number + TAB + title** (e.g. `5.4.2⇥Security mode control procedure`).
- Annex top headings have **no tab**: `Annex A (informative):Cause values for 5GS mobility management`. Annex subsections are normal: `A.1⇥Causes related to UE identification`.
- Each document starts with a **table of contents** (styles `TOC1`…`TOC8`, 1,000+ lines). It repeats every heading and must be skipped.
- Other paragraph styles: `B1`…`B5` = bullet levels, `NO` = NOTE, `EditorsNote`, `TH` = table title, `TF` = figure title, `PL` = code/ASN.1, `EX`/`EW` = abbreviation list entries.
- **Table titles are in two places**: a `TH` paragraph just **before** the table (54/57 tables in 23.501, 240/544 in 24.501), or, for the ~300 bit-layout tables of 24.501 (how an IE is encoded), a `TF` "Figure …" paragraph just **after** the table.
- Real figures are images: only their `TF` caption carries text.
- The cause codes are both in a table (§9.11.3.2 for 5GMM, §9.11.4.2 for 5GSM) and in Annexes A and B. Timers are in §10.2 (5GMM) and §10.3 (5GSM).

### 6.2 Parsing rules (T1)

1. Read the `.docx` XML directly or with `python-docx`. Keep the original document order. A TAB inside a paragraph (`w:tab`) becomes a `\t`.
2. **Skip**: `TOC*` paragraphs, the Foreword, the change history annexes (23.501 Annex R, 24.501 Annex F), and sections whose title is `Void` or ends with `(moved)`.
3. Split headings on the first TAB into `section` and `title`. For `Annex X (...):Title`, use `section = "Annex X"` and the text after `:` as `title`.
4. `level` = number of dots + 1 for numbered sections (`5.4.2` → 3). `Annex X` → 1, `A.1` → 2.
5. Map styles to block types: `B1…B5` → `list_item` (with level 1–5), `NO` → `note`, `EditorsNote` → `editors_note`, `PL` → `code`, `TF` → `figure`, everything else → `paragraph`. Drop empty paragraphs.
6. Tables: keep every row as a list of cell strings. `caption` = the `TH` paragraph just before, otherwise the `TF` paragraph just after. A paragraph used as a caption is **not** also emitted as its own block.
7. Keep both copies of a duplicate section number; `order` tells them apart.
8. Log at the end: number of sections, tables and skipped sections per spec. They must roughly match §6.1.

### 6.3 Chunking rules (H1)

1. **Never cross a section boundary**: one section gives 1 or more chunks.
2. Sections with no own content (< 5 words, heading only) give **no chunk**; their title still appears in the children's `section_path`.
3. **Max 350 words per text chunk**, overlap 50 words. Split at paragraph boundaries first; only cut inside a paragraph if one paragraph alone is too long. A `note` stays with the paragraph before it. (350 words keeps a chunk under the 512-token input limit of the usual embedding models; if we pick a model with a different limit, we change it in `config.py` together.)
4. **Tables** become their own `table` chunk(s): caption + header row + rows, one row per line with ` | ` between cells. A big table is split by rows, **repeating the header row** in every part.
5. Every chunk starts with `[<spec> §<section> <title>]`.
6. Store `section_path` (all ancestor `section title` strings) for the UI, routing and debugging.
7. Log at the end: number of chunks per spec, min/median/max words, number of table chunks. Assert that all `chunk_id` are unique.
8. **Bit-coded values**: a table row that starts with bit cells gets its decimal value, e.g. `0 0 0 0 1 0 0 1 | UE identity…` becomes `00001001 (value 9) | UE identity…`. Without this, the cause table of §9.11.3.2 can never match a search for "cause #9".

---

## 7. Project rules

### 7.1 Repository layout

```
.
├── Data/                     # raw inputs: spec zips + reference papers (never modified)
├── artifacts/                # generated, NOT committed (gitignored)
│   ├── parsed/               #   T1 output
│   ├── chunks/               #   H1 output
│   └── index/                #   H2 output (vector DB + BM25)
├── src/
│   ├── rag/
│   │   ├── config.py         # shared: paths, model names, k, REFUSAL, seeds
│   │   ├── parsing.py        # T1
│   │   ├── chunking.py       # H1
│   │   ├── indexing.py       # H2
│   │   ├── retrieval.py      # H2
│   │   ├── routing.py        # T2
│   │   ├── reranking.py      # T3
│   │   └── generation.py     # T3
│   └── app/                  # T4 demo app
├── eval/
│   ├── testset.json          # T2
│   ├── eval_retrieval.py     # H3
│   └── eval_generation.py    # T4
├── results/                  # evaluation outputs (committed)
├── tests/
│   ├── fixtures/             # small sample files for every contract (§5)
│   └── test_*.py             # one smoke test per module
├── requirements.txt          # pinned versions
├── .env.example              # names of the API keys, no values
├── docs/                     # brief PDF, PROJECT_PLAN.md, BEFORE_WE_START.md
└── README.md
```

### 7.2 Code

- Python 3.12, inside a virtual environment (`.venv`). **Note:** the global Python on Hanine's PC has an old, broken package called `docx` that clashes with `python-docx`; using the venv avoids it.
- `requirements.txt` with **pinned versions** (`package==x.y.z`). Adding a dependency = tell the other person.
- **No hardcoded paths, model names or numbers** in modules: everything goes in `src/rag/config.py`.
- Every step runs from the project root with one command, e.g. `python -m src.rag.parsing`, and reads/writes only the files defined in §5.
- Type hints and a one-line docstring on every public function. Functions do one thing.
- Use `logging`, not `print`, in `src/`.
- Notebooks are allowed for exploring, in `notebooks/`, but nothing in `src/` imports from them.
- Fix random seeds; same input → same output.

### 7.3 Secrets and data

- API keys only in `.env` (gitignored). `.env.example` lists the variable names.
- Never commit `artifacts/`, `.venv/`, extracted `.docx`, or model weights.
- Never edit files in `Data/`.

### 7.4 Git

- We both commit directly to `main` (no branches, no pull requests).
- `git pull` before starting work and before pushing.
- Run `python -m pytest` before every push: `main` must always run (on fixtures at least).
- Small commits with clear messages: `T1: parse table captions`.
- Each of us only edits our own files (§7.1). Shared files (`config.py`, `requirements.txt`, the docs) are edited after telling the other person.
- Changing a contract (§5): the same commit updates the code, the fixture and this file.

### 7.5 Evaluation rules

- **Hit definition** (retrieval): a retrieved chunk is correct if its `spec` matches an expected entry **and** its `section` equals the expected section or is a subsection of it (`5.5.1.2.4` counts for expected `5.5.1.2`).
- Recall@k and MRR are computed on **simple + cross** questions only. Out-of-corpus questions are used only for `refusal_accuracy`.
- The 5 configurations, all run with the same test set, k and models:

| config | hybrid | rerank | routing |
|---|:---:|:---:|:---:|
| `vector_only` | ✗ | ✗ | ✗ |
| `full_no_hybrid` | ✗ | ✓ | ✓ |
| `full_no_rerank` | ✓ | ✗ | ✓ |
| `full_no_routing` | ✓ | ✓ | ✗ |
| `full` | ✓ | ✓ | ✓ |

- **Citation correctness**: a citation is correct if it points to a chunk that was in the context **and** that chunk supports the sentence it is attached to.
- The test set is **frozen** once evaluation starts. Do not tune the system on the test set answers; if a question has to be fixed, write it down in `notes`.
- Every number in the presentation must come from a file in `results/`.

### 7.6 Definition of done (for every task)

A task is done when:
1. It runs with one command from a clean clone (after setup).
2. It reads and writes exactly the formats in §5.
3. Its smoke test in `tests/` passes on the fixtures.
4. It is pushed to `main`, and the other person has run it once.
5. The README has a line on how to run it.
