# Before We Start

What we both need to know, read, install and decide **before writing any code**.
Who does what and the formats we use are in `PROJECT_PLAN.md`. This file is the background.

Contents:
1. How the project is graded
2. 5G: the minimum we need to know
3. The two specs: where things are
4. What is NOT in our corpus
5. RAG: the minimum we need to know
6. What to read in `Data/`
7. Tools and skills
8. Decisions to make together on day 1
9. Traps to avoid
10. Day-1 checklist

---

## 1. How the project is graded

From the brief (`Projet-Contrôle_Continu-5G.pdf`):

| Criterion | What they look at |
|---|---|
| Corpus and ingestion | Documented version, parsing, structural chunking, metadata (spec, release, section, title) |
| Indexing and retrieval | Embeddings, vector database, hybrid search (vector + BM25), reranking, routing by spec |
| Generation | Prompt, English answers grounded in the context, citations (spec + section), explicit refusal |
| Interface | Working app, sources displayed |
| Evaluation | Test set (28–33 questions), retrieval and generation metrics, with/without each component |
| Presentation and README | Clarity, justified choices, analysis of results, limits, future work, install instructions |
| Code quality | Structure, readability, reproducibility |

**Penalised:** any invented information and any wrong citation. A correct refusal is better than a wrong answer.

---

## 2. 5G: the minimum we need to know

We don't need to be 5G experts, but we must be able to **write the test set** and **judge whether an answer is right**.

### 2.1 The big picture

```
  UE  ───radio───  (R)AN (gNB)  ───N2 (control)───  AMF ── SMF ── PCF, UDM, AUSF, NRF, NSSF...
 (phone)                         ───N3 (user data)──  UPF ─── N6 ─── Data Network (Internet)

  NAS signalling (TS 24.501) goes UE ⇄ AMF (and UE ⇄ SMF through the AMF),
  passing transparently through the gNB.
```

- **Control plane** = signalling (who you are, what you are allowed to do, setting up sessions).
- **User plane** = the actual data (web, video…), carried by the UPF.
- The core is a set of **Network Functions (NFs)** that talk to each other through services (Service-Based Architecture).

| NF | One-line role |
|---|---|
| AMF | Registration, connection and mobility of the UE; end point of NAS |
| SMF | Creates and manages PDU sessions, picks the UPF |
| UPF | Forwards user data |
| AUSF / UDM | Authentication / subscriber data |
| PCF | Policy (QoS, charging rules) |
| NRF | Directory of NFs (discovery) |
| NSSF | Network slice selection |

### 2.2 Two procedures to really understand

Most test questions will touch these two.

**Registration** (the UE attaches to the network), between UE and AMF:
1. UE → AMF: `REGISTRATION REQUEST`
2. Optional: `IDENTITY REQUEST` / `IDENTITY RESPONSE`
3. Authentication: `AUTHENTICATION REQUEST` / `AUTHENTICATION RESPONSE`
4. NAS security: `SECURITY MODE COMMAND` / `SECURITY MODE COMPLETE`
5. AMF → UE: `REGISTRATION ACCEPT` (or `REGISTRATION REJECT` with a 5GMM cause)
6. UE → AMF: `REGISTRATION COMPLETE` (when required)

**PDU session establishment** (the UE gets a data connection), UE ⇄ SMF through the AMF:
1. UE → AMF: `UL NAS TRANSPORT` carrying `PDU SESSION ESTABLISHMENT REQUEST`
2. AMF forwards to the SMF, which sets up the UPF
3. SMF → UE (via AMF, in `DL NAS TRANSPORT`): `PDU SESSION ESTABLISHMENT ACCEPT` (or `REJECT` with a 5GSM cause)

### 2.3 Other words that will come up

| Term | Meaning |
|---|---|
| RM / CM states | Registration Management (registered or not) and Connection Management (idle or connected) states of the UE |
| PDU session | A data connection between the UE and a data network |
| QoS flow | The finest level of QoS treatment inside a PDU session (identified by a QFI) |
| Network slice / S-NSSAI | A logical network tailored for a use case; S-NSSAI identifies a slice |
| DNN | Data Network Name (like an APN in 4G) |
| SUPI / SUCI / 5G-GUTI | Permanent identity / its concealed (encrypted) form / temporary identity |
| 5GMM / 5GSM cause | Number explaining why a mobility / session request failed |
| Txxxx timers | NAS timers, e.g. T3510 (UE side, registration) |

---

## 3. The two specs: where things are

Measured on our `.docx` files (TS 23.501 V18.12.0, TS 24.501 V18.14.0).

### TS 23.501: System architecture (Stage 2): the "what" and "why"

| Clause | Content |
|---|---|
| 3 | Definitions and abbreviations |
| 4 | Architecture model: §4.2.3 non-roaming architecture, §4.2.7 reference points (N1, N2, N3…) |
| 5 | High level features (the biggest part): §5.3 registration and connection management (§5.3.2 RM, §5.3.3 CM), §5.6 session management, §5.7 QoS model, §5.9 identifiers, §5.10 security aspects, §5.15 network slicing, and many features up to §5.47 |
| 6 | Network functions: §6.2.1 AMF, §6.2.2 SMF, §6.2.3 UPF… |
| 7 | NF services |
| 8 | Control and user plane protocol stacks |
| Annex A–Q | Informative/normative annexes (Annex R = change history, skipped) |

### TS 24.501: NAS protocol (Stage 3): the "exactly how"

| Clause | Content |
|---|---|
| 4 | General: §4.4 NAS security |
| 5 | 5GMM procedures: §5.1.3 5GMM states, §5.4.1 authentication, §5.4.2 security mode control, §5.5.1 registration (§5.5.1.2 initial registration), §5.5.2 de-registration, §5.6 connection management |
| 6 | 5GSM procedures: §6.4.1 UE-requested PDU session establishment |
| 7 | Handling of unknown or erroneous messages |
| 8 | Message contents: §8.2 5GMM messages (§8.2.6 REGISTRATION REQUEST, §8.2.7 REGISTRATION ACCEPT…), §8.3 5GSM messages (§8.3.1 PDU SESSION ESTABLISHMENT REQUEST…) |
| 9 | Message format and IE coding: §9.11.3.2 5GMM cause, §9.11.4.2 5GSM cause |
| 10 | Timers: §10.2 5GMM timers, §10.3 5GSM timers |
| Annex A / B | Cause values for 5GMM / 5GSM, explained |
| Annex C / D | Storage of 5GMM information / UE policy delivery service (Annex F = change history, skipped) |

Tip: for any NAS question, the usual path is **procedure (clause 5/6) → message content (clause 8) → IE coding (clause 9) → timers (clause 10) / causes (Annex A/B)**.

---

## 4. What is NOT in our corpus

This matters for the test set, the out-of-corpus questions and the refusal.

| Topic | Where it actually lives | In our corpus? |
|---|---|---|
| Step-by-step call flows (e.g. the full registration flow with all NFs) | TS 23.502 | ❌ (23.501 often just says "see TS 23.502") |
| Detailed security algorithms and key hierarchy | TS 33.501 | ❌ (only NAS security handling in 24.501 §4.4 / §5.4, overview in 23.501 §5.10) |
| Radio layer (NR physical layer, bandwidths, RRC) | TS 38.xxx | ❌ |
| 4G / EPC details | TS 23.401, TS 24.301 | ❌ (only interworking mentions) |
| Other releases (Rel-17, Rel-19) | other versions | ❌ |

Consequences:
- A **cross-spec question** must be answerable from 23.501 + 24.501 only. Check it in the text before adding it.
- An **out-of-corpus question** must really be absent: search both `.docx` for its key words before adding it, because 23.501 mentions many topics briefly.
- The bot may know the answer from its training. **It must still refuse** if the passages don't contain it.

---

## 5. RAG: the minimum we need to know

| Idea | Why it matters for us |
|---|---|
| The LLM must answer **only from the retrieved passages** | It is the only way to avoid hallucinations and to cite correctly |
| **Retrieval quality limits everything** | If the right section is not retrieved, the best prompt can't save the answer. That's why recall@k is measured first |
| **Chunk size is a trade-off** | Too big = noisy and over the embedding limit; too small = loses context. Cutting along sections keeps meaning and gives the citation for free |
| **Embeddings vs BM25** | Embeddings understand meaning ("why can't the phone register?"); BM25 matches exact terms (`T3510`, `#9`, `REGISTRATION REJECT`). 3GPP text is full of exact terms, so we need both |
| **Fusion (RRF)** | Merges the two ranked lists using only the ranks: score = Σ 1 / (60 + rank). No score scaling needed |
| **Reranker** | Slower but more accurate: reads question and passage together. Used on ~50 candidates, not on the whole corpus |
| **Routing** | Searching only the right spec removes noise (e.g. a cause-code question should not get architecture passages) |
| **Context window** | The LLM can only read a limited amount of text, so we send the top ~5 chunks, not everything |
| **Refusal** | The prompt must say: if the passages don't contain the answer, reply exactly with the refusal sentence |

---

## 6. What to read in `Data/`

| File | Paper | Read | Useful for |
|---|---|---|---|
| `2005.11401v4.pdf` | Lewis et al. 2020, *RAG* | Abstract, introduction, figure 1 | Explaining RAG in the presentation (both) |
| `foundations_bm25_review.pdf` | Robertson & Zaragoza 2009, *BM25 and beyond* | The BM25 formula and the role of `k1` and `b` | BM25 + hybrid (Hanine) |
| `2402.03216v5.pdf` | Chen et al. 2024, *BGE M3-Embedding* | Abstract and introduction (dense, sparse, multi-vector; multilingual) | Choice of embedding model, FR bonus (Hanine) |
| `2309.15217v2.pdf` | Es et al. 2023, *RAGAS* | Definitions of faithfulness, answer relevance, context relevance | Generation evaluation (Farah), retrieval evaluation (Hanine) |

---

## 7. Tools and skills

### 7.1 Both of us

| Skill | Minimum to know |
|---|---|
| Python virtual environment | `python -m venv .venv`, activate it, `pip install -r requirements.txt` |
| Git + GitHub | pull, commit, push (we both work directly on `main`) |
| JSON / JSONL | JSON = one object per file; JSONL = one JSON object **per line** (easy to stream and append) |
| Reading the specs | Open the `.docx` in Word and use the navigation pane to jump to a section number |

### 7.2 Per task

| Who | Task | Learn before starting |
|---|---|---|
| Farah | T1 Parsing | A `.docx` is a zip of XML files. The text is in `word/document.xml`: paragraphs are `<w:p>`, tables `<w:tbl>`, rows `<w:tr>`, cells `<w:tc>`, text `<w:t>`, tabs `<w:tab/>`, style `<w:pPr><w:pStyle w:val="Heading3"/>`. Unzip one and look at it. Python: `zipfile` + `xml.etree.ElementTree`, or `python-docx` |
| Hanine | H1 Chunking | Splitting text by words/paragraphs, overlap, writing JSONL |
| Farah | T2 Test set + routing | Reading the specs; simple keyword rules (regex) and/or asking an LLM to classify |
| Hanine | H2 Indexing + hybrid | `sentence-transformers` (embeddings), a vector database (e.g. Chroma or FAISS), `rank_bm25`, RRF |
| Farah | T3 Reranker + generation | `sentence-transformers` `CrossEncoder`; calling an LLM (API or local with Ollama); prompt writing |
| Hanine | H3 Retrieval eval | Recall@k, MRR, `pandas` to build the tables |
| Farah | T4 Generation eval + app | RAGAS ideas (or an LLM-as-judge prompt), Streamlit or Gradio |

---

## 8. Decisions to make together on day 1

These go in `src/rag/config.py` and in the README ("Technical choices").

| Decision | Options | Trade-off |
|---|---|---|
| **LLM** | API model (Claude, GPT…) vs local (Ollama: Llama, Qwen, Mistral…) | API: better at following "cite / refuse" rules, needs a key and costs a little. Local: free and offline, but slower and follows instructions less well. Comparing both is a bonus |
| **Embedding model** | English model (e.g. `bge-base-en-v1.5`, `all-MiniLM-L6-v2`) vs `bge-m3` | The brief asks for an English model. `bge-m3` is only needed for the French-questions bonus |
| **Vector database** | Chroma vs FAISS | Chroma stores metadata and filters by `spec` directly, which makes routing easy. FAISS is faster but has no metadata filters |
| **Reranker** | e.g. `bge-reranker-base`, `bge-reranker-v2-m3`, `ms-marco-MiniLM` | Bigger = better but slower on CPU |
| **UI** | Streamlit vs Gradio | Both are quick; Streamlit is easier to lay out sources next to the answer |
| **Where code lives** | GitHub repo | Already created; we both push to `main` |

Hardware: the corpus gives a few thousand chunks. Embedding them on a laptop CPU takes minutes, not hours. A GPU helps but is not required. A local LLM needs enough RAM (8 GB+ for a small model).

---

## 9. Traps to avoid

1. **Section numbers must match exactly** between the chunks and the test set (`4.2.5a`, `A.1`, `Annex A`). One mismatch = a correct result counted as wrong.
2. **The table of contents** at the start of each `.docx` repeats every heading. If it is not skipped, every search hits the TOC.
3. **Change history annexes** (23.501 Annex R, 24.501 Annex F) are huge revision logs that pollute search results.
4. **Writing reference answers from memory or with ChatGPT.** Always copy from the spec text, because the bot is judged against these.
5. **The refusal sentence must be exact.** One constant in `config.py`, never retyped.
6. **Citing a section the bot did not receive.** The prompt must only allow citing the passages it was given.
7. **Tuning on the test set.** Once evaluation starts, the test set is frozen.
8. **Mixing versions.** Always Rel-18, TS 23.501 V18.12.0 and TS 24.501 V18.14.0. Write them in the README.
9. **The broken `docx` package** in the global Python on Hanine's PC. Always work inside `.venv`.
10. **Big sections**: some sections are over 20,000 words (e.g. 24.501 §5.5.1.3.4). They must be split, never embedded whole.

---

## 10. Day-1 checklist

- [ ] Both read this file and `PROJECT_PLAN.md`
- [ ] Both skim the brief again (§1 above)
- [ ] Each opens both specs in Word and finds: §5.5.1.2 (24.501), §9.11.3.2 (24.501), §5.15 (23.501), §6.2.1 (23.501)
- [ ] GitHub repo created, both have access
- [ ] `.venv` created on both PCs, `requirements.txt` started
- [ ] Day-1 decisions taken (§8) and written in `config.py`
- [ ] Contracts in `PROJECT_PLAN.md` §5 confirmed
- [ ] Fixtures written: `parsed_sample_ts2350*.json` (Farah), `chunks_sample.jsonl` (Hanine), `testset_sample.json` (Farah), `answer_sample.json` (Farah)
- [ ] Both can clone the repo and push to `main`
