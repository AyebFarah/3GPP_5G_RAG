# Speech: 3GPP 5G RAG Assistant

Target length: about 20 minutes for the 21 slides, plus 5 to 7 minutes of live demo and questions.
Split the slides between the two of you as you prefer; a natural cut is slides 1 to 10 and slides 11 to 21.

---

## 1. Title

Good morning. We are Hanine and Farah, RT5. Our project is a RAG chatbot that answers questions about 5G
using two 3GPP Release 18 specifications, TS 23.501 and TS 24.501. Every answer cites the specification and
the section it comes from.

## 2. Agenda

We start with the context and the corpus, then the architecture with two sequence diagrams, then each
component: retrieval and generation. After that, our technical choices, the evaluation and its results, the
problems we solved, the limitations, and we finish with a live demo.

## 3. Context & objectives

The two specifications run to more than a thousand pages. TS 23.501 explains the architecture: network
functions, mobility, sessions, QoS, slicing. TS 24.501 specifies the NAS protocol: 5GMM and 5GSM messages,
information elements, timers and cause values.

Searching them by hand is slow. An LLM used alone can invent technical details, which is not acceptable in a
normative domain. RAG reduces this risk: the model answers only from passages extracted from the documents,
and cites them.

Our goals: answer in English, only from the corpus, cite spec and section, refuse with the exact sentence
"I could not find this information in the documents" when the corpus has no answer, and measure everything
on a test set.

## 4. Corpus

We use exactly the versions of the brief: TS 23.501 V18.12.0 and TS 24.501 V18.14.0, from the 3GPP archive.
The versions are documented in our config file.

After parsing we get about 2,400 sections and 5,056 chunks. The NAS spec has many more tables, 686 table
chunks, because timers, cause values and information elements are all tables. We skip the content before
clause 1, the table of contents, the change history and the empty "Void" or "(moved)" sections.

## 5. Pipeline overview

The pipeline has four steps. Two are offline and run once: ingestion, which parses and chunks the documents,
and indexing, which builds a vector index and a BM25 index. Two are online and run for every question:
retrieval, which finds the 5 best passages, and generation, which writes the answer with citations. The
next two slides show the online part as sequence diagrams.

## 6. Sequence diagram 1: retrieval

This diagram follows the real calls in our code.

The user asks a question in the Streamlit app. The app calls the retriever. The retriever first asks the
router which specification the question is about. For example, a question about a 5GMM cause goes to
TS 24.501.

We use soft routing: we always search both specifications, and the routed spec gets two extra rankings.
The retriever runs a vector search in Chroma and a BM25 keyword search, each on all specs and on the routed
spec. The four rankings are fused with Reciprocal Rank Fusion, which gives 100 candidates.

Then we build a pool of 60 for the reranker. Up to 20 places are reserved for chunks that contain a rare
identifier of the question, like T3580 or cause #9. Table rows are rewritten as "HEADER: value" so the
reranker can read them. The cross-encoder scores the 60 pairs. Finally we keep at most two chunks per
section, and return the top 5.

## 7. Sequence diagram 2: generation

The app gives the question and the 5 chunks to the generator. The generator numbers the passages and puts
the citation tag in front of each one, for example "TS 24.501 §9.11.3.2". It sends the system prompt, the
passages and the question to qwen2.5:3b running locally with Ollama.

There are two cases. If the reply is exactly the refusal sentence, we return a refusal. Otherwise we check
the citations in code: we extract every tag and keep only those that point to a passage that was really in
the context. If no tag is valid, we retry once and ask the model to tag every sentence. The app then shows
the answer, the citations and the retrieved sources.

## 8. Ingestion: parsing & chunking

We read the XML inside the .docx directly. The Word styles give the structure: heading styles give the
section number, title and level; list styles give list items; other styles give notes and table captions.

Chunking is structural: a chunk never crosses a section. Long sections are cut at 350 words with 50 words
of overlap, and every chunk starts with its tag and title. Tables get their own chunks, with the header row
repeated in each part.

One detail that mattered: a table cell can contain several lines, for example a timer value that differs
by mode. We keep those line breaks as a slash. Before this fix, the values of T3580 were glued together.

Every chunk carries its metadata: spec, release, version, section, title and its path in the document.

## 9. Retrieval: hybrid, routed, reranked

Three components. Hybrid search: vectors find paraphrases, and BM25 finds exact terms like T3510 or #27,
which embeddings often miss. Soft routing: simple rules give points to a spec, and if the scores are close
we search both, so a wrong route can never remove a spec. Reranking: a cross-encoder reads the question and
each passage together, which orders them much better. As we will see, it brings the largest gain.

## 10. Generation & citations

Here is the core of the system prompt: answer only from the numbered passages, tag every sentence, and
reply with the exact refusal sentence otherwise.

We do not trust the model blindly. The code checks every citation against the context and reports invalid
ones. Table chunks are shortened to the rows that match the question, so the small model is not lost in
a long table.

## 11. Technical choices

Embeddings: bge-base-en-v1.5, an English model with good retrieval quality for its size, which runs on CPU.
Storage: Chroma, a local vector store with a metadata filter for the spec, plus BM25 with a tokenizer that
keeps identifiers intact. Reranker: bge-reranker-base, a cross-encoder; we sized its candidate pool from our
measurements. LLM: qwen2.5:3b with Ollama. It runs locally with no quota. We first tried the Groq free API,
but its limits, 1,000 output tokens per minute and 200,000 tokens per day, did not allow a full evaluation.

## 12. Evaluation protocol

The test set follows the brief: 29 questions, 20 simple ones (10 per spec), 6 cross-spec questions and 3
out-of-corpus questions. Each question has its expected sections. For tuning we used separate dev sets, so
the test set was never used to tune.

For retrieval we measure recall at k, MRR, and for cross-spec questions whether both specs are in the top 5.
For generation we measure citation correctness, refusal accuracy and false refusals automatically;
faithfulness and correctness use an LLM judge. Ablations remove one component at a time.

## 13. Retrieval results

The full system finds an expected section in the top 5 for 92% of the questions, with an MRR of 0.73.
Vector search alone gives 81% and 0.63.

Be careful with small differences: one question is 3.8 points of recall. Removing hybrid or routing changes
only one question, so these gaps are not significant.

## 14. What each component brings

The reranker is clearly the most useful component: without it, recall at 5 drops from 0.92 to 0.77.
Some questions jump from rank 9 or "not found" to rank 1.

Hybrid search helps on exact identifiers. Routing does not improve the scores on this test set, because the
reranker already separates the specs; we keep it as a safety net, and we fixed one router bug using a dev
set.

The weak point is cross-spec questions: the top 5 rarely contains both specifications.

## 15. Generation results

On the generation dev set, after our citation fixes: 86% of citations are correct (it was 67%), there are no
false refusals anymore (it was 14%), and the out-of-corpus question is refused. The judge says the answers
are faithful, but the judge is the same 3B model, so these judged scores are optimistic.

On the test set, with the earlier prompt, every configuration refused all out-of-corpus questions.

## 16. Challenges we solved

Six problems we met and fixed:
1. The reranking run looked stuck for over 40 minutes. We measured where the right sections rank before
   reranking, sized the pool from that, and added progress logs and a cache.
2. The router did not recognise CM-IDLE and CM-CONNECTED, so one cross question lost its TS 23.501 part.
   We fixed the rules on a separate dev set and added soft routing.
3. Timer tables were garbled. We kept the cell line breaks and rewrote rows for the reranker.
4. The small model forgot citations. A stricter prompt, a format reminder and one retry fixed most cases.
5. API rate limits stopped full runs, so we moved to a local model.
6. Our A/B comparisons reused cached scores; we fixed the cache key so each ablation is fair.

## 17. Limitations

Our test set is small, so we only trust large differences. Cross-spec questions are the weak point. The 3B
model sometimes skips items in long lists, for example 5 or 6 causes out of 8. The judge is the same small
model. Answers take about a minute on CPU. And the router uses hand-written rules, and figures of the specs
are not parsed.

## 18. Perspectives

Each limitation has a next step. For cross-spec questions: reserve slots for each spec, or split the
question into one sub-question per spec. Compare our local model with a larger API model, which is a bonus
of the brief. Add TS 23.502 or TS 33.501, and French questions with bge-m3. Build a larger test set with an
independent judge. And make it faster with a GPU or an optimised reranker.

## 19. Live demo

Now let us show the application. (Follow demo_script.md.)

## 20. Conclusion

To conclude: we built a complete RAG chatbot on TS 23.501 and TS 24.501, with structural ingestion, hybrid
search with routing and reranking, and a local LLM that answers with checked citations or refuses.
Retrieval finds the right section in the top 5 for 92% of our test questions. Our next steps are better
cross-spec answers and a stronger LLM.

## 21. Thank you

Thank you for your attention. We are happy to answer your questions.

---

## Likely questions and short answers

- **Why does routing not improve the scores?** The reranker already ranks the correct spec first for most
  questions. Soft routing is a safety net: it never removes a spec, and it helped one cross question after the
  router fix.
- **Why such a small LLM?** It runs locally on our machines with no quota. A larger API model is in our
  perspectives (bonus comparison).
- **How do you know a citation is correct?** The code checks that each cited section was in the retrieved
  context. Citation correctness also checks that it is an expected section of the test question.
- **What happens if the passages are wrong?** The model should refuse; if it answers anyway, the citation
  check and the sources shown in the app let the user verify.
- **Why 350 words per chunk?** It keeps most subsections whole, fits several passages in the 8K window
  of the LLM, and stays within the 512-token input of the reranker for the first part of a chunk.
