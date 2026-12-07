# Live demo script (5 to 7 minutes)

The answers below come from a dry run of the same pipeline on 2026-12-07 (index built before the table-cell
fix). Wording can change a little after the index is rebuilt; check again after rebuilding.

## Before the session (15 minutes before)

1. Close the browser tabs and other heavy apps you do not need (the machine has 16 GB RAM; the reranker and
   the LLM need about 4 GB together).
2. In a first terminal (it stays open):
   ```
   ollama serve
   ```
3. In a second terminal, from the project root:
   ```
   .venv\Scripts\activate
   streamlit run src/app/app.py
   ```
4. In the app, ask one warm-up question (for example the cause #9 question). The first question loads the
   embedding model, the reranker and the LLM; it takes 1 to 2 minutes. Later questions take about 1 minute.
5. Keep the sidebar defaults: Hybrid on, Reranker on, Query routing on, k = 5.

While a question runs, talk: say what the system is doing (routing, hybrid search, reranking, generation),
and point to the sequence diagrams if needed.

## Demo steps

### 1. Simple question, TS 24.501

Ask: `What does cause #9 mean in 5GMM?`

Expected answer: the network cannot derive the UE's identity from the 5G-GUTI or 5G-S-TMSI (no matching
identity or context, or integrity check failure), cited `[TS 24.501 §9.11.3.2]`.

Show: the citation line, then open the sources: Annex A.1 "Causes related to UE identification" and
§9.11.3.2 "5GMM cause" are in the top 5. Say: routing sent this question to TS 24.501 because of "5GMM" and
"cause #9".

### 2. Table question, TS 23.501

Ask: `What are the standardised SST values?`

Expected answer: eMBB = 1, URLLC = 2, MIoT = 3, V2X = 4, HMTC = 5, HDLLC = 6, cited `[TS 23.501 §5.15.2.2]`.

Show: sources #1 and #2 are table chunks of §5.15.2.2 "Standardised SST values". Say: tables have their own
chunks, with the header repeated, so a table row can be retrieved and cited.

### 3. Timer question, TS 24.501

Ask: `What is the value of timer T3510 and when is it started?`

Expected answer: 15 s, started when the UE sends a REGISTRATION REQUEST message, cited in TS 24.501.

Say: T3510 is a rare identifier; BM25 and the reserved reranker slots make sure the chunks that contain it
reach the reranker.

(Do not use T3580 with the current index: the dry run mixed up its values. After rebuilding the index with
the cell-line fix, try it once before the session and use it only if the answer is correct: 16 s, 24 s in
WB-N1/CE mode, 21 s via a satellite NG-RAN cell.)

### 4. Cross-spec question

Ask: `How is a PDU session established, and which NAS messages are exchanged between the UE and the network?`

Expected: the sources contain both specs (TS 23.501 §5.6.1 "Overview", §5.6.2, and TS 24.501 §6.1.1,
§4.4.2.5). The answer explains the TS 23.501 side and cites `[TS 23.501 §5.6.1]`.

Say honestly: retrieval found both specifications, but the small model explained mostly one side. This is
the cross-spec limitation from slide 17.

### 5. Out-of-corpus question

Ask: `How many subcarriers make up one resource block in 5G NR?`

Expected: `I could not find this information in the documents.` (shown in yellow).

Say: this is NR physical layer (TS 38.211), not in our two specs. The model refuses instead of answering from
its own knowledge, even though it probably knows the answer (12).

### 6. Effect of the reranker

Ask: `What is the purpose of the UE-requested PDU session establishment procedure?`

- With the Reranker on: source #1 is TS 24.501 §6.4.1.1 "General", the expected section. The answer lists the
  purposes: establish a new PDU session with a DN, handover between 3GPP and non-3GPP access, transfer of a
  PDN connection from EPS, establish an MA PDU session.
- Untick Reranker in the sidebar and ask again: §6.4.1.1 is no longer in the top 5 (rank 9 in our
  evaluation). Source #1 becomes §6.4.3.1, the PDU session *release* procedure, and in the dry run the
  answer was wrong: it said the procedure lets the UE "request a release of a PDU session".

Say: this is the ablation of slide 14, live: without the reranker the right passage is not given to the LLM,
so even a grounded answer is wrong. Tick Reranker again afterwards.

## If something goes wrong

- **"Cannot reach Ollama"**: start `ollama serve` in a terminal, then ask again.
- **Very slow (over 2 minutes)**: close other apps; ask the next question and talk during the wait. Mention
  that the reranker and the LLM run on CPU (slide 17).
- **An answer without a citation** (blue info box): show it as an example of the citation check: the app
  says the answer has no valid citation tag instead of hiding it.
- **The app does not start**: show the screenshots on slide 19 and run one question in a terminal:
  ```
  python -m src.rag.pipeline "What does cause #9 mean in 5GMM?"
  ```
