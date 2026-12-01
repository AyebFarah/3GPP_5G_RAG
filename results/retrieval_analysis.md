# Retrieval evaluation

Run: `python -m eval.eval_retrieval` on 26 questions (the 3 out-of-corpus questions have no expected section).
A question is a hit if a retrieved chunk comes from an expected section or one of its subsections.

Setup: bge-base-en-v1.5 embeddings, BM25, RRF fusion (k=60), 50 candidates per retriever,
soft routing, bge-reranker-base on the 30 best fused candidates, at most 2 chunks per section in the
final top-k (`diverse`), CPU only.

## Results

| Config | Hybrid | Routing | Rerank | Diverse | R@1 | R@3 | R@5 | R@10 | MRR | Both specs@5 |
|---|:-:|:-:|:-:|:-:|---:|---:|---:|---:|---:|---:|
| vector_only | | | | | 0.462 | 0.654 | 0.769 | 0.885 | 0.587 | 0.0 |
| full_no_rerank | x | soft | | x | 0.423 | 0.692 | 0.731 | 0.808 | 0.572 | 0.0 |
| full_no_hybrid | | soft | x | x | 0.577 | 0.846 | 0.885 | 0.923 | 0.712 | 0.167 |
| **full** | x | soft | x | x | 0.615 | 0.846 | 0.962 | 0.962 | 0.753 | 0.0 |
| full_hard_routing | x | hard | x | x | 0.615 | 0.846 | 0.962 | 0.962 | 0.753 | 0.0 |
| full_no_routing | x | | x | x | 0.654 | 0.846 | 0.962 | 0.962 | 0.772 | 0.0 |
| full_no_diverse | x | soft | x | | 0.615 | 0.846 | 0.962 | 0.962 | 0.753 | 0.0 |

Both specs@5: share of the 6 cross-spec questions with a correct chunk from each expected spec in the top 5.

Time: about 20 to 27 s per question with the reranker on CPU (0.1 to 0.4 s without). Reranker scores are
cached within a run, so later configs that reuse the same candidates show a lower time than the real cost.
R@10 equals R@5 for most reranked configs because the reranker only reorders the 30 best candidates.

## Analysis

- **Reranking** gives the largest gain: R@5 0.731 → 0.962, MRR 0.572 → 0.753 (full_no_rerank → full).
  Examples: S24-10 rank 10 → 1, X-02 rank 2 → 1, S23-06 not found → 1.
- **Hybrid search** hurts on its own (vector_only R@5 0.769 vs 0.731 for hybrid without reranker) but helps
  with reranking (0.885 → 0.962): BM25 adds exact-term passages that vector search misses (S23-06
  "SST values", X-06), and the reranker removes the noise it also adds.
- **Candidate pool for the reranker:** before reranking, the first expected section is in the top 10 for
  21/26 questions, top 20 for 25/26 and top 30 for 26/26, hence 30 candidates.
- **Per-section cap** does not change the rank metrics (they only look at the first correct chunk), but it
  removes repeated sections from the context given to the LLM: without it, X-01 has 5 chunks of
  TS 24.501 §4.4.2.5 in its top 10 and X-05 has 5 chunks of TS 23.501 §5.15.5.2.1. It is kept for that reason.

## Routing

First version: the router covered the needed specs for 25/26 questions. Its one miss was X-04
("How does a UE in CM-IDLE get back to CM-CONNECTED, and which NAS messages are used?"): the CM/RM rule
only matched the words "CM state", so CM-IDLE gave no point to TS 23.501 and the question was sent to
TS 24.501 only (rank 1 → 3).

Changes, checked on a separate routing dev set (`eval/routing_devset.json`, 26 questions not in the test set):
- the CM/RM rule also matches the state names (CM-IDLE, CM-CONNECTED, RM-REGISTERED, RM-DEREGISTERED);
- "SSC mode" and "LADN" point to TS 23.501 (MICO and paging were tried and removed: both specs describe them);
- if both specs get at least 2 points, both are searched;
- soft routing: all specs are always searched, and the routed spec gets two extra rankings in the RRF fusion.

| Router | Dev: specs covered | Dev: exact | Test: specs covered | Test: exact |
|---|---:|---:|---:|---:|
| first version | 23/26 | 19/26 | 25/26 | 18/26 |
| new version | 26/26 | 25/26 | 26/26 | 18/26 |

Effect on retrieval: X-04 is back to rank 1 and full goes from MRR 0.728 to 0.753 (R@1 0.577 → 0.615).
Soft routing also helps without the reranker (full_no_rerank R@5 0.692 → 0.731).

Routing still gives no measurable gain over no routing (MRR 0.753 vs 0.772). The whole difference is one
question, S23-01 ("role of the AMF"): it is routed correctly to TS 23.501, but the routed candidates bring in
TS 23.501 §4.2.2 (Network Functions and entities), which the reranker puts first, so the expected §6.2.1
comes second ((1 - 1/2) / 26 = 0.019). Without routing, the reranker already selects the right spec:
on single-spec questions, 4.35 of the top 5 chunks come from the expected spec. With two specs and a
cross-encoder reranker there is little left for routing to filter. Soft routing is kept as the default
because it cannot drop a needed spec, it helps when the reranker is off, and it would matter more with
more specs.

## Remaining problems

- **X-01** (registration procedure and NAS messages) is not in the top 5 of any config: the reranker puts
  TS 24.501 §4.4.2.5 (secure exchange of NAS messages) first because the question mentions NAS messages.
- **Cross-spec coverage:** both specs@5 is 0 with `full`: for every cross-spec question, the expected section
  of one of the two specs is missing from the top 5. Searching each spec separately (top 3 per spec) does not
  fix it: the second expected section is still missing for X-01, X-02, X-05 and X-06. Some retrieved
  alternatives are related (TS 24.501 §4.6 for slicing in X-05, §4.4 for NAS security in X-06), but the test
  set expects other sections; changing the expected sections after seeing the results would bias the test set.
- **Latency:** about 20 to 27 s per question on CPU, mostly the reranker.

## Possible improvements

1. Done: at most 2 chunks per section in the final top-k.
2. Tested, not kept: one search per spec for cross-spec questions (no gain, see above).
3. Done: both specs@5 metric.
4. Done: router fix and soft routing.
5. Query decomposition for cross-spec questions: split the question into one sub-question per spec
   (e.g. with the LLM) and search each one.
