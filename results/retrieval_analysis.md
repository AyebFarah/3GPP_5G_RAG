# Retrieval evaluation

Run: `python -m eval.eval_retrieval` on 26 questions (the 3 out-of-corpus questions have no expected section).
A question is a hit if a retrieved chunk comes from an expected section or one of its subsections.

Setup: bge-base-en-v1.5 embeddings, BM25, RRF fusion (k=60), 50 candidates per retriever,
bge-reranker-base on the 30 best fused candidates, CPU only.

## Results

| Config | Hybrid | Routing | Rerank | R@1 | R@3 | R@5 | R@10 | MRR | s / question |
|---|:-:|:-:|:-:|---:|---:|---:|---:|---:|---:|
| vector_only | | | | 0.462 | 0.654 | 0.769 | 0.885 | 0.587 | 0.3 |
| full_no_rerank | x | x | | 0.423 | 0.654 | 0.692 | 0.808 | 0.556 | 0.1 |
| full_no_hybrid | | x | x | 0.577 | 0.846 | 0.885 | 0.885 | 0.708 | 17.4 |
| full | x | x | x | 0.577 | 0.846 | 0.962 | 0.962 | 0.728 | 17.5 |
| full_no_routing | x | | x | 0.654 | 0.846 | 0.962 | 0.962 | 0.772 | 16.5 |

R@10 equals R@5 for reranked configs because the reranker only reorders the 30 best candidates.

## Analysis

- **Reranking** gives the largest gain: R@5 0.692 → 0.962, MRR 0.556 → 0.728 (full_no_rerank → full).
  Examples: S24-10 rank 10 → 1, X-02 rank 2 → 1, S23-06 not found → 1.
- **Hybrid search** hurts on its own (R@5 0.769 → 0.692) but helps with reranking (0.885 → 0.962):
  BM25 adds exact-term passages that vector search misses (S23-06 "SST values", X-06), and the reranker
  removes the noise it also adds.
- **Routing** is slightly harmful: the best config has no routing (MRR 0.772 vs 0.728).
  X-04 is routed to TS 24.501 only and loses its TS 23.501 part (rank 1 → 3); S23-01 rank 1 → 2.
- **Candidate pool for the reranker:** before reranking, the first expected section is in the top 10 for
  21/26 questions, top 20 for 25/26 and top 30 for 26/26, hence 30 candidates.

## Remaining problems

- **X-01** (registration procedure and NAS messages) fails in every config: 4 of the top 5 chunks come
  from the same section, TS 24.501 §4.4.2.5.
- **Cross-spec coverage:** with `full`, X-04 and X-05 have only one spec in their top 5. Recall counts them
  as hits, but an answer built from them covers only half of the question.
- **Latency:** about 17 s per question on CPU, mostly the reranker.

## Possible improvements

1. At most 2 chunks per section in the final top-k.
2. For questions that need both specs, keep the best chunk of each spec in the top-k.
3. Report a cross-spec metric: both expected specs present in the top 5.
4. Soft routing (boost a spec instead of filtering) or routing only when confident.
