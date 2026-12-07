"""Reranking with a cross-encoder.

A bi-encoder (the embeddings) encodes question and chunk separately; a cross-encoder reads them
TOGETHER, so it is slower but much better at "does this passage answer this question?".
We run it only on the ~50 candidates from hybrid search, then keep the best top_n.

    python -m src.rag.reranking "What is the role of the UPF?"     # before / after on the real index
"""
from __future__ import annotations

import logging
import sys

from src.rag import config

log = logging.getLogger(__name__)

_model = None


def get_model():
    """Load the cross-encoder once (first call downloads it)."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        log.info("loading reranker %s", config.RERANKER_MODEL)
        _model = CrossEncoder(config.RERANKER_MODEL, max_length=config.RERANKER_MAX_LENGTH, device="cpu")
    return _model


def rerank(question: str, chunks: list[dict], top_n: int, model=None) -> list[dict]:
    """Same chunk dicts, re-ordered by relevance, with an added "rerank_score". Returns top_n.

    `model` is any object with predict(list of (question, text) pairs) -> scores (used in tests).
    """
    if not chunks:
        return []
    model = model or get_model()
    pairs = [(question, c.get("rerank_text") or c["text"]) for c in chunks]
    scores = model.predict(pairs, batch_size=config.RERANKER_BATCH_SIZE, show_progress_bar=False) \
        if hasattr(model, "config") else model.predict(pairs)
    ranked = sorted(zip(chunks, scores), key=lambda cs: float(cs[1]), reverse=True)
    return [{**{k: v for k, v in c.items() if k != "rerank_text"}, "rerank_score": float(s)}
            for c, s in ranked[:top_n]]


if __name__ == "__main__":
    from src.rag.retrieval import retrieve
    q = " ".join(sys.argv[1:]) or "What is the role of the UPF?"
    for label, flag in (("BEFORE (hybrid only)", False), ("AFTER (reranked)", True)):
        print(f"\n== {label}")
        for c in retrieve(q, 5, rerank=flag):
            print(f"{c['rank']}. [{c['spec']} §{c['section']}] {c['title']}  ({c['score']:.4f})")