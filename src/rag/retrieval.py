"""Retrieval: vector search + BM25 fused with RRF, optional routing and reranking.

Usage:
    python -m src.rag.retrieval "What does cause #9 mean in 5GMM?" [--no-hybrid] [--no-rerank] [--no-routing]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.rag import config
from src.rag.indexing import Embedder, SentenceTransformerEmbedder, chroma_client, tokenize

log = logging.getLogger(__name__)

Router = Callable[[str], list[str]]
Reranker = Callable[[str, list[dict], int], list[dict]]


# --- Optional components -------------------------------------------------------

def load_router() -> Router | None:
    """src.rag.routing.route, or None if missing."""
    try:
        from src.rag.routing import route
    except ImportError:
        return None
    return route


def load_reranker() -> Reranker | None:
    """src.rag.reranking.rerank, or None if missing."""
    try:
        from src.rag.reranking import rerank
    except ImportError:
        return None
    return rerank


# --- Fusion -------------------------------------------------------------------

def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: sum of 1 / (k + rank), best first."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


# --- Retriever ------------------------------------------------------------------

class Retriever:
    """Loads the indexes built by src.rag.indexing and searches them."""

    def __init__(self, index_dir: Path = config.INDEX_DIR, embedder: Embedder | None = None):
        manifest_path = index_dir / config.INDEX_MANIFEST.name
        if not manifest_path.exists():
            raise FileNotFoundError(f"No index in {index_dir}. Run `python -m src.rag.indexing` first.")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.embedder = embedder or SentenceTransformerEmbedder(self.manifest["embedding_model"])
        if self.embedder.name != self.manifest["embedding_model"]:
            raise ValueError(
                f"index built with {self.manifest['embedding_model']}, queried with {self.embedder.name}"
            )
        with open(index_dir / config.BM25_FILE.name, "rb") as f:
            data = pickle.load(f)
        self.chunks: list[dict] = data["chunks"]
        self.bm25 = data["bm25"]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.spec_of = np.array([c["spec"] for c in self.chunks])
        self.collection = chroma_client(index_dir).get_collection(config.CHROMA_COLLECTION)
        self.warned: set[str] = set()

    def warn_once(self, key: str, message: str) -> None:
        """Log a warning only the first time."""
        if key not in self.warned:
            self.warned.add(key)
            log.warning(message)

    def vector_search(self, question: str, specs: list[str] | None, n: int) -> list[tuple[str, float]]:
        """Closest chunks by embedding: (chunk_id, cosine similarity), best first."""
        query = self.embedder.embed_query(question)
        where = {"spec": {"$in": specs}} if specs else None
        result = self.collection.query(
            query_embeddings=[query.tolist()], n_results=min(n, len(self.chunks)), where=where,
        )
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]

    def bm25_search(self, question: str, specs: list[str] | None, n: int) -> list[tuple[str, float]]:
        """Best chunks by BM25 keyword score: (chunk_id, score), best first, only scores > 0."""
        scores = self.bm25.get_scores(tokenize(question))
        if specs:
            scores = np.where(np.isin(self.spec_of, specs), scores, 0.0)
        top = np.argsort(-scores)[:n]
        return [(self.chunks[i]["chunk_id"], float(scores[i])) for i in top if scores[i] > 0]

    def choose_specs(self, question: str, routing: bool) -> list[str] | None:
        """Specs to search: the router's answer if routing is on and available, else all."""
        if not routing:
            return None
        router = load_router()
        if router is None:
            self.warn_once("router", "no src.rag.routing module: searching all specs")
            return None
        specs = [s for s in router(question) if s in config.SPECS]
        return specs or None

    def retrieve(
        self, question: str, k: int = config.TOP_K, *,
        hybrid: bool = True, rerank: bool = True, routing: bool = True,
    ) -> list[dict]:
        """Top-k chunks with added "score" and "rank" (1 = best)."""
        specs = self.choose_specs(question, routing)
        vector = self.vector_search(question, specs, config.CANDIDATES)
        if hybrid:
            keyword = self.bm25_search(question, specs, config.CANDIDATES)
            ranked = rrf([[cid for cid, _ in vector], [cid for cid, _ in keyword]])
        else:
            ranked = vector
        candidates = [{**self.by_id[cid], "score": float(score)} for cid, score in ranked[:config.CANDIDATES]]

        if rerank:
            reranker = load_reranker()
            if reranker is None:
                self.warn_once("rerank", "no src.rag.reranking module: reranking skipped")
            else:
                pool = candidates[:config.RERANK_CANDIDATES]
                candidates = [{**c, "score": float(c["rerank_score"])} for c in reranker(question, pool, k)]

        return [{**c, "rank": i} for i, c in enumerate(candidates[:k], start=1)]


_default: Retriever | None = None


def retrieve(
    question: str, k: int = config.TOP_K, *,
    hybrid: bool = True, rerank: bool = True, routing: bool = True,
) -> list[dict]:
    """Search the default index in artifacts/index/."""
    global _default
    if _default is None:
        _default = Retriever()
    return _default.retrieve(question, k, hybrid=hybrid, rerank=rerank, routing=routing)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: print the top-k chunks for a question."""
    parser = argparse.ArgumentParser(description="Search the spec chunks.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-routing", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    results = retrieve(args.question, args.k, hybrid=not args.no_hybrid,
                       rerank=not args.no_rerank, routing=not args.no_routing)
    for c in results:
        body = c["text"].split("\n", 1)[-1].replace("\n", " ")
        print(f"{c['rank']}. [{c['spec']} §{c['section']}] {c['title']}  (score {c['score']:.4f}, {c['chunk_id']})")
        print(f"   {body[:200]}...")


if __name__ == "__main__":
    main()
