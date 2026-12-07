"""Retrieval: vector search + BM25 fused with RRF, optional routing and reranking.

Usage:
    python -m src.rag.retrieval "What does cause #9 mean in 5GMM?" [--no-hybrid] [--no-rerank] [--no-routing] [--no-diverse]
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from collections.abc import Callable
from pathlib import Path
import re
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


def cap_per_section(chunks: list[dict], max_per_section: int = config.MAX_PER_SECTION) -> list[dict]:
    """Keep the order, but skip chunks once their section already has max_per_section."""
    seen: dict[tuple[str, str], int] = {}
    kept = []
    for c in chunks:
        key = (c["spec"], c["section"])
        if seen.get(key, 0) < max_per_section:
            seen[key] = seen.get(key, 0) + 1
            kept.append(c)
    return kept

def query_identifiers(question: str) -> list[str]:
    """Tokens of the question that mix letters and digits (t3580, n11, 5gmm), as BM25 sees them."""
    found: list[str] = []
    for tok in tokenize(question):
        if tok not in found and re.search(r"\d", tok) and re.search(r"[a-z]", tok):
            found.append(tok)
    return found

def focus_table_text(text: str, identifiers: list[str]) -> str | None:
    """Header block (tag, caption, header row) + only the rows containing an identifier. None if no row matches."""
    lines = text.split("\n")
    head, body = lines[:3], lines[3:]
    wanted = set(identifiers)
    rows = [l for l in body if wanted & set(tokenize(l))]
    if rows or any(wanted & set(tokenize(l)) for l in head[1:]):
        return "\n".join(head + rows)
    return None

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
        self.rerank_cache: dict[tuple, list[dict]] = {}
        self._qvec: dict[str, np.ndarray] = {}
        self._bm25_scores: dict[str, np.ndarray] = {}
        self._term_chunks: dict[str, list[int]] = {}


    def warn_once(self, key: str, message: str) -> None:
        """Log a warning only the first time."""
        if key not in self.warned:
            self.warned.add(key)
            log.warning(message)

    def vector_search(self, question: str, specs: list[str] | None, n: int) -> list[tuple[str, float]]:
        """Closest chunks by embedding: (chunk_id, cosine similarity), best first."""
        query = self._qvec.get(question)
        if query is None:
            query = self._qvec[question] = self.embedder.embed_query(question)
        where = {"spec": {"$in": specs}} if specs else None
        result = self.collection.query(
            query_embeddings=[query.tolist()], n_results=min(n, len(self.chunks)), where=where,
        )
        return [(cid, 1.0 - dist) for cid, dist in zip(result["ids"][0], result["distances"][0])]

    def bm25_search(self, question: str, specs: list[str] | None, n: int) -> list[tuple[str, float]]:
        """Best chunks by BM25 keyword score: (chunk_id, score), best first, only scores > 0."""
        scores = self._bm25_scores.get(question)
        if scores is None:
            scores = self._bm25_scores[question] = self.bm25.get_scores(tokenize(question))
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
    def chunks_with_term(self, term: str) -> list[int]:
        """Positions of the chunks whose BM25 tokens contain `term` exactly (uses the existing index)."""
        if term not in self._term_chunks:
            self._term_chunks[term] = [i for i, tf in enumerate(self.bm25.doc_freqs) if term in tf]
        return self._term_chunks[term]

    def identifier_matches(self, question: str) -> list[str]:
        """chunk_ids containing the question's rare identifiers (all of them if possible, else any)."""
        sets = []
        for term in query_identifiers(question):
            positions = self.chunks_with_term(term)
            if 0 < len(positions) <= config.IDENTIFIER_MAX_CHUNKS:
                sets.append(set(positions))
        if not sets:
            return []
        chosen = set.intersection(*sets) or set.union(*sets)
        return [self.chunks[i]["chunk_id"] for i in chosen]

    def add_identifier_chunks(self, question: str, candidates: list[dict],
                              pool_size: int, quota: int) -> list[dict]:
        """Reranker pool of `pool_size` chunks: up to `quota` chunks containing a rare identifier
        (one per section first, then by fusion order), completed with the best fused candidates."""
        matched_ids = self.identifier_matches(question)
        if quota <= 0 or not matched_ids:
            return candidates[:pool_size]
        position = {c["chunk_id"]: i for i, c in enumerate(candidates)}
        matched = sorted((self.by_id[cid] for cid in matched_ids),
                         key=lambda c: position.get(c["chunk_id"], len(candidates)))
        tables = [c for c in matched if c["type"] == "table"]       # an identifier in a table row is a definition
        others = [c for c in matched if c["type"] != "table"]
        ordered = tables + cap_per_section(others, 1)               # then one chunk per section
        taken = {c["chunk_id"] for c in ordered}
        ordered += [c for c in others if c["chunk_id"] not in taken]
        forced = []
        for c in ordered[:quota]:
            i = position.get(c["chunk_id"])
            forced.append({**c, "score": candidates[i]["score"] if i is not None else 0.0})
        forced_ids = {c["chunk_id"] for c in forced}
        rest = [c for c in candidates if c["chunk_id"] not in forced_ids]
        return (forced + rest)[:pool_size]

    def retrieve(
        self, question: str, k: int = config.TOP_K, *,
        hybrid: bool = True, rerank: bool = True, routing: bool = True, diverse: bool = True,
        routing_mode: str = config.ROUTING_MODE,
    ) -> list[dict]:
        """Top-k chunks with added "score" and "rank" (1 = best).

        Hard routing searches only the routed specs. Soft routing searches all specs and adds the
        routed-spec results as extra rankings in the fusion, so the other spec is never dropped.
        """
        specs = self.choose_specs(question, routing)
        if specs is not None and set(specs) == set(config.SPECS):
            specs = None
        soft = specs is not None and routing_mode == "soft"
        search_specs = None if soft else specs

        rankings = [self.vector_search(question, search_specs, config.CANDIDATES)]
        if hybrid:
            rankings.append(self.bm25_search(question, search_specs, config.CANDIDATES))
        if soft:
            rankings.append(self.vector_search(question, specs, config.CANDIDATES))
            if hybrid:
                rankings.append(self.bm25_search(question, specs, config.CANDIDATES))
        ranked = rankings[0] if len(rankings) == 1 else rrf([[cid for cid, _ in r] for r in rankings])
        candidates = [{**self.by_id[cid], "score": float(score)} for cid, score in ranked[:config.CANDIDATES]]

        if rerank:
            reranker = load_reranker()
            if reranker is None:
                self.warn_once("rerank", "no src.rag.reranking module: reranking skipped")
            else:
                pool = self.add_identifier_chunks(
                    question, candidates, config.RERANK_CANDIDATES, config.IDENTIFIER_POOL)
                pool = self.focus_tables(question, pool)
                key = (question, tuple((c["chunk_id"], c.get("rerank_text")) for c in pool))
                if key not in self.rerank_cache:
                    self.rerank_cache[key] = reranker(question, pool, len(pool))
                candidates = [{**c, "score": float(c["rerank_score"])} for c in self.rerank_cache[key]]

        if diverse:
            candidates = cap_per_section(candidates)
        return [{**c, "rank": i} for i, c in enumerate(candidates[:k], start=1)]

    def focus_tables(self, question: str, pool: list[dict]) -> list[dict]:
        """Give table chunks a `rerank_text` (reranker input only; `text` stays untouched)."""
        identifiers = query_identifiers(question)
        out = []
        for c in pool:
            if c["type"] == "table":
                new = None
                if getattr(config, "TABLE_KEYED", True):
                    new = (key_table_text(c["text"], identifiers) if identifiers else None) \
                        or key_table_text(c["text"])
                if new is None and identifiers:
                    new = focus_table_text(c["text"], identifiers)
                if new:
                    c = {**c, "rerank_text": new}
            out.append(c)
        return out

def key_table_text(text: str, identifiers: list[str] | None = None) -> str | None:
    """Rewrite a table chunk as 'HEADER: value; HEADER: value' per row (query-time only).

    Layout of a table chunk: tag line, optional caption, header row, data rows (cells joined by ' | ').
    The header is the first line containing ' | '. Rows whose cell count differs from the header
    (merged cells, odd tables) are kept unchanged. With identifiers, only the matching rows are kept.
    Returns None if the chunk has no usable header + row structure.
    """
    lines = text.split("\n")
    pipe = [i for i, l in enumerate(lines) if " | " in l]
    if len(pipe) < 2:
        return None
    h = pipe[0]
    header = [c.strip() for c in lines[h].split(" | ")]
    if len(header) < 2:
        return None
    wanted = set(identifiers or [])
    out, keyed = [], 0
    for line in lines[h + 1:]:
        if wanted and not (wanted & set(tokenize(line))):
            continue
        cells = [c.strip() for c in line.split(" | ")]
        if " | " in line and len(cells) == len(header):
            out.append("; ".join(f"{k}: {v}" for k, v in zip(header, cells) if v))
            keyed += 1
        else:
            out.append(line)
    return "\n".join(lines[:h] + out) if keyed else None


_default: Retriever | None = None


def retrieve(
    question: str, k: int = config.TOP_K, *,
    hybrid: bool = True, rerank: bool = True, routing: bool = True, diverse: bool = True,
    routing_mode: str = config.ROUTING_MODE,
) -> list[dict]:
    """Search the default index in artifacts/index/."""
    global _default
    if _default is None:
        _default = Retriever()
    return _default.retrieve(question, k, hybrid=hybrid, rerank=rerank, routing=routing, diverse=diverse,
                             routing_mode=routing_mode)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: print the top-k chunks for a question."""
    parser = argparse.ArgumentParser(description="Search the spec chunks.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--no-hybrid", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-routing", action="store_true")
    parser.add_argument("--no-diverse", action="store_true")
    parser.add_argument("--routing-mode", choices=("soft", "hard"), default=config.ROUTING_MODE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    results = retrieve(args.question, args.k, hybrid=not args.no_hybrid,
                       rerank=not args.no_rerank, routing=not args.no_routing, diverse=not args.no_diverse,
                       routing_mode=args.routing_mode)
    for c in results:
        body = c["text"].split("\n", 1)[-1].replace("\n", " ")
        print(f"{c['rank']}. [{c['spec']} §{c['section']}] {c['title']}  (score {c['score']:.4f}, {c['chunk_id']})")
        print(f"   {body[:200]}...")


if __name__ == "__main__":
    main()
