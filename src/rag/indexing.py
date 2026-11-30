"""Indexing: chunks -> Chroma vector database + BM25 index in artifacts/index/.

Usage:
    python -m src.rag.indexing
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import pickle
import re
import time
from pathlib import Path
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag import config

log = logging.getLogger(__name__)

STOPWORDS = frozenset(
    "a an and are as at be by for from has have if in is it its of on or shall that the "
    "this to was when which with what does do how why where who whom".split()
)
# Keeps terms like 9.11.3.2, t3510, 5gmm-registered whole.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*")


# --- Tokenizer -----------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    """Lowercase keyword tokens for BM25; dashed/slashed compounds also give their parts."""
    tokens = []
    for token in TOKEN_RE.findall(text.lower()):
        if token in STOPWORDS:
            continue
        tokens.append(token)
        if "-" in token or "/" in token:
            tokens.extend(p for p in re.split(r"[-/]", token) if p and p not in STOPWORDS)
    return tokens


# --- Embeddings ---------------------------------------------------------------

class Embedder(Protocol):
    """Turns texts into normalized vectors."""

    name: str

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """sentence-transformers model, loaded on first use."""

    def __init__(self, name: str = config.EMBEDDING_MODEL, device: str = config.EMBEDDING_DEVICE):
        self.name = name
        self.device = device
        self._model = None

    @property
    def model(self):
        """Load the model once."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            log.info("loading embedding model %s on %s", self.name, self.device)
            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        """Embed chunk texts."""
        return self.model.encode(
            texts, batch_size=config.EMBEDDING_BATCH_SIZE, normalize_embeddings=True,
            show_progress_bar=len(texts) > 100, convert_to_numpy=True,
        )

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a question (with the query prefix)."""
        return self.model.encode(
            [config.EMBEDDING_QUERY_PREFIX + text], normalize_embeddings=True, convert_to_numpy=True,
        )[0]


# --- Build --------------------------------------------------------------------

def load_chunks(path: Path) -> list[dict]:
    """Read chunks.jsonl."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_sha256(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chroma_client(index_dir: Path):
    """Persistent Chroma client stored in <index_dir>/chroma."""
    import chromadb
    return chromadb.PersistentClient(
        path=str(index_dir / config.CHROMA_DIR.name),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )


def build_vector_index(chunks: list[dict], index_dir: Path, embedder: Embedder) -> None:
    """Embed the chunks into a fresh Chroma collection."""
    client = chroma_client(index_dir)
    if config.CHROMA_COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(config.CHROMA_COLLECTION)
    collection = client.create_collection(
        config.CHROMA_COLLECTION, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
    )
    embeddings = embedder.embed_passages([c["text"] for c in chunks])
    step = 1000
    for start in range(0, len(chunks), step):
        batch = chunks[start:start + step]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings[start:start + step].tolist(),
            metadatas=[{"spec": c["spec"], "section": c["section"], "type": c["type"]} for c in batch],
        )
    log.info("vector index: %d chunks, %d dimensions", collection.count(), embeddings.shape[1])


def build_bm25_index(chunks: list[dict], index_dir: Path) -> None:
    """Build the BM25 index and save it with the chunks."""
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks], k1=config.BM25_K1, b=config.BM25_B)
    with open(index_dir / config.BM25_FILE.name, "wb") as f:
        pickle.dump({"chunks": chunks, "bm25": bm25}, f)
    log.info("BM25 index: %d chunks, %d distinct terms", len(chunks), len(bm25.idf))


def build_index(chunks_file: Path, index_dir: Path, embedder: Embedder) -> dict:
    """Build both indexes from a chunks file and write the manifest."""
    chunks = load_chunks(chunks_file)
    if not chunks:
        raise ValueError(f"no chunks in {chunks_file}")
    index_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    build_bm25_index(chunks, index_dir)
    build_vector_index(chunks, index_dir, embedder)
    manifest = {
        "embedding_model": embedder.name,
        "n_chunks": len(chunks),
        "chunks_file": str(chunks_file),
        "chunks_sha256": file_sha256(chunks_file),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "build_seconds": round(time.perf_counter() - start, 1),
    }
    (index_dir / config.INDEX_MANIFEST.name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("index built in %.0f s -> %s", manifest["build_seconds"], index_dir)
    return manifest


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Build the vector + BM25 indexes from the chunks.")
    parser.add_argument("--chunks", type=Path, default=config.CHUNKS_FILE)
    parser.add_argument("--index-dir", type=Path, default=config.INDEX_DIR)
    parser.add_argument("--model", default=config.EMBEDDING_MODEL)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not args.chunks.exists():
        raise SystemExit(f"Chunks not found: {args.chunks}. Run `python -m src.rag.chunking` first.")
    build_index(args.chunks, args.index_dir, SentenceTransformerEmbedder(args.model))


if __name__ == "__main__":
    main()
