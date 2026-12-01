"""Tests for indexing and retrieval, on the chunk fixture with a fake (hashed bag-of-words) embedder."""
import hashlib
import json

import numpy as np
import pytest

from src.rag import config, retrieval
from src.rag.indexing import build_index, tokenize
from src.rag.retrieval import Retriever, cap_per_section, rrf

CHUNKS = config.FIXTURES_DIR / "chunks_sample.jsonl"


class FakeEmbedder:
    name = "fake-hash-embedder"
    dims = 256

    def _vector(self, text: str) -> np.ndarray:
        v = np.zeros(self.dims)
        for token in tokenize(text):
            v[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dims] += 1.0
        return v / (np.linalg.norm(v) or 1.0)

    def embed_passages(self, texts):
        return np.array([self._vector(t) for t in texts])

    def embed_query(self, text):
        return self._vector(text)


@pytest.fixture(scope="module")
def retriever(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("index")
    build_index(CHUNKS, index_dir, FakeEmbedder())
    return Retriever(index_dir, FakeEmbedder())


@pytest.fixture
def no_router_no_reranker(monkeypatch):
    monkeypatch.setattr(retrieval, "load_router", lambda: None)
    monkeypatch.setattr(retrieval, "load_reranker", lambda: None)


def test_tokenize_keeps_spec_terms():
    tokens = tokenize("Cause #9: T3510 in §9.11.3.2, 5GMM-REGISTERED, S-NSSAI and the UE")
    for t in ("9", "t3510", "9.11.3.2", "5gmm-registered", "5gmm", "registered", "s-nssai", "ue"):
        assert t in tokens
    assert "the" not in tokens


def test_rrf_rewards_items_in_both_lists():
    fused = [item for item, _ in rrf([["a", "b", "c"], ["b", "d"]])]
    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c", "d"}


def test_index_matches_chunks(retriever):
    n = sum(1 for line in open(CHUNKS, encoding="utf-8") if line.strip())
    assert retriever.collection.count() == n == len(retriever.chunks)
    assert retriever.manifest["embedding_model"] == FakeEmbedder.name


@pytest.mark.parametrize("hybrid", [True, False])
def test_contract_output(retriever, no_router_no_reranker, hybrid):
    results = retriever.retrieve("timers of 5GS mobility management", 5, hybrid=hybrid)
    assert len(results) == 5
    assert [r["rank"] for r in results] == [1, 2, 3, 4, 5]
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    for r in results:
        assert {"chunk_id", "spec", "section", "title", "text", "score", "rank"} <= set(r)


def test_bm25_finds_exact_timer(retriever):
    best = retriever.bm25_search("T3512 timer value", None, 3)
    assert best and retriever.by_id[best[0][0]]["section"] == "10.2"


def test_hybrid_finds_cause_9(retriever, no_router_no_reranker):
    results = retriever.retrieve("What does cause #9 mean in 5GMM?", 5)
    assert {"9.11.3.2", "A.1"} & {r["section"] for r in results}


def test_routing_filters_spec(retriever, monkeypatch):
    monkeypatch.setattr(retrieval, "load_router", lambda: (lambda q: ["TS 23.501"]))
    monkeypatch.setattr(retrieval, "load_reranker", lambda: None)
    results = retriever.retrieve("registration request", 3, routing_mode="hard")
    assert results and all(r["spec"] == "TS 23.501" for r in results)


def test_soft_routing_keeps_other_spec(retriever, monkeypatch):
    monkeypatch.setattr(retrieval, "load_router", lambda: (lambda q: ["TS 23.501"]))
    monkeypatch.setattr(retrieval, "load_reranker", lambda: None)
    results = retriever.retrieve("registration request", 10, routing_mode="soft")
    specs = {r["spec"] for r in results}
    assert specs == {"TS 23.501", "TS 24.501"}


def test_routing_off_searches_everything(retriever, monkeypatch):
    monkeypatch.setattr(retrieval, "load_router", lambda: (lambda q: ["TS 23.501"]))
    monkeypatch.setattr(retrieval, "load_reranker", lambda: None)
    results = retriever.retrieve("timers of 5GS mobility management", 5, routing=False)
    assert any(r["spec"] == "TS 24.501" for r in results)


def test_reranker_decides_final_order(retriever, monkeypatch):
    def fake_rerank(question, chunks, top_n):
        ordered = sorted(chunks, key=lambda c: c["chunk_id"])
        return [{**c, "rerank_score": float(len(ordered) - i)} for i, c in enumerate(ordered)][:top_n]

    monkeypatch.setattr(retrieval, "load_router", lambda: None)
    monkeypatch.setattr(retrieval, "load_reranker", lambda: fake_rerank)
    results = retriever.retrieve("timers", 4)
    ids = [r["chunk_id"] for r in results]
    assert ids == sorted(ids) and len(ids) == 4


def test_missing_components_are_skipped(retriever, no_router_no_reranker):
    assert len(retriever.retrieve("5GMM cause", 3, rerank=True, routing=True)) == 3


def test_wrong_embedder_is_refused(retriever, tmp_path):
    class Other(FakeEmbedder):
        name = "other-model"

    index_dir = tmp_path / "idx"
    build_index(CHUNKS, index_dir, FakeEmbedder())
    with pytest.raises(ValueError, match="built with"):
        Retriever(index_dir, Other())


def test_manifest_written(tmp_path):
    manifest = build_index(CHUNKS, tmp_path, FakeEmbedder())
    saved = json.loads((tmp_path / config.INDEX_MANIFEST.name).read_text(encoding="utf-8"))
    assert saved == manifest and saved["n_chunks"] > 0


def test_cap_per_section_keeps_order():
    chunks = [{"spec": "TS 24.501", "section": s, "chunk_id": str(i)} for i, s in enumerate(["4.4", "4.4", "4.4", "5.5", "4.4"])]
    kept = cap_per_section(chunks, max_per_section=2)
    assert [c["chunk_id"] for c in kept] == ["0", "1", "3"]


def test_diverse_limits_chunks_per_section(retriever, no_router_no_reranker):
    results = retriever.retrieve("5GMM cause timers registration", 10)
    sections = [(c["spec"], c["section"]) for c in results]
    assert max(sections.count(s) for s in sections) <= config.MAX_PER_SECTION
