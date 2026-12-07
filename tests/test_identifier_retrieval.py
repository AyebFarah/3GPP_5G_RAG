import pytest
from rank_bm25 import BM25Okapi

from src.rag import config
from src.rag.indexing import tokenize
from src.rag.retrieval import Retriever, query_identifiers
from src.rag.retrieval import focus_table_text
from src.rag.reranking import rerank


def chunk(cid, spec, section, text, kind="text"):
    return {"chunk_id": cid, "spec": spec, "section": section, "title": "t", "type": kind, "text": text}


def make_retriever(chunks):
    r = Retriever.__new__(Retriever)          # skip the real index loading
    r.chunks = chunks
    r.by_id = {c["chunk_id"]: c for c in chunks}
    r.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    r._term_chunks = {}
    return r


def corpus(timer="T3580", table_id="TS24.501_10.3_1", table_section="10.3"):
    prose = [chunk(f"TS24.501_6.4.1.{i % 3 + 2}_{i}", "TS 24.501", f"6.4.1.{i % 3 + 2}",
                   f"The UE shall start timer {timer} and wait. {timer} expires. ({i})") for i in range(30)]
    filler = [chunk(f"TS23.501_5.{i}_0", "TS 23.501", f"5.{i}", f"network function discussion {i}")
              for i in range(100)]
    table = chunk(table_id, "TS 24.501", table_section,
                  f"TIMER NUM. | TIMER VALUE | CAUSE OF START\n{timer} | 16 s | Transmission of REQUEST", "table")
    return prose + filler + [table]            # table last = worst fused position


def candidates_of(chunks):
    return [{**c, "score": 1 / (60 + i)} for i, c in enumerate(chunks)]


def test_query_identifiers():
    q = "What is the value of timer T3580, and what starts and stops it?"
    assert query_identifiers(q) == ["t3580"]
    assert query_identifiers("What is the role of the UPF?") == []
    assert query_identifiers("What does cause #9 mean?") == []


def test_t3580_table_chunk_enters_reranker_pool():
    chunks = corpus()
    r = make_retriever(chunks)
    cands = candidates_of(chunks)
    assert "TS24.501_10.3_1" not in [c["chunk_id"] for c in cands[:60]]       # the bug
    pool = r.add_identifier_chunks("What is the value of timer T3580, and what starts and stops it?",
                                   cands, 60, 20)
    ids = [c["chunk_id"] for c in pool]
    assert "TS24.501_10.3_1" in ids
    assert len(pool) == 60 and len(set(ids)) == 60                            # same cost, no duplicates


def test_other_identifier_and_section_diversity():
    chunks = corpus(timer="T3510", table_id="TS24.501_10.2_0", table_section="10.2")
    r = make_retriever(chunks)
    pool = r.add_identifier_chunks("What starts and stops T3510?", candidates_of(chunks), 60, 5)
    assert "TS24.501_10.2_0" in [c["chunk_id"] for c in pool]   # one chunk per section comes first


def test_question_without_identifier_is_unchanged():
    chunks = corpus()
    cands = candidates_of(chunks)
    pool = make_retriever(chunks).add_identifier_chunks("What is the role of the UPF?", cands, 60, 20)
    assert [c["chunk_id"] for c in pool] == [c["chunk_id"] for c in cands[:60]]


def test_too_common_identifier_is_ignored(monkeypatch):
    monkeypatch.setattr(config, "IDENTIFIER_MAX_CHUNKS", 10)
    chunks = [chunk(f"TS24.501_5.{i}_0", "TS 24.501", f"5.{i}", f"5GMM procedure {i}") for i in range(15)]
    assert make_retriever(chunks).identifier_matches("What is 5GMM?") == []


def test_feature_can_be_switched_off():
    chunks = corpus()
    cands = candidates_of(chunks)
    pool = make_retriever(chunks).add_identifier_chunks("timer T3580?", cands, 60, 0)
    assert [c["chunk_id"] for c in pool] == [c["chunk_id"] for c in cands[:60]]


# --- Real index (skipped if not built) -----------------------------------------------
INDEX = config.INDEX_DIR / config.INDEX_MANIFEST.name


@pytest.mark.skipif(not INDEX.exists(), reason="index not built")
def test_real_t3580():
    from src.rag.retrieval import retrieve
    ids = [c["chunk_id"] for c in retrieve("What is the value of timer T3580, and what starts and stops it?", 5)]
    assert "TS24.501_10.3_1" in ids


@pytest.mark.skipif(not INDEX.exists(), reason="index not built")
def test_real_t3510_generalization():
    # Generalization probe (I could not run it): a failure here would point at the reranker, not at this test.
    from src.rag.retrieval import retrieve
    sections = [c["section"] for c in retrieve("What is the value of timer T3510, and what starts and stops it?", 5)]
    assert "10.2" in sections


TABLE = ("[TS 24.501 §10.3 Timers]\nTable 10.3.1: 5GSM timers\nTIMER NUM. | VALUE\n"
         "T3580 | 16 s | start on REQUEST\nT3581 | 16 s | start on MODIFICATION")


def test_focus_table_text_keeps_header_and_matching_row():
    out = focus_table_text(TABLE, ["t3580"])
    assert "T3580" in out and "TIMER NUM." in out and "T3581" not in out


def test_focus_table_text_none_without_match():
    assert focus_table_text(TABLE, ["t9999"]) is None


def test_rerank_scores_focused_text_but_returns_original():
    seen = []

    class Model:
        def predict(self, pairs):
            seen.extend(p[1] for p in pairs)
            return [1.0]

    out = rerank("q", [{"chunk_id": "x", "text": "full", "rerank_text": "short"}], 1, model=Model())
    assert seen == ["short"] and out[0]["text"] == "full" and "rerank_text" not in out[0]