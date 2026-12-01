from src.rag.reranking import rerank


class StubModel:                         # scores = number of question words found in the chunk
    def predict(self, pairs):
        return [sum(w in text.lower() for w in q.lower().split()) for q, text in pairs]


def test_rerank_orders_and_cuts():
    chunks = [{"chunk_id": "a", "text": "nothing here"},
              {"chunk_id": "b", "text": "the upf forwards user data"},
              {"chunk_id": "c", "text": "upf"}]
    out = rerank("what does the upf forward", chunks, 2, model=StubModel())
    assert [c["chunk_id"] for c in out] == ["b", "c"]
    assert all("rerank_score" in c for c in out)
    assert out[0]["rerank_score"] >= out[1]["rerank_score"]
    assert "rerank_score" not in chunks[0]          # inputs are not modified


def test_rerank_empty():
    assert rerank("q", [], 5, model=StubModel()) == []