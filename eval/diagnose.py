"""Rank of a target chunk at each stage.
    python -m eval.diagnose "What is the value of timer T3580, and what starts and stops it?" TS24.501_10.3_1
"""
import sys
from src.rag.retrieval import Retriever, query_identifiers
from src.rag.reranking import get_model
from src.rag.retrieval import focus_table_text


def pos(ids, target):
    return ids.index(target) + 1 if target in ids else None


def main(question: str, target: str) -> None:
    r = Retriever()
    print("identifiers -> chunks containing them:",
          {t: len(r.chunks_with_term(t)) for t in query_identifiers(question)})
    matched = r.identifier_matches(question)
    print("chunks matched:", len(matched), "| target matched:", target in matched)
    print("vector rank:", pos([c for c, _ in r.vector_search(question, None, 500)], target))
    print("bm25 rank  :", pos([c for c, _ in r.bm25_search(question, None, 500)], target))
    fused = r.retrieve(question, 500, rerank=False, diverse=False)
    print("fused rank :", pos([c["chunk_id"] for c in fused], target))
    reranked = r.retrieve(question, 500, rerank=True, diverse=False)
    print("in reranker pool:", target in [c["chunk_id"] for c in reranked],
          "| reranked rank:", pos([c["chunk_id"] for c in reranked], target))
    text = r.by_id[target]["text"]
    focused = focus_table_text(text, query_identifiers(question))
    model = get_model()
    print("target rerank score, full chunk:", float(model.predict([(question, text)])[0]))
    if focused:
        print("target rerank score, focused  :", float(model.predict([(question, focused)])[0]))
    print("\nFINAL top-5:")
    for c in r.retrieve(question, 5):
        print(f"  {c['rank']}. {c['chunk_id']:28s} {c['score']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])