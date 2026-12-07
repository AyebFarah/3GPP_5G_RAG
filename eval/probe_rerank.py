"""Score one table chunk under different reranker inputs.
    python -m eval.probe_rerank "<question>" <chunk_id>
"""
import sys
from src.rag import config
from src.rag.indexing import load_chunks, tokenize
from src.rag.reranking import get_model
from src.rag.retrieval import focus_table_text, query_identifiers


def keyed(text: str, ids: list[str]) -> str:
    """Rewrite matching rows as 'HEADER: value; HEADER: value' (assumes lines = tag, caption, header, rows...)."""
    lines = text.split("\n")
    header = [h.strip() for h in lines[2].split(" | ")]
    rows = []
    for line in lines[3:]:
        if set(ids) & set(tokenize(line)):
            cells = [c.strip() for c in line.split(" | ")]
            rows.append("; ".join(f"{h}: {c}" for h, c in zip(header, cells) if c))
    return f"{lines[0]} {lines[1]}\n" + "\n".join(rows)


question, target = sys.argv[1], sys.argv[2]
chunk = next(c for c in load_chunks(config.CHUNKS_FILE) if c["chunk_id"] == target)
ids = query_identifiers(question)
print("=== CHUNK TEXT (first 1500 chars) ===")
print(chunk["text"][:1500])

focused = focus_table_text(chunk["text"], ids) or chunk["text"]
variants = {
    "full chunk": (question, chunk["text"]),
    "focused rows": (question, focused),
    "keyed rows (HEADER: value)": (question, keyed(chunk["text"], ids)),
    "keyed + query w/ table words": (question + " cause of start, normal stop, timer value", keyed(chunk["text"], ids)),
    "focused + query w/ table words": (question + " cause of start, normal stop, timer value", focused),
}
model = get_model()
print("\n=== RERANK SCORES (5th place in the final top-5 was ~0.49) ===")
for name, pair in variants.items():
    print(f"{float(model.predict([pair])[0]):.4f}  {name}")
print("\n=== KEYED TEXT ===")
print(keyed(chunk["text"], ids))