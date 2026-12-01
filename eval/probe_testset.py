"""Drafting-time sanity check: python -m eval.probe_testset eval/testset.json
Shows where the first expected section lands in the top 10 (no reranker)."""
import json
import sys

from src.rag.retrieval import Retriever
from src.rag.routing import route

data = json.load(open(sys.argv[1], encoding="utf-8"))
retriever = Retriever()
for q in data:
    if q["type"] == "out_of_corpus":
        continue
    results = retriever.retrieve(q["question"], k=10, rerank=False)
    gold = {(e["spec"], e["section"]) for e in q["expected"]}
    rank = next((c["rank"] for c in results if (c["spec"], c["section"]) in gold), None)
    print(f"{q['id']:8} first gold hit: rank {rank or '>10':>3}   route={[s[3:] for s in route(q['question'])]}")
    if rank is None:
        print("         top 3 instead:", [f"§{c['section']}" for c in results[:3]])