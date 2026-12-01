"""The whole chain in one call: routing -> hybrid search -> rerank -> LLM. Used by the eval and the app.

    python -m src.rag.pipeline "What does cause #9 mean in 5GMM?"
"""
from __future__ import annotations

import json
import sys

from src.rag import config
from src.rag.generation import answer
from src.rag.retrieval import retrieve


def ask(question: str, k: int = config.TOP_K, *, hybrid: bool = True,
        rerank: bool = True, routing: bool = True) -> dict:
    chunks = retrieve(question, k, hybrid=hybrid, rerank=rerank, routing=routing)
    return answer(question, chunks, run_config={"hybrid": hybrid, "rerank": rerank, "routing": routing, "k": k})


if __name__ == "__main__":
    print(json.dumps(ask(" ".join(sys.argv[1:])), indent=2, ensure_ascii=False))