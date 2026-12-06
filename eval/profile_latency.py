"""Where does the time go?   python -m eval.profile_latency [--repeats 3]

Times each stage of the pipeline on a few questions, after a warm-up (models already loaded).
It uses only the public functions (route, retrieve, rerank, answer), so it keeps working if the
internals of retrieval.py change. Stage cost = difference between two configurations.
"""
from __future__ import annotations

import argparse
import statistics
import time

QUESTIONS = [
    "What does cause #9 mean in 5GMM?",
    "What is the role of the UPF?",
    "What is the value of timer T3510 and when is it started?",
    "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF.",
]


def median_ms(fn, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def profile(questions, repeats, route_fn, retrieve_fn, rerank_fn, answer_fn, n_rerank=30) -> dict:
    rows = {k: [] for k in ("route", "vector only", "+ hybrid (BM25 + fusion)", "+ routing",
                            "reranker alone", "LLM answer")}
    for q in questions:
        retrieve_fn(q, hybrid=True, rerank=False, routing=False)          # warm-up
        rows["route"].append(median_ms(lambda: route_fn(q), repeats))
        rows["vector only"].append(median_ms(
            lambda: retrieve_fn(q, hybrid=False, rerank=False, routing=False), repeats))
        rows["+ hybrid (BM25 + fusion)"].append(median_ms(
            lambda: retrieve_fn(q, hybrid=True, rerank=False, routing=False), repeats))
        rows["+ routing"].append(median_ms(
            lambda: retrieve_fn(q, hybrid=True, rerank=False, routing=True), repeats))
        candidates = retrieve_fn(q, k=n_rerank, hybrid=True, rerank=False, routing=True)
        rows["reranker alone"].append(median_ms(lambda: rerank_fn(q, candidates, 5), repeats))
        top5 = retrieve_fn(q, hybrid=True, rerank=True, routing=True)
        rows["LLM answer"].append(median_ms(lambda: answer_fn(q, top5), 1))   # slow: once
    return {k: statistics.median(v) for k, v in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    from src.rag import config
    from src.rag.generation import answer
    from src.rag.reranking import rerank
    from src.rag.retrieval import retrieve
    from src.rag.routing import route

    start = time.perf_counter()
    retrieve(QUESTIONS[0], hybrid=True, rerank=True, routing=True)        # loads every model
    print(f"cold start (load embedding model, index, reranker): {time.perf_counter() - start:.1f} s "
          "-> paid once per process, NOT per question\n")
    result = profile(QUESTIONS, args.repeats, route, retrieve, rerank, answer,
                     n_rerank=getattr(config, "RERANK_CANDIDATES", 30))
    print(f"{'stage':32}{'median ms':>12}")
    for stage, ms in result.items():
        print(f"{stage:32}{ms:12.1f}")
    print("\nstage cost of hybrid = row 3 - row 2; of routing = row 4 - row 3; reranking = 'reranker alone'.")


if __name__ == "__main__":
    main()
