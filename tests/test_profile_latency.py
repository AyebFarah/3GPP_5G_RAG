import time

from eval.profile_latency import profile


def test_profile_reports_every_stage():
    def slow(ms):
        def f(*a, **k):
            time.sleep(ms / 1000)
            return [{"x": 1}]
        return f
    out = profile(["q"], 1, slow(1), slow(2), slow(5), slow(10), n_rerank=3)
    assert set(out) == {"route", "vector only", "+ hybrid (BM25 + fusion)", "+ routing",
                        "reranker alone", "LLM answer"}
    assert out["LLM answer"] >= out["route"]
