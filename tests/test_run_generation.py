import json

from eval.run_generation import run

QS = [{"id": "A", "type": "simple", "question": "qa"}, {"id": "B", "type": "simple", "question": "qb"}]


def test_run_saves_resumes_and_retries(tmp_path):
    calls = []

    def flaky(question, **flags):
        calls.append(question)
        if question == "qb" and calls.count("qb") == 1:
            raise RuntimeError("llm down")
        return {"question": question, "answer": "x", "refused": False, "citations": []}

    run(QS, ["full"], tmp_path, ask_fn=flaky)
    rows = [json.loads(l) for l in (tmp_path / "full.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["A", "B"] and "error" in rows[1]

    run(QS, ["full"], tmp_path, ask_fn=flaky)                       # resume: A is skipped, B is retried
    rows = [json.loads(l) for l in (tmp_path / "full.jsonl").read_text().splitlines()]
    assert [r["id"] for r in rows] == ["A", "B"] and "error" not in rows[1]
    assert calls == ["qa", "qb", "qb"]


def test_flags_follow_the_config_name(tmp_path):
    seen = {}
    run(QS[:1], ["full_no_rerank"], tmp_path, ask_fn=lambda q, **f: seen.update(f) or {"refused": True})
    assert seen == {"hybrid": True, "rerank": False, "routing": True}


def test_stops_after_repeated_failures(tmp_path):
    import pytest

    def broken(question, **flags):
        raise RuntimeError("bug")

    many = [{"id": str(i), "type": "simple", "question": "q"} for i in range(10)]
    with pytest.raises(SystemExit, match="3 failures in a row"):
        run(many, ["full", "vector_only"], tmp_path, ask_fn=broken)
    assert len((tmp_path / "full.jsonl").read_text().splitlines()) == 3
    assert not (tmp_path / "vector_only.jsonl").exists()