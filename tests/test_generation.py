from src.rag import config
from src.rag.generation import answer, build_context, extract_citations, is_refusal

CHUNKS = [
    {"chunk_id": "TS24.501_A.1_0", "spec": "TS 24.501", "section": "A.1", "title": "Causes",
     "text": "[TS 24.501 §A.1 Causes]\nCause #9 - UE identity cannot be derived by the network."},
    {"chunk_id": "TS24.501_9.11.3.2_0", "spec": "TS 24.501", "section": "9.11.3.2", "title": "5GMM cause",
     "text": "[TS 24.501 §9.11.3.2 5GMM cause]\ncoded as a table"},
]


def test_extract_citations_variants():
    t = "x [TS 24.501 §A.1] y [TS 24.501 §A.1, §9.11.3.2] z [TS 23.501 §5.9.4]"
    assert extract_citations(t) == [("TS 24.501", "A.1"), ("TS 24.501", "9.11.3.2"), ("TS 23.501", "5.9.4")]


def test_is_refusal():
    assert is_refusal(config.REFUSAL)
    assert is_refusal('"' + config.REFUSAL + '"')
    assert not is_refusal("Cause #9 means X [TS 24.501 §A.1]. " + config.REFUSAL)


def test_context_has_tags_and_no_duplicate_header():
    ctx = build_context(CHUNKS)
    assert "Passage 1 [TS 24.501 §A.1] Causes" in ctx
    assert ctx.count("[TS 24.501 §A.1 Causes]") == 0


def test_valid_answer():
    r = answer("q", CHUNKS, llm_fn=lambda s, u: "It means X. [TS 24.501 §A.1]")
    assert not r["refused"] and r["invalid_citations"] == []
    assert r["citations"] == [{"spec": "TS 24.501", "section": "A.1", "chunk_id": "TS24.501_A.1_0"}]
    assert r["context_chunk_ids"] == ["TS24.501_A.1_0", "TS24.501_9.11.3.2_0"]


def test_citation_not_in_context_is_flagged():
    r = answer("q", CHUNKS, llm_fn=lambda s, u: "X [TS 24.501 §A.1] and Y [TS 24.501 §5.5.1.2]")
    assert [c["section"] for c in r["citations"]] == ["A.1"]
    assert r["invalid_citations"] == [{"spec": "TS 24.501", "section": "5.5.1.2"}]


def test_refusal_is_exact_and_has_no_citations():
    r = answer("q", CHUNKS, llm_fn=lambda s, u: config.REFUSAL + " ")
    assert r["refused"] and r["answer"] == config.REFUSAL and r["citations"] == []


def test_no_chunks_means_refusal_without_calling_llm():
    def boom(s, u):
        raise AssertionError("LLM must not be called")
    assert answer("q", [], llm_fn=boom)["refused"]


def test_prompt_version_switch(monkeypatch):
    from src.rag import generation
    monkeypatch.setattr(config, "PROMPT_VERSION", 1, raising=False)
    assert generation.system_prompt() == generation.SYSTEM_PROMPT_V1
    monkeypatch.setattr(config, "PROMPT_VERSION", 2, raising=False)
    assert generation.system_prompt() == generation.SYSTEM_PROMPT_V2
    assert "EVERY sentence" in generation.SYSTEM_PROMPT_V2 and "EVERY sentence" not in generation.SYSTEM_PROMPT_V1


def test_retry_when_no_valid_citation(monkeypatch):
    monkeypatch.setattr(config, "CITATION_RETRY", True, raising=False)
    replies = iter(["It means X.", "It means X. [TS 24.501 §A.1]"])
    calls = []

    def llm_fn(system, user):
        calls.append(user)
        return next(replies)

    r = answer("q", CHUNKS, llm_fn=llm_fn)
    assert len(calls) == 2 and "It means X." in calls[1] and "no valid citation" in calls[1]
    assert r["answer"].endswith("[TS 24.501 §A.1]") and r["config"]["retried"] is True
    assert [c["section"] for c in r["citations"]] == ["A.1"]


def test_no_retry_by_default_or_when_citation_ok(monkeypatch):
    calls = []

    def llm_fn(system, user):
        calls.append(1)
        return "It means X."

    monkeypatch.setattr(config, "CITATION_RETRY", False, raising=False)
    r = answer("q", CHUNKS, llm_fn=llm_fn)
    assert len(calls) == 1 and r["citations"] == [] and r["config"]["citation_retry"] is False
    monkeypatch.setattr(config, "CITATION_RETRY", True, raising=False)
    calls.clear()
    answer("q", CHUNKS, llm_fn=lambda s, u: calls.append(1) or "ok [TS 24.501 §A.1]")
    assert len(calls) == 1