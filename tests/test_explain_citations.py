from eval.eval_generation import section_hit
from eval.explain_citations import classify

IDX = {"c1": ("TS 24.501", "5.5.1.2.4"), "c2": ("TS 24.501", "9.9")}
Q = {"id": "Q", "expected": [{"spec": "TS 24.501", "section": "5.5.1.2"}]}


def cite(spec, sec):
    return {"spec": spec, "section": sec, "chunk_id": "x"}


def kind(row):
    return classify(Q, {"context_chunk_ids": ["c1", "c2"], **row}, IDX, section_hit)


def test_four_situations():
    assert kind({"citations": [cite("TS 24.501", "5.5.1.2.4")], "invalid_citations": []})["kind"] == "correct"
    assert kind({"citations": [], "invalid_citations": []})["kind"] == "no_citation"
    assert kind({"citations": [cite("TS 24.501", "9.9")], "invalid_citations": []})["kind"] == "other_section"
    assert kind({"citations": [], "invalid_citations": [cite("TS 23.501", "9.1")]})["kind"] == "has_invalid"


def test_expected_in_context_flag():
    assert kind({"citations": [], "invalid_citations": []})["expected_in_context"] is True
    out = classify(Q, {"context_chunk_ids": ["c2"], "citations": [], "invalid_citations": []}, IDX, section_hit)
    assert out["expected_in_context"] is False