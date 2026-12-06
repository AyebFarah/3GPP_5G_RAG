from eval.eval_generation import aggregate, citation_correctness, parse_json, score_row, section_hit

EXP = [{"spec": "TS 24.501", "section": "5.5.1.2"}]
Q = {"id": "Q1", "type": "simple", "question": "q", "reference_answer": "ref", "expected": EXP}
OOC = {"id": "O1", "type": "out_of_corpus", "question": "q", "reference_answer": "x", "expected": []}


def cite(sec, spec="TS 24.501"):
    return {"spec": spec, "section": sec, "chunk_id": "c"}


def test_section_hit_rules():
    assert section_hit("5.5.1.2.4", "5.5.1.2") and section_hit("5.5.1.2", "5.5.1.2")
    assert not section_hit("5.5.1.20", "5.5.1.2") and not section_hit("5.5.1", "5.5.1.2")
    assert section_hit("A.1", "Annex A") and not section_hit("B.1", "Annex A")


def test_citation_correctness_counts_invalid_as_wrong():
    row = {"citations": [cite("5.5.1.2.4"), cite("9.9")], "invalid_citations": [{"spec": "TS 24.501", "section": "1"}]}
    assert abs(citation_correctness(row, EXP) - 1 / 3) < 1e-9
    assert citation_correctness({"citations": [], "invalid_citations": []}, EXP) == 0.0
    assert citation_correctness({"citations": [cite("5.5.1.2.4", "TS 23.501")], "invalid_citations": []}, EXP) == 0.0


def test_scoring_and_aggregation_with_stub_judge():
    def ask(system, user):
        return '{"supported": true}' if "PASSAGES" in user else '{"verdict": "partial"}'
    chunks = {"c": {"text": "t"}}
    good = score_row(Q, {"refused": False, "answer": "a", "citations": [cite("5.5.1.2.2")], "invalid_citations": [],
                         "context_chunk_ids": ["c"]}, chunks, ask)
    refused_answerable = score_row({**Q, "id": "Q2"}, {"refused": True}, chunks, ask)
    ok_refusal = score_row(OOC, {"refused": True}, chunks, ask)
    bad_refusal = score_row({**OOC, "id": "O2"}, {"refused": False, "answer": "x", "citations": []}, chunks, ask)
    assert good["citation_correctness"] == 1.0 and good["faithfulness"] == 1.0 and good["answer_correctness"] == 0.5
    assert refused_answerable["answer_correctness"] == 0.0
    agg = aggregate("full", {"hybrid": True, "rerank": True, "routing": True}, 5,
                    [good, refused_answerable, ok_refusal, bad_refusal], judged=True)
    assert agg["refusal_accuracy"] == 0.5 and agg["false_refusal_rate"] == 0.5
    assert agg["answer_correctness"] == 0.25 and agg["faithfulness"] == 1.0 and agg["n_questions"] == 4


def test_parse_json_tolerates_chatter():
    assert parse_json('Sure! {"supported": false, "unsupported": []} done') == {"supported": False, "unsupported": []}
    assert parse_json("no json here") is None