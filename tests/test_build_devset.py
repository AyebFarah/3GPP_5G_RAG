from eval.build_devset import build, overlaps

TEST = [{"id": "S24-01", "expected": [{"spec": "TS 24.501", "section": "5.5.1.2"}]},
        {"id": "S23-07", "expected": [{"spec": "TS 23.501", "section": "5.3.2.2"}]}]


def test_overlap_in_both_directions():
    assert overlaps("TS 24.501", "5.5.1.2.4", TEST) == ["S24-01"]      # inside a test section
    assert overlaps("TS 23.501", "5.3", TEST) == ["S23-07"]            # contains a test section
    assert overlaps("TS 24.501", "9.11.3.2", TEST) == []
    assert overlaps("TS 23.501", "5.5.1.2", TEST) == []                # same number, other spec


def test_build_copies_refuses_and_warns():
    qs = [{"id": "D-01", "question": "q", "type": "simple", "expected": [("TS 24.501", "9.11.3.2")],
           "reference": [("TS 24.501", "9.11.3.2", 0, 1)]},
          {"id": "D-02", "question": "q", "type": "simple", "expected": [("TS 24.501", "5.5.1.2.2")],
           "reference": [("TS 24.501", "5.5.1.2.2", 0, 0)]},
          {"id": "D-03", "question": "q", "type": "out_of_corpus", "expected": [], "refuse": True},
          {"id": "D-04", "question": "q", "type": "simple", "expected": [("TS 24.501", "1")], "reference": [("x", "y", 0, 0)]}]
    data, warnings = build(qs, TEST, lambda spec, sec, a, b: "" if spec == "x" else f"text {sec} {a}-{b}", "REFUSED")
    assert data[0]["reference_answer"] == "text 9.11.3.2 0-1"
    assert data[0]["expected"] == [{"spec": "TS 24.501", "section": "9.11.3.2"}]
    assert data[2]["reference_answer"] == "REFUSED" and data[2]["expected"] == []
    assert any("D-02" in w and "overlaps the TEST set" in w for w in warnings)
    assert any("D-04" in w and "EMPTY" in w for w in warnings)
    assert not any("D-01" in w for w in warnings)


def test_grep_parts_use_the_grep_function():
    qs = [{"id": "D-01", "question": "q", "type": "simple", "expected": [("TS 24.501", "10.3")],
           "reference": [("grep", "TS 24.501", "10.3", "T3580")]}]
    data, warnings = build(qs, TEST, lambda *a: "WRONG", "R", grep_fn=lambda spec, sec, kw: f"row {kw} in {sec}")
    assert data[0]["reference_answer"] == "row T3580 in 10.3" and warnings == []


def test_grep_section_returns_matching_rows(tmp_path, monkeypatch):
    import json
    from src.rag import config
    from eval import excerpt as ex
    monkeypatch.setattr(config, "PARSED_DIR", tmp_path)
    doc = {"sections": [{"section": "10.3", "title": "t", "blocks": [
        {"type": "paragraph", "text": "intro about T3580 here"},
        {"type": "table", "caption": "c", "rows": [["TIMER", "VALUE"], ["T3580", "16s"], ["T3581", "8s"]]}]}]}
    (tmp_path / config.SPECS["TS 24.501"]["out"]).write_text(json.dumps(doc))
    assert ex.grep_section("TS 24.501", "10.3", "T3580") == "intro about T3580 here\nT3580 | 16s"
