"""Tests for the retrieval metrics, with a fake retrieve function."""
from eval.eval_retrieval import all_specs_found, evaluate_config, first_hit_rank, is_hit

EXPECTED = [{"spec": "TS 24.501", "section": "5.5.1.2"}]
CFG = {"config": "test", "hybrid": True, "routing": True, "routing_mode": "soft", "rerank": False, "diverse": True}


def chunk(spec, section, rank):
    return {"spec": spec, "section": section, "rank": rank}


def test_subsection_counts_as_hit():
    assert is_hit(chunk("TS 24.501", "5.5.1.2.4", 1), EXPECTED)
    assert is_hit(chunk("TS 24.501", "5.5.1.2", 1), EXPECTED)
    assert not is_hit(chunk("TS 24.501", "5.5.1.20", 1), EXPECTED)
    assert not is_hit(chunk("TS 23.501", "5.5.1.2", 1), EXPECTED)


def test_first_hit_rank():
    results = [chunk("TS 23.501", "6.2.1", 1), chunk("TS 24.501", "5.5.1.2.2", 2)]
    assert first_hit_rank(results, EXPECTED) == 2
    assert first_hit_rank(results[:1], EXPECTED) is None


def test_recall_and_mrr():
    questions = [
        {"id": "a", "type": "simple", "question": "hit at 1", "expected": EXPECTED},
        {"id": "b", "type": "simple", "question": "hit at 4", "expected": EXPECTED},
        {"id": "c", "type": "cross", "question": "miss", "expected": EXPECTED},
    ]
    hit_rank = {"hit at 1": 1, "hit at 4": 4, "miss": None}

    def fake_retrieve(question, k, **flags):
        return [chunk("TS 24.501", "5.5.1.2" if i == hit_rank[question] else "9.9", i) for i in range(1, k + 1)]

    row, details = evaluate_config(questions, fake_retrieve, CFG, ks=(1, 3, 5))
    assert row["recall@1"] == round(1 / 3, 3)
    assert row["recall@3"] == round(1 / 3, 3)
    assert row["recall@5"] == round(2 / 3, 3)
    assert row["mrr"] == round((1 + 1 / 4) / 3, 3)
    assert [d["first_hit_rank"] for d in details] == [1, 4, None]


def test_all_specs_found():
    expected = [{"spec": "TS 23.501", "section": "5.3.2"}, {"spec": "TS 24.501", "section": "5.5.1.2"}]
    one_spec = [chunk("TS 23.501", "5.3.2.1", 1), chunk("TS 24.501", "4.4", 2)]
    both = one_spec + [chunk("TS 24.501", "5.5.1.2.2", 3)]
    assert not all_specs_found(one_spec, expected)
    assert all_specs_found(both, expected)


def test_both_specs_metric_ignores_single_spec_questions():
    cross = [{"spec": "TS 23.501", "section": "5.3.2"}, {"spec": "TS 24.501", "section": "5.5.1.2"}]
    questions = [
        {"id": "a", "type": "simple", "question": "single", "expected": EXPECTED},
        {"id": "b", "type": "cross", "question": "cross", "expected": cross},
    ]

    def fake_retrieve(question, k, **flags):
        return [chunk("TS 24.501", "5.5.1.2", 1), chunk("TS 23.501", "5.3.2", 2)][:k]

    row, details = evaluate_config(questions, fake_retrieve, CFG, ks=(1, 3), top_k=2)
    assert row["both_specs@2"] == 1.0
    assert details[0]["all_specs_top_k"] is None


def test_overrides_apply_only_during_the_run():
    from src.rag import config
    before = config.TOP_K
    seen = []

    def fake_retrieve(question, k, **flags):
        seen.append(config.TOP_K)
        return [chunk("TS 24.501", "5.5.1.2", 1)]

    questions = [{"id": "a", "type": "simple", "question": "q", "expected": EXPECTED}]
    row, _ = evaluate_config(questions, fake_retrieve, {**CFG, "overrides": {"TOP_K": 99}}, ks=(1,))
    assert seen == [99] and config.TOP_K == before and row["overrides"] == "TOP_K=99"
