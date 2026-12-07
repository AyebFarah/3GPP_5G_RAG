from src.rag.retrieval import key_table_text

TABLE = ("[TS 24.501 §10.3 Timers]\nTable 10.3.1: Timers\n"
         "TIMER NUM. | TIMER VALUE | STATE\n"
         "T3580 | 16s | ACTIVE PENDING\n"
         "T3581 | 5s | MODIFICATION PENDING")

def test_keys_every_row():
    out = key_table_text(TABLE)
    assert "TIMER NUM.: T3580; TIMER VALUE: 16s; STATE: ACTIVE PENDING" in out
    assert "TIMER NUM.: T3581" in out

def test_identifier_keeps_only_matching_row():
    out = key_table_text(TABLE, ["t3580"])
    assert "T3580" in out and "T3581" not in out

def test_different_column_count_and_no_table():
    assert "A: 1; B: 2; C: 3" in key_table_text("[x]\ncap\nA | B | C\n1 | 2 | 3")
    assert key_table_text("[x]\nplain text only") is None