"""Tests for chunking, on the parsed-spec fixtures."""
import json

import pytest

from src.rag import config
from src.rag.chunking import (
    annotate_bits,
    check_unique_ids,
    chunk_document,
    load_parsed,
    pack_table,
    pack_text,
)

FIXTURES = [
    config.FIXTURES_DIR / "parsed_sample_ts23501.json",
    config.FIXTURES_DIR / "parsed_sample_ts24501.json",
]
CHUNK_KEYS = {
    "chunk_id": str, "spec": str, "release": str, "version": str, "section": str, "title": str,
    "section_path": list, "type": str, "part": int, "n_parts": int, "text": str, "n_words": int,
}


@pytest.fixture(scope="module")
def chunks():
    out = []
    for path in FIXTURES:
        out += chunk_document(load_parsed(path))
    return out


def by_section(chunks, spec, section):
    return [c for c in chunks if c["spec"] == spec and c["section"] == section]


def test_contract_fields(chunks):
    assert chunks
    for c in chunks:
        assert set(c) == set(CHUNK_KEYS)
        for key, kind in CHUNK_KEYS.items():
            assert isinstance(c[key], kind), (c["chunk_id"], key)
        assert c["type"] in {"text", "table"}
        assert c["release"] == config.RELEASE
        assert c["version"] == config.SPECS[c["spec"]]["version"]


def test_ids_unique(chunks):
    check_unique_ids(chunks)


def test_header_and_size(chunks):
    for c in chunks:
        assert c["text"].startswith(f"[{c['spec']} §{c['section']} {c['title']}]\n")
        assert c["n_words"] <= config.CHUNK_MAX_WORDS, c["chunk_id"]


def test_heading_only_sections_give_no_chunk(chunks):
    for section in ("8", "8.2", "8.2.6", "9", "9.11", "9.11.3", "Annex A"):
        assert not by_section(chunks, "TS 24.501", section)


def test_parts_are_numbered(chunks):
    for c in chunks:
        siblings = [s for s in chunks if s["chunk_id"].rsplit("_", 1)[0] == c["chunk_id"].rsplit("_", 1)[0]]
        assert c["n_parts"] == len(siblings)
        assert sorted(s["part"] for s in siblings) == list(range(c["n_parts"]))


def test_long_section_split_with_overlap(chunks):
    parts = by_section(chunks, "TS 23.501", "6.2.1")
    assert len(parts) > 1
    for prev, nxt in zip(parts, parts[1:]):
        prev_words = prev["text"].split()
        nxt_body = nxt["text"].split("\n", 1)[1].split()
        assert prev_words[-config.CHUNK_OVERLAP_WORDS:] == nxt_body[:config.CHUNK_OVERLAP_WORDS]


def test_big_table_split_repeats_header(chunks):
    tables = [c for c in by_section(chunks, "TS 24.501", "10.2") if c["type"] == "table"]
    assert len(tables) > 2
    for c in tables:
        assert "TIMER NUM. | TIMER VALUE" in c["text"]


def test_bit_values_get_decimal(chunks):
    text = "\n".join(c["text"] for c in by_section(chunks, "TS 24.501", "9.11.3.2"))
    assert "00001001 (value 9) | UE identity cannot be derived by the network" in text


def test_duplicate_section_numbers_kept_apart(chunks):
    dups = by_section(chunks, "TS 24.501", "8.2.6.35")
    assert len(dups) == 2
    assert {c["title"] for c in dups} == {"Paging restriction", "Service-level-AA container"}
    assert sum("-dup" in c["chunk_id"] for c in dups) == 1


def test_section_paths(chunks):
    cause = by_section(chunks, "TS 24.501", "9.11.3.2")[0]
    assert [p.split(" ")[0] for p in cause["section_path"]] == ["9", "9.11", "9.11.3", "9.11.3.2"]
    annex = by_section(chunks, "TS 24.501", "A.1")[0]
    assert annex["section_path"][0].startswith("Annex A ")


def test_pack_text_never_exceeds_budget():
    units = ["word " * 30] * 20 + ["long " * 500]
    for body in pack_text(units, budget=100, overlap=20):
        assert len(body.split()) <= 100


def test_table_with_huge_first_row_stays_under_limit():
    block = {"type": "table", "caption": "Table 1: QoS rules", "rows": [["word " * 1000], ["NOTE"]]}
    bodies = pack_table(block, budget=100)
    assert len(bodies) > 1
    for body in bodies:
        assert len(body.split()) <= 100
        assert body.startswith("Table 1: QoS rules")


def test_annotate_bits_leaves_normal_rows():
    assert annotate_bits(["T3510", "15 s"]) == ["T3510", "15 s"]
    assert annotate_bits(["0", "1", "1", "", "Name"]) == ["011 (value 3)", "Name"]


def test_contract_violation_is_reported(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"spec": "TS 24.501", "release": "Rel-18", "version": "18.14.0",
                               "sections": [{"section": "1", "title": "Scope"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_parsed(bad)
