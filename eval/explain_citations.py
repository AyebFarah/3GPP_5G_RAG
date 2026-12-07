"""Why is citation_correctness not 1.0?   python -m eval.explain_citations [config]

For every answered question it separates four situations:
  correct            all citations are in the context and point to an expected section (or a subsection)
  no_citation        the model wrote an answer without any valid [TS xx.xxx §y] tag      -> generation problem
  has_invalid        it cited a spec/section that was NOT in the context (made up or mis-copied) -> generation problem
  other_section      it cited a section that was in the context but is not an expected one -> may be a fair
                     citation (check by hand) or a wrong one
and tells whether an expected section was in the context at all (if not, the retriever is to blame,
not the LLM).
"""
from __future__ import annotations

import collections
import json
import sys


def classify(q: dict, row: dict, chunk_index: dict, section_hit) -> dict:
    expected = q["expected"]

    def is_expected(spec, section):
        return any(spec == e["spec"] and section_hit(section, e["section"]) for e in expected)

    cited = [(c["spec"], c["section"]) for c in row.get("citations", [])]
    invalid = [(c["spec"], c["section"]) for c in row.get("invalid_citations", [])]
    in_context = any(is_expected(*chunk_index[cid]) for cid in row.get("context_chunk_ids", []) if cid in chunk_index)
    if invalid:
        kind = "has_invalid"
    elif not cited:
        kind = "no_citation"
    elif all(is_expected(*c) for c in cited):
        kind = "correct"
    else:
        kind = "other_section"
    return {"id": q["id"], "kind": kind, "expected_in_context": in_context,
            "expected": [(e["spec"][3:], e["section"]) for e in expected],
            "cited": [(s[3:], sec) for s, sec in cited], "invalid": [(s[3:], sec) for s, sec in invalid]}


def main() -> None:
    from eval.eval_generation import section_hit
    from src.rag import config
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="full")
    ap.add_argument("--answers-dir", type=Path, default=config.RESULTS_DIR / "answers")
    ap.add_argument("--testset", type=Path, default=config.TESTSET_FILE)
    args = ap.parse_args()
    name = args.config
    questions = {q["id"]: q for q in json.load(open(args.testset, encoding="utf-8"))}
    chunk_index = {}
    for line in open(config.CHUNKS_FILE, encoding="utf-8"):
        c = json.loads(line)
        chunk_index[c["chunk_id"]] = (c["spec"], c["section"])
    rows = [json.loads(l) for l in open(args.answers_dir / f"{name}.jsonl", encoding="utf-8")]
    results = [classify(questions[r["id"]], r, chunk_index, section_hit) for r in rows
               if "error" not in r and not r["refused"] and questions[r["id"]]["type"] != "out_of_corpus"]
    print(collections.Counter(r["kind"] for r in results), "\n")
    for r in results:
        if r["kind"] != "correct":
            print(f"{r['id']:7} {r['kind']:14} expected_in_context={r['expected_in_context']!s:5} "
                  f"expected={r['expected']} cited={r['cited']} invalid={r['invalid']}")
    missing = sum(not r["expected_in_context"] for r in results)
    print(f"\nanswered questions where NO expected section reached the context: {missing}/{len(results)}")


if __name__ == "__main__":
    main()