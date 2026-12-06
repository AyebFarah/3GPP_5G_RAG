"""Build eval/generation_devset.json (practice questions for choosing the prompt).

    python -m eval.build_devset          # then:  python -m eval.check_testset eval/generation_devset.json

You only edit the QUESTIONS list. Reference answers are COPIED from the parsed specs with excerpt(),
never typed. The script refuses to keep a question whose expected section overlaps a TEST-set section
(the dev set must not share material with the test set).
"""
import json
from pathlib import Path

from eval.eval_generation import section_hit
from src.rag import config

S23, S24 = "TS 23.501", "TS 24.501"

# reference = list of parts, each copied verbatim from the parsed spec:
#   (spec, section, first_block, last_block)      blocks first..last of the section
#   ("grep", spec, section, "T3580")             only the lines / table rows containing the keyword
# For an out-of-corpus question use  "refuse": True  and  "expected": [].
QUESTIONS = [
    {"id": "D-01", "question": "How is the 5G-GUTI structured?", "type": "simple",
     "expected": [(S23, "5.9.4")],
     "reference": [(S23, "5.9.4", 1, 7)],
     "notes": "5G-GUTI and GUAMI structure."},

    # --- copy this template for each new question, then fill every <...> ---------------------------
    # {"id": "D-02", "question": "<question in English>", "type": "simple",
    #  "expected": [(S24, "<section>")],
    #  "reference": [(S24, "<section>", <first block>, <last block>)],
    #  "notes": ""},
    #
    # cross-spec question: two expected sections and two excerpts (one per spec)
    # {"id": "D-08", "question": "<question needing both specs>", "type": "cross",
    #  "expected": [(S23, "<section>"), (S24, "<section>")],
    #  "reference": [(S23, "<section>", 0, 3), (S24, "<section>", 0, 3)], "notes": ""},
    #
    # out of corpus (search 3 variants of its key words first: 0 hits required)
    # {"id": "D-10", "question": "<question about something not in the corpus>", "type": "out_of_corpus",
    #  "expected": [], "refuse": True, "notes": "verified absent: <words searched>"},
]


def overlaps(spec: str, section: str, testset: list[dict]) -> list[str]:
    """Test-set questions whose expected section equals, contains or is inside this section."""
    found = []
    for q in testset:
        for e in q["expected"]:
            if e["spec"] == spec and (section_hit(section, e["section"]) or section_hit(e["section"], section)):
                found.append(q["id"])
    return sorted(set(found))


def build(questions: list[dict], testset: list[dict], excerpt_fn, refusal: str,
          grep_fn=None) -> tuple[list[dict], list[str]]:
    out, warnings = [], []
    for q in questions:
        if q.get("refuse"):
            reference = refusal
        else:
            texts = [grep_fn(*part[1:]) if part[0] == "grep" else excerpt_fn(*part) for part in q["reference"]]
            reference = "\n".join(texts).strip()
        if not reference:
            warnings.append(f"{q['id']}: EMPTY reference answer, check the section and block numbers")
        for spec, sec in q["expected"]:
            clash = overlaps(spec, sec, testset)
            if clash:
                warnings.append(f"{q['id']}: {spec} §{sec} overlaps the TEST set ({', '.join(clash)}): pick another topic")
        out.append({"id": q["id"], "question": q["question"], "type": q["type"],
                    "expected": [{"spec": s, "section": sec} for s, sec in q["expected"]],
                    "reference_answer": reference, "notes": q.get("notes", "")})
    return out, warnings


def main() -> None:
    from eval.excerpt import excerpt, grep_section
    testset = json.load(open(config.TESTSET_FILE, encoding="utf-8"))
    data, warnings = build(QUESTIONS, testset, excerpt, config.REFUSAL, grep_section)
    path = Path(config.ROOT / "eval" / "generation_devset.json")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for q in data:
        print(f"{q['id']}: {q['type']:14} reference = {len(q['reference_answer'].split())} words")
    print(f"written: {path}  ({len(data)} questions)")
    for w in warnings:
        print("WARNING", w)


if __name__ == "__main__":
    main()
