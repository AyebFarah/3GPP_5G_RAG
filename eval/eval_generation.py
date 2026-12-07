"""Score the saved answers (results/answers/<config>.jsonl) -> results/generation.csv.

    python -m eval.eval_generation                          # automatic metrics only (no LLM calls)
    python -m eval.eval_generation --judge                  # + faithfulness / answer correctness by an LLM judge
    python -m eval.eval_generation --judge --judge-provider ollama --judge-model qwen2.5:7b
    python -m eval.eval_generation --export-review 12       # CSV of 12 answers to grade BY HAND (validates the judge)

Metrics (answers are never regenerated here):
  refusal_accuracy    out-of-corpus questions: share where the system refused.            (automatic)
  false_refusal_rate  answerable questions where it refused anyway.                       (automatic, extra column)
  citation_correctness for answered questions: correct citations / all citations (valid + invalid).
                      A citation is correct if its chunk was in the context AND its section is the expected
                      section or a subsection of it (the hit rule of PROJECT_PLAN 7.5). It does NOT check that
                      the chunk supports the exact sentence: that needs the manual review.   (automatic)
  faithfulness        answered questions: judge says every statement is supported by the context.   (judge)
  answer_correctness  answerable questions: judge compares with reference_answer (1 / 0.5 / 0); a refusal = 0. (judge)
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
from pathlib import Path

PLAN_COLUMNS = ["config", "hybrid", "rerank", "routing", "k", "faithfulness", "answer_correctness",
                "citation_correctness", "refusal_accuracy", "n_questions"]
EXTRA_COLUMNS = ["false_refusal_rate", "n_answerable", "n_out_of_corpus", "judge_failures"]

FAITH_SYSTEM = """You are a strict grader. You get PASSAGES from a technical specification and an ANSWER.
Decide whether EVERY factual statement of the ANSWER is supported by the PASSAGES. Ignore citation tags
such as [TS 24.501 §A.1]. A statement that adds a fact, a number or a cause that is not in the passages is
unsupported. Reply with JSON only: {"supported": true or false, "unsupported": ["short quote", ...]}"""

CORRECT_SYSTEM = """You are a strict grader. You get a QUESTION, a REFERENCE answer copied from the specification
and a candidate ANSWER. Decide whether the ANSWER conveys the key facts of the REFERENCE. Extra correct detail
is fine; a missing key fact is "partial"; a contradiction or an unrelated answer is "incorrect".
Reply with JSON only: {"verdict": "correct" or "partial" or "incorrect"}"""


# ---------- automatic metrics ----------

def section_hit(section: str, expected: str) -> bool:
    """`section` equals `expected` or is a subsection of it (Annex A also covers A.1, A.2...)."""
    if expected.startswith("Annex "):
        letter = expected[len("Annex "):]
        return section in (expected, letter) or section.startswith(letter + ".")
    return section == expected or section.startswith(expected + ".")


def citation_correctness(row: dict, expected: list[dict]) -> float:
    total = len(row.get("citations", [])) + len(row.get("invalid_citations", []))
    if total == 0:
        return 0.0
    good = sum(any(c["spec"] == e["spec"] and section_hit(c["section"], e["section"]) for e in expected)
               for c in row["citations"])
    return good / total


# ---------- judge ----------

def parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def judge_faithfulness(ask, context: str, answer: str) -> tuple[float | None, str]:
    raw = ask(FAITH_SYSTEM, f"PASSAGES:\n{context}\n\nANSWER:\n{answer}")
    data = parse_json(raw)
    if not data or not isinstance(data.get("supported"), bool):
        return None, raw
    return (1.0 if data["supported"] else 0.0), raw


def judge_correctness(ask, question: str, reference: str, answer: str) -> tuple[float | None, str]:
    raw = ask(CORRECT_SYSTEM, f"QUESTION: {question}\n\nREFERENCE:\n{reference}\n\nANSWER:\n{answer}")
    data = parse_json(raw)
    score = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}.get((data or {}).get("verdict"))
    return score, raw


# ---------- per question and per config ----------

def score_row(q: dict, row: dict, chunks_by_id: dict, ask=None) -> dict:
    out = {"id": q["id"], "type": q["type"], "refused": row.get("refused", True)}
    if "error" in row:
        return {**out, "error": row["error"]}
    if q["type"] == "out_of_corpus":
        out["refusal_ok"] = bool(row["refused"])
        return out
    out["false_refusal"] = bool(row["refused"])
    if row["refused"]:
        out["answer_correctness"] = 0.0                       # a refusal does not answer the question
        return out
    out["citation_correctness"] = citation_correctness(row, q["expected"])
    if ask is not None:
        context = "\n\n".join(chunks_by_id[c]["text"] for c in row["context_chunk_ids"] if c in chunks_by_id)
        out["faithfulness"], out["faithfulness_raw"] = judge_faithfulness(ask, context, row["answer"])
        out["answer_correctness"], out["correctness_raw"] = judge_correctness(
            ask, q["question"], q["reference_answer"], row["answer"])
    return out


def mean(values: list) -> float | str:
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else ""


def aggregate(name: str, flags: dict, k, scored: list[dict], judged: bool) -> dict:
    scored = [s for s in scored if "error" not in s]
    ooc = [s for s in scored if s["type"] == "out_of_corpus"]
    answerable = [s for s in scored if s["type"] != "out_of_corpus"]
    answered = [s for s in answerable if not s["false_refusal"]]
    failures = sum(s.get("faithfulness", 0) is None or s.get("answer_correctness", 0) is None
                   for s in answered) if judged else 0
    return {
        "config": name, **flags, "k": k,
        "faithfulness": mean([s.get("faithfulness") for s in answered]) if judged else "",
        "answer_correctness": mean([s.get("answer_correctness") for s in answerable]) if judged else "",
        "citation_correctness": mean([s["citation_correctness"] for s in answered]),
        "refusal_accuracy": mean([float(s["refusal_ok"]) for s in ooc]),
        "n_questions": len(scored),
        "false_refusal_rate": mean([float(s["false_refusal"]) for s in answerable]),
        "n_answerable": len(answerable), "n_out_of_corpus": len(ooc), "judge_failures": failures,
    }


def export_review(rows: list[dict], questions: dict, n: int, path: Path, seed: int = 0) -> None:
    pool = [r for r in rows if "error" not in r and not r.get("refused") and questions[r["id"]]["type"] != "out_of_corpus"]
    sample = random.Random(seed).sample(pool, min(n, len(pool)))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "reference_answer", "answer", "citations",
                    "faithful_0_or_1 (fill)", "correct_1_0.5_0 (fill)", "citations_support_sentences_0_or_1 (fill)"])
        for r in sample:
            q = questions[r["id"]]
            w.writerow([r["id"], q["question"], q["reference_answer"], r["answer"],
                        "; ".join(f"{c['spec']} §{c['section']}" for c in r["citations"]), "", "", ""])


def main() -> None:
    from eval.run_generation import CONFIGS
    from src.rag import config, llm
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--answers-dir", type=Path, default=config.RESULTS_DIR / "answers")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-provider", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--export-review", type=int, metavar="N")
    ap.add_argument("--testset", type=Path, default=config.TESTSET_FILE, help="e.g. eval/generation_devset.json")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. dev_v1 -> generation_dev_v1.csv")
    args = ap.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""

    questions = {q["id"]: q for q in json.load(open(args.testset, encoding="utf-8"))}
    chunks_by_id = {}
    ask = None
    if args.judge:
        chunks_by_id = {c["chunk_id"]: c for c in map(json.loads, open(config.CHUNKS_FILE, encoding="utf-8"))}
        ask = lambda s, u: llm.complete(s, u, provider=args.judge_provider, model=args.judge_model)  # noqa: E731
        print(f"judge: {args.judge_provider or config.LLM_PROVIDER}:{args.judge_model or config.LLM_MODEL}")

    table, per_question = [], []
    for name in args.configs:
        path = args.answers_dir / f"{name}.jsonl"
        if not path.exists():
            print(f"skip {name}: {path} not found (run eval.run_generation first)")
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.export_review and name == "full":
            export_review(rows, questions, args.export_review, config.RESULTS_DIR / f"manual_review{suffix}.csv")
        scored = [score_row(questions[r["id"]], r, chunks_by_id, ask) for r in rows if r["id"] in questions]
        per_question += [{"config": name, **s} for s in scored]
        k = next((r["config"]["k"] for r in rows if r.get("config")), config.TOP_K)
        table.append(aggregate(name, CONFIGS[name], k, scored, args.judge))

    config.RESULTS_DIR.mkdir(exist_ok=True)
    with open(config.RESULTS_DIR / f"generation{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, PLAN_COLUMNS + EXTRA_COLUMNS)
        w.writeheader()
        w.writerows(table)
    with open(config.RESULTS_DIR / f"generation_per_question{suffix}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in per_question)
    for row in table:
        print({k: row[k] for k in ("config", "faithfulness", "answer_correctness", "citation_correctness",
                                   "refusal_accuracy", "false_refusal_rate", "n_questions")})


if __name__ == "__main__":
    main()