"""Retrieval evaluation: recall@k and MRR on the test set, for each configuration.

Writes results/retrieval.csv and results/retrieval_per_question.jsonl.

Usage:
    python -m eval.eval_retrieval [--testset eval/testset.json]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

from src.rag import config, retrieval

log = logging.getLogger(__name__)

FLAGS = ("hybrid", "routing", "routing_mode", "rerank", "diverse")
FULL = {"hybrid": True, "routing": True, "routing_mode": "soft", "rerank": True, "diverse": True}
CONFIGS = [
    {"config": "vector_only", **FULL, "hybrid": False, "routing": False, "rerank": False, "diverse": False},
    {"config": "full", **FULL},
    {"config": "full_no_hybrid", **FULL, "hybrid": False},
    {"config": "full_no_routing", **FULL, "routing": False},
    {"config": "full_hard_routing", **FULL, "routing_mode": "hard"},
    {"config": "full_no_rerank", **FULL, "rerank": False},
    {"config": "full_no_diverse", **FULL, "diverse": False},
    {"config": "full_no_identifier_pool", **FULL, "overrides": {"IDENTIFIER_POOL": 0}},
    {"config": "full_no_table_keyed", **FULL, "overrides": {"TABLE_KEYED": False}},
    {"config": "full_previous", **FULL,
     "overrides": {"CANDIDATES": 50, "RERANK_CANDIDATES": 30, "IDENTIFIER_POOL": 0, "TABLE_KEYED": False}},
]

RetrieveFn = Callable[..., list[dict]]


def is_hit(chunk: dict, expected: list[dict]) -> bool:
    """A chunk is correct if it comes from an expected section or one of its subsections."""
    return any(
        chunk["spec"] == e["spec"] and (chunk["section"] == e["section"] or chunk["section"].startswith(e["section"] + "."))
        for e in expected
    )


def first_hit_rank(results: list[dict], expected: list[dict]) -> int | None:
    """Rank (1 = best) of the first correct chunk, or None."""
    for r in results:
        if is_hit(r, expected):
            return r["rank"]
    return None


def all_specs_found(results: list[dict], expected: list[dict]) -> bool:
    """True if every expected spec has at least one correct chunk in the results."""
    specs = {e["spec"] for e in expected}
    return all(any(is_hit(r, [e for e in expected if e["spec"] == s]) for r in results) for s in specs)


def evaluate_config(questions: list[dict], retrieve_fn: RetrieveFn, cfg: dict, ks=config.EVAL_KS,
                    top_k: int = config.TOP_K) -> tuple[dict, list[dict]]:
    """Run every question with one configuration; return the summary row and per-question details.
    cfg["overrides"] temporarily replaces config settings (e.g. {"TABLE_KEYED": False}) for this run."""
    overrides = cfg.get("overrides", {})
    saved = {name: getattr(config, name) for name in overrides}
    details = []
    for q in questions:
        start = time.perf_counter()
        for name, value in overrides.items():
            setattr(config, name, value)
        try:
            results = retrieve_fn(q["question"], max(ks), **{f: cfg[f] for f in FLAGS})
        finally:
            for name, value in saved.items():
                setattr(config, name, value)
        seconds = time.perf_counter() - start
        rank = first_hit_rank(results, q["expected"])
        multi_spec = len({e["spec"] for e in q["expected"]}) > 1
        details.append({
            "config": cfg["config"],
            "id": q["id"],
            "type": q["type"],
            "first_hit_rank": rank,
            "all_specs_top_k": all_specs_found(results[:top_k], q["expected"]) if multi_spec else None,
            "seconds": round(seconds, 3),
            "retrieved": [f"{r['spec']} §{r['section']}" for r in results],
            "expected": [f"{e['spec']} §{e['section']}" for e in q["expected"]],
        })

    n = len(details)
    row = {key: cfg[key] for key in ("config", *FLAGS)}
    row["overrides"] = " ".join(f"{k}={v}" for k, v in overrides.items())
    for k in ks:
        row[f"recall@{k}"] = round(sum(d["first_hit_rank"] is not None and d["first_hit_rank"] <= k for d in details) / n, 3)
    row["mrr"] = round(sum(1 / d["first_hit_rank"] for d in details if d["first_hit_rank"]) / n, 3)
    multi = [d["all_specs_top_k"] for d in details if d["all_specs_top_k"] is not None]
    row[f"both_specs@{top_k}"] = round(sum(multi) / len(multi), 3) if multi else None
    row["n_questions"] = n
    row["avg_seconds"] = round(sum(d["seconds"] for d in details) / n, 3)
    return row, details


def load_questions(path: Path) -> list[dict]:
    """Test set questions that have expected sections (out-of-corpus ones are skipped)."""
    questions = json.loads(path.read_text(encoding="utf-8"))
    return [q for q in questions if q["expected"]]


def write_results(rows: list[dict], details: list[dict], out_dir: Path) -> None:
    """Write the summary CSV and the per-question JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "retrieval.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with open(out_dir / "retrieval_per_question.jsonl", "w", encoding="utf-8") as f:
        for d in details:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def print_table(rows: list[dict]) -> None:
    """Print the summary as a table."""
    cols = [c for c in rows[0] if c not in FLAGS and c != "overrides"]
    print(" | ".join(f"{c:>15}" if i == 0 else f"{c:>11}" for i, c in enumerate(cols)))
    for row in rows:
        print(" | ".join(f"{row[c]!s:>15}" if i == 0 else f"{row[c]!s:>11}" for i, c in enumerate(cols)))


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the test set.")
    parser.add_argument("--testset", type=Path, default=config.TESTSET_FILE)
    parser.add_argument("--out", type=Path, default=config.RESULTS_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

    questions = load_questions(args.testset)
    if retrieval.load_reranker() is None:
        log.warning("no reranker yet: rerank=True configs give the same results as rerank=False")
    if retrieval.load_router() is None:
        log.warning("no router yet: routing=True configs give the same results as routing=False")

    rows, details = [], []
    for i, cfg in enumerate(CONFIGS, 1):
        print(f"[{i}/{len(CONFIGS)}] {cfg['config']} ...", flush=True)
        row, per_question = evaluate_config(questions, retrieval.retrieve, cfg)
        print(f"      done in {sum(d['seconds'] for d in per_question):.0f} s", flush=True)
        rows.append(row)
        details += per_question
    write_results(rows, details, args.out)
    print_table(rows)
    print(f"\n{len(questions)} questions; written to {args.out}")


if __name__ == "__main__":
    main()
