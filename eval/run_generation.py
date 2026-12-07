"""Run the full pipeline on the test set and SAVE every answer (nothing is scored here).

Why separate "generate" from "score": LLM calls are slow (and cost money with an API). Generate once,
save to disk, then score the saved files as often as you like.

    python -m eval.run_generation --limit 3                 # smoke test: 3 questions, config "full"
    python -m eval.run_generation                           # all questions, config "full"
    python -m eval.run_generation --configs all             # the 5 configurations of PROJECT_PLAN 7.5
    python -m eval.run_generation --ids S24-01 O-01         # only these questions

Output: results/answers/<config>.jsonl  (one JSON line per question). Re-running resumes: questions
already answered are skipped, questions that failed (rows with an "error") are retried.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

log = logging.getLogger(__name__)

CONFIGS = {          # PROJECT_PLAN 7.5
    "vector_only":     {"hybrid": False, "rerank": False, "routing": False},
    "full_no_hybrid":  {"hybrid": False, "rerank": True,  "routing": True},
    "full_no_rerank":  {"hybrid": True,  "rerank": False, "routing": True},
    "full_no_routing": {"hybrid": True,  "rerank": True,  "routing": False},
    "full":            {"hybrid": True,  "rerank": True,  "routing": True},
}


def load_done(path: Path) -> set[str]:
    """ids already answered successfully in an existing output file."""
    if not path.exists():
        return set()
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {r["id"] for r in rows if "error" not in r}


def drop_failed(path: Path) -> None:
    """Remove rows with an error so that the retry replaces them."""
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ok = [r for r in rows if "error" not in r]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ok), encoding="utf-8")


MAX_CONSECUTIVE_ERRORS = 3     # a systematic problem (bug, LLM down): stop instead of burning through everything


def run(questions: list[dict], config_names: list[str], out_dir: Path, ask_fn=None,
        max_errors: int = MAX_CONSECUTIVE_ERRORS) -> None:
    if ask_fn is None:
        from src.rag.pipeline import ask as ask_fn            # imported late: loads the models
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in config_names:
        flags = CONFIGS[name]
        path = out_dir / f"{name}.jsonl"
        drop_failed(path)
        done = load_done(path)
        todo = [q for q in questions if q["id"] not in done]
        log.info("config %s: %d to answer, %d already done", name, len(todo), len(done))
        errors_in_a_row = 0
        with open(path, "a", encoding="utf-8") as f:
            for i, q in enumerate(todo, start=1):
                start = time.perf_counter()
                try:
                    result = ask_fn(q["question"], **flags)
                    row = {"id": q["id"], "type": q["type"], "config_name": name, **result,
                           "seconds": round(time.perf_counter() - start, 1)}
                except Exception as exc:                       # keep going; this row is retried next run
                    row = {"id": q["id"], "type": q["type"], "config_name": name, "error": repr(exc)}
                    log.error("%s failed: %r", q["id"], exc)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()                                      # safe if the run is interrupted
                status = "FAILED" if "error" in row else ("REFUSED" if row.get("refused") else "answered")
                log.info("[%s %d/%d] %s %s (%.1fs)", name, i, len(todo), q["id"], status, row.get("seconds", 0))
                errors_in_a_row = errors_in_a_row + 1 if "error" in row else 0
                if errors_in_a_row >= max_errors:
                    raise SystemExit(f"{max_errors} failures in a row ({row['error']}): stopping. "
                                     "Fix the cause, then re-run the same command (finished answers are kept).")


def main() -> None:
    from src.rag import config
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--configs", nargs="+", default=["full"], help="names, or 'all'")
    parser.add_argument("--ids", nargs="+", help="only these question ids")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--testset", type=Path, default=config.TESTSET_FILE)
    parser.add_argument("--out-dir", type=Path, default=config.RESULTS_DIR / "answers")
    parser.add_argument("--prompt-version", type=int, choices=(1, 2), help="override config.PROMPT_VERSION for this run")
    parser.add_argument("--citation-retry", action="store_true", help="override config.CITATION_RETRY for this run")
    args = parser.parse_args()
    if args.prompt_version:
        config.PROMPT_VERSION = args.prompt_version
    if args.citation_retry:
        config.CITATION_RETRY = True
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers",
                  "src.rag.reranking", "src.rag.indexing"):       # keep the output readable
        logging.getLogger(noisy).setLevel(logging.WARNING)

    names = list(CONFIGS) if args.configs == ["all"] else args.configs
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config {unknown}; choose from {list(CONFIGS)} or 'all'")
    questions = json.load(open(args.testset, encoding="utf-8"))
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    if args.limit:
        questions = questions[:args.limit]
    run(questions, names, args.out_dir)


if __name__ == "__main__":
    main()