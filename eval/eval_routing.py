"""Check the router against the test set: python -m eval.eval_routing [eval/testset.json]

For each question: gold = the specs of its `expected` sections, predicted = route(question).
  covered : every gold spec is searched  (the only thing that matters for recall)
  exact   : prediction == gold           (routing also removed the useless spec)
"""
import json
import sys
from pathlib import Path

from src.rag import config
from src.rag.routing import explain, route

path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.ROOT / "eval" / "testset.json"
data = json.load(open(path, encoding="utf-8"))

rows, bad = [], []
for q in data:
    pred = route(q["question"])
    if q["type"] == "out_of_corpus":
        rows.append((q["id"], q["type"], None, pred, None, None))
        continue
    gold = sorted({e["spec"] for e in q["expected"]})
    covered, exact = set(gold) <= set(pred), gold == sorted(pred)
    rows.append((q["id"], q["type"], gold, pred, covered, exact))
    if not covered or not exact:
        bad.append((q, gold, pred, covered))

print(f"{'id':8}{'type':15}{'gold':26}{'predicted':26}covered exact")
for qid, typ, gold, pred, cov, ex in rows:
    g = "-" if gold is None else ",".join(s[3:] for s in gold)
    print(f"{qid:8}{typ:15}{g:26}{','.join(s[3:] for s in pred):26}{str(cov):8}{ex}")

scored = [r for r in rows if r[4] is not None]
n = len(scored)
print(f"\ncovered: {sum(r[4] for r in scored)}/{n}   exact: {sum(r[5] for r in scored)}/{n}   "
      f"narrowed to one spec: {sum(len(r[3]) == 1 for r in scored)}/{n}")

for q, gold, pred, covered in bad:
    kind = "MISSED A SPEC" if not covered else "searched an extra spec (harmless but noisy)"
    print(f"\n{q['id']} {kind}\n  {q['question']}\n  gold={gold} predicted={pred}")
    print("  clues:", explain(q["question"])["fired"])