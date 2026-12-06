"""List sections whose TITLE contains a word, with their size: python -m eval.list_sections "PCF"

Use it to find a good section for a question: pick one with some real text of its own (not 0 words,
not thousands of words), then read it with  python -m eval.excerpt "TS 23.501" <section>
"""
import json
import sys

from src.rag import config

word = sys.argv[1].lower()
for spec, meta in config.SPECS.items():
    for s in json.load(open(config.PARSED_DIR / meta["out"], encoding="utf-8"))["sections"]:
        if word in s["title"].lower():
            words = sum(len((b.get("text") or "").split()) for b in s["blocks"])
            tables = sum(b["type"] == "table" for b in s["blocks"])
            print(f"{spec} §{s['section']:14} {words:6} words {tables:2} tables  {s['title']}")
