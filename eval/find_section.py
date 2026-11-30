"""Search the parsed specs: python -m eval.find_section "T3510" """
import json
import sys

from src.rag import config


def section_text(s: dict) -> str:
    parts = [s["title"]]
    for b in s["blocks"]:
        parts.append(b.get("text") or b.get("caption", ""))
        for row in b.get("rows", []):
            parts.append(" | ".join(row))
    return "\n".join(parts)


def main() -> None:
    kw = sys.argv[1].lower()
    hits = []
    for spec, meta in config.SPECS.items():
        for s in json.load(open(config.PARSED_DIR / meta["out"]))["sections"]:
            text = section_text(s)
            n = text.lower().count(kw)
            if n:
                i = text.lower().index(kw)
                hits.append((n, spec, s["section"], s["title"], text[max(0, i - 60): i + 120].replace("\n", " ")))
    for n, spec, sec, title, snip in sorted(hits, reverse=True)[:12]:
        print(f"{n:3d}x  {spec} §{sec}  {title}\n       ...{snip}...")
    print(f"\n{len(hits)} sections contain '{sys.argv[1]}'")


if __name__ == "__main__":
    main()
