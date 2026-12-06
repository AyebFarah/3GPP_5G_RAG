"""Copy exact text out of a parsed section, so reference answers are never retyped.

  python -m eval.excerpt "TS 24.501" 5.5.1.2.1            # list the blocks, numbered
  python -m eval.excerpt "TS 24.501" 5.5.1.2.1 0 3         # print blocks 0..3 (inclusive)

In a builder / question file:
  from eval.excerpt import excerpt
  excerpt("TS 23.501", "5.9.4", 1, 3)
"""
import json
import sys

from src.rag import config


def load_section(spec: str, section: str) -> dict:
    data = json.load(open(config.PARSED_DIR / config.SPECS[spec]["out"], encoding="utf-8"))
    found = [s for s in data["sections"] if s["section"] == section]
    if not found:
        raise KeyError(f"No section {section} in {spec}")
    return found[0]


def block_text(b: dict) -> str:
    if b["type"] == "table":
        rows = [" | ".join(c for c in r) for r in b["rows"]]
        return "\n".join([b.get("caption", "")] + rows).strip()
    return b.get("text") or b.get("caption", "")


def excerpt(spec: str, section: str, start: int, end: int) -> str:
    """Blocks start..end (inclusive) of a section, joined with newlines."""
    blocks = load_section(spec, section)["blocks"]
    return "\n".join(block_text(b) for b in blocks[start:end + 1])


def grep_section(spec: str, section: str, keyword: str) -> str:
    """Only the lines of a section that contain `keyword` (paragraphs, and table ROWS), verbatim.
    Useful for one row of a big timer table."""
    lines = []
    for b in load_section(spec, section)["blocks"]:
        if b["type"] == "table":
            lines += [" | ".join(r) for r in b["rows"] if any(keyword in c for c in r)]
        elif keyword in (b.get("text") or b.get("caption", "")):
            lines.append(b.get("text") or b.get("caption", ""))
    return "\n".join(lines)


if __name__ == "__main__":
    spec, section = sys.argv[1], sys.argv[2]
    blocks = load_section(spec, section)["blocks"]
    if len(sys.argv) == 5:
        print(excerpt(spec, section, int(sys.argv[3]), int(sys.argv[4])))
    else:
        for i, b in enumerate(blocks):
            t = block_text(b).replace("\n", " ")
            print(f"[{i:3}] {b['type']:11} {t[:110]}{'...' if len(t) > 110 else ''}")
