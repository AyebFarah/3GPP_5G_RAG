"""H1: structural chunking of the parsed specs.

Input:  parsed spec JSON files (PROJECT_PLAN.md §5.2), produced by T1 parsing.
Output: artifacts/chunks/chunks.jsonl, one chunk per line (PROJECT_PLAN.md §5.3).
Rules:  PROJECT_PLAN.md §6.3.

Run (from the project root):
    python -m src.rag.chunking                       # real parsed specs -> artifacts/chunks/chunks.jsonl
    python -m src.rag.chunking --input tests/fixtures/parsed_sample_ts23501.json \
        tests/fixtures/parsed_sample_ts24501.json --output tests/fixtures/chunks_sample.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from src.rag import config

log = logging.getLogger(__name__)

DOC_KEYS = ("spec", "release", "version", "sections")
SECTION_KEYS = ("section", "title", "level", "parent", "order", "blocks")
BLOCK_TYPES = {"paragraph", "list_item", "note", "editors_note", "table", "figure", "code"}


# --- Text helpers ------------------------------------------------------------

def normalize(text: str) -> str:
    """Collapse all whitespace (tabs, non-breaking spaces, newlines) into single spaces."""
    return " ".join(text.replace("\xa0", " ").split())


def count_words(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())


def split_words(text: str, size: int) -> list[str]:
    """Cut a text into consecutive windows of at most `size` words."""
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


# --- Loading and validation --------------------------------------------------

def load_parsed(path: Path) -> dict:
    """Load one parsed spec file and check it follows the §5.2 contract."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    missing = [k for k in DOC_KEYS if k not in doc]
    if missing:
        raise ValueError(f"{path}: missing top-level keys {missing}")
    for i, sec in enumerate(doc["sections"]):
        missing = [k for k in SECTION_KEYS if k not in sec]
        if missing:
            raise ValueError(f"{path}: section #{i} ({sec.get('section')}) missing keys {missing}")
        for block in sec["blocks"]:
            if block.get("type") not in BLOCK_TYPES:
                raise ValueError(f"{path}: section {sec['section']} has unknown block type {block.get('type')!r}")
    return doc


# --- Blocks -> text ----------------------------------------------------------

def block_to_text(block: dict) -> str:
    """Render one non-table block as a line of text."""
    kind = block["type"]
    if kind == "figure":
        return f"[{normalize(block.get('caption', ''))}]"
    text = normalize(block.get("text", ""))
    if kind == "list_item":
        return "  " * (block.get("level", 1) - 1) + "- " + text
    if kind == "editors_note" and not text.lower().startswith("editor"):
        return "Editor's note: " + text
    return text


def text_units(blocks: list[dict]) -> list[str]:
    """Non-table blocks as text units; a note is attached to the unit before it."""
    units: list[str] = []
    for block in blocks:
        if block["type"] == "table":
            continue
        line = block_to_text(block)
        if not line.strip("[] "):
            continue
        if block["type"] == "note" and units:
            units[-1] += "\n" + line
        else:
            units.append(line)
    return units


def pack_text(units: list[str], budget: int, overlap: int) -> list[str]:
    """Group text units into bodies of at most `budget` words, repeating `overlap` words between bodies."""
    pieces: list[str] = []
    for unit in units:
        if count_words(unit) > budget - overlap:
            pieces.extend(split_words(unit, budget - overlap))
        else:
            pieces.append(unit)

    bodies: list[str] = []
    current: list[str] = []
    size = 0
    for piece in pieces:
        words = count_words(piece)
        if current and size + words > budget:
            bodies.append("\n".join(current))
            tail = " ".join(bodies[-1].split()[-overlap:]) if overlap else ""
            current, size = ([tail], count_words(tail)) if tail else ([], 0)
        current.append(piece)
        size += words
    if current:
        bodies.append("\n".join(current))
    return bodies


def annotate_bits(cells: list[str]) -> list[str]:
    """Add the decimal value to a row that starts with bit cells.

    Coding tables write values only as bits, e.g. 5GMM cause #9 is `0 0 0 0 1 0 0 1`,
    which no search for "cause #9" can match. Such a row becomes `00001001 (value 9) | ...`.
    """
    bits = []
    for cell in cells:
        if cell not in ("0", "1"):
            break
        bits.append(cell)
    rest = [c for c in cells[len(bits):] if c]
    if len(bits) < 3 or not rest:
        return cells
    value = "".join(bits)
    return [f"{value} (value {int(value, 2)})"] + rest


def table_rows(block: dict) -> list[str]:
    """Table rows as lines with ' | ' between cells; fully empty rows are dropped."""
    lines = []
    for row in block.get("rows", []):
        cells = [normalize(c) for c in row]
        if any(cells):
            lines.append(" | ".join(annotate_bits(cells)))
    return lines


def pack_table(block: dict, budget: int) -> list[str]:
    """Split a table into bodies of at most `budget` words, each repeating caption + header row."""
    rows = table_rows(block)
    if not rows:
        return []
    caption = normalize(block.get("caption", ""))
    # Some description tables have one huge cell as first row: only repeat a short header.
    header_is_short = count_words(rows[0]) <= budget // 3
    head = ([caption] if caption else []) + ([rows[0]] if header_is_short else [])
    data_rows = rows[1:] if header_is_short else rows
    room = max(budget - sum(count_words(h) for h in head), 1)

    bodies: list[str] = []
    current: list[str] = []
    size = 0
    for row in data_rows or [""]:
        parts = split_words(row, room) if count_words(row) > room else [row]
        for part in parts:
            words = count_words(part)
            if current and size + words > room:
                bodies.append("\n".join(head + current))
                current, size = [], 0
            if part:
                current.append(part)
                size += words
    if current or not bodies:
        bodies.append("\n".join(head + current))
    return bodies


# --- Sections -> chunks ------------------------------------------------------

def section_paths(sections: list[dict]) -> dict[int, list[str]]:
    """For each section (by `order`), the list of 'number title' strings from the top ancestor down."""
    by_number: dict[str, dict] = {}
    for sec in sorted(sections, key=lambda s: s["order"]):
        by_number.setdefault(sec["section"], sec)
    paths = {}
    for sec in sections:
        path = [f"{sec['section']} {sec['title']}"]
        parent = sec["parent"]
        while parent in by_number and len(path) < 20:
            ancestor = by_number[parent]
            path.insert(0, f"{ancestor['section']} {ancestor['title']}")
            parent = ancestor["parent"]
        paths[sec["order"]] = path
    return paths


def make_chunk_id(spec: str, section: str, part: int, dup_order: int | None = None) -> str:
    """`<spec without space>_<section>_<part>`; duplicate section numbers get `-dup<order>`."""
    sec = section.replace(" ", "-")
    if dup_order is not None:
        sec += f"-dup{dup_order}"
    return f"{spec.replace(' ', '')}_{sec}_{part}"


def chunk_document(
    doc: dict,
    max_words: int = config.CHUNK_MAX_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
    min_words: int = config.MIN_SECTION_WORDS,
) -> list[dict]:
    """Turn one parsed spec into chunks, never crossing a section boundary."""
    spec, release, version = doc["spec"], doc["release"], doc["version"]
    sections = sorted(doc["sections"], key=lambda s: s["order"])
    paths = section_paths(sections)
    number_count = Counter(s["section"] for s in sections)
    seen: set[str] = set()
    chunks: list[dict] = []

    for sec in sections:
        number, title = sec["section"], normalize(sec["title"])
        header = f"[{spec} §{number} {title}]"
        budget = max_words - count_words(header)

        units = text_units(sec["blocks"])
        text_words = sum(count_words(u) for u in units)
        bodies = [(b, "text") for b in pack_text(units, budget, overlap)] if text_words >= min_words else []
        for block in sec["blocks"]:
            if block["type"] == "table":
                bodies += [(b, "table") for b in pack_table(block, budget)]
        if not bodies:
            continue  # heading only: its title still appears in the children's section_path

        dup_order = sec["order"] if number_count[number] > 1 and number in seen else None
        seen.add(number)
        for part, (body, kind) in enumerate(bodies):
            text = f"{header}\n{body}"
            chunks.append({
                "chunk_id": make_chunk_id(spec, number, part, dup_order),
                "spec": spec,
                "release": release,
                "version": version,
                "section": number,
                "title": title,
                "section_path": paths[sec["order"]],
                "type": kind,
                "part": part,
                "n_parts": len(bodies),
                "text": text,
                "n_words": count_words(text),
            })
    return chunks


# --- Output ------------------------------------------------------------------

def check_unique_ids(chunks: list[dict]) -> None:
    """Raise if two chunks share a chunk_id."""
    dupes = [cid for cid, n in Counter(c["chunk_id"] for c in chunks).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate chunk_id: {dupes[:10]}")


def write_jsonl(chunks: list[dict], path: Path) -> None:
    """Write chunks one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def log_stats(chunks: list[dict], max_words: int) -> None:
    """Log chunk counts and size distribution per spec."""
    by_spec: dict[str, list[dict]] = defaultdict(list)
    for c in chunks:
        by_spec[c["spec"]].append(c)
    for spec, items in sorted(by_spec.items()):
        sizes = [c["n_words"] for c in items]
        log.info(
            "%s: %d chunks (%d table), words min/median/max = %d/%d/%d, over %d words: %d",
            spec, len(items), sum(c["type"] == "table" for c in items),
            min(sizes), statistics.median(sizes), max(sizes),
            max_words, sum(s > max_words for s in sizes),
        )


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Structural chunking of parsed 3GPP specs.")
    parser.add_argument("--input", nargs="+", type=Path, default=config.PARSED_FILES)
    parser.add_argument("--output", type=Path, default=config.CHUNKS_FILE)
    parser.add_argument("--max-words", type=int, default=config.CHUNK_MAX_WORDS)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_WORDS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    missing = [p for p in args.input if not p.exists()]
    if missing:
        raise SystemExit(f"Parsed spec not found: {missing}. Run the parsing step (T1) first.")

    chunks: list[dict] = []
    for path in args.input:
        chunks += chunk_document(load_parsed(path), args.max_words, args.overlap)
    check_unique_ids(chunks)
    write_jsonl(chunks, args.output)
    log_stats(chunks, args.max_words)
    log.info("wrote %d chunks to %s", len(chunks), args.output)


if __name__ == "__main__":
    main()
