
"""T1 - Parse the 3GPP .docx files into structured JSON.

Run from the project root:
    python -m src.rag.parsing
    python -m src.rag.parsing --sample 9.11.3.2 5.5.1.2
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import re
import zipfile
import xml.etree.ElementTree as ET

from src.rag import config

log = logging.getLogger(__name__)

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

HEADING_RE = re.compile(r"^(Heading|H)\d$")
LIST_RE = re.compile(r"^B([1-5])$")
ANNEX_RE = re.compile(
    r"^Annex\s+([A-Z])\s*\((?:informative|normative)\)\s*:?\s*(.*)$"
)

STYLE_TO_TYPE = {
    "NO": "note",
    "EditorsNote": "editors_note",
    "PL": "code",
    "TF": "figure",
}


# ---------- Low-level XML helpers ----------

def paragraph_style(p: ET.Element) -> str:
    """Return the Word style ID of a paragraph."""
    style = p.find(f"{W}pPr/{W}pStyle")
    return style.get(f"{W}val", "") if style is not None else ""


def paragraph_text(p: ET.Element) -> str:
    """Extract paragraph text, preserving tabs."""
    parts = []

    for el in p.iter():
        if el.tag == f"{W}t" and el.text:
            parts.append(el.text)
        elif el.tag == f"{W}tab":
            parts.append("\t")

    return "".join(parts).replace("\xa0", " ")


def table_rows(tbl: ET.Element) -> list[list[str]]:
    """Convert a Word table into rows of cell strings."""
    rows = []

    for tr in tbl.findall(f"{W}tr"):
        cells = []

        for tc in tr.findall(f"{W}tc"):
            lines = [
                paragraph_text(p).strip()
                for p in tc.iter(f"{W}p")
            ]
            cells.append(" / ".join(line for line in lines if line))   # keep the cell's line breaks visible

        rows.append(cells)

    return rows


# ---------- Heading helpers ----------

def parse_heading(text: str) -> tuple[str, str] | None:
    """Split a numbered heading into (section number, title)."""
    text = text.strip()

    match = ANNEX_RE.match(text)
    if match:
        return f"Annex {match.group(1)}", match.group(2).strip()

    if "\t" in text:
        number, title = text.split("\t", 1)
        return number.strip(), title.strip()

    return None


def section_level(section: str) -> int:
    """Return the hierarchy depth of a section."""
    if section.startswith("Annex"):
        return 1

    return section.count(".") + 1


def section_parent(section: str) -> str:
    """Return the parent section number."""
    if section.startswith("Annex") or "." not in section:
        return ""

    parent = section.rsplit(".", 1)[0]

    if len(parent) == 1 and parent.isalpha():
        return f"Annex {parent}"

    return parent


def is_skipped_title(title: str) -> bool:
    """Identify placeholder or relocated sections."""
    title = title.strip()
    return title == "Void" or title.endswith("(moved)")


# ---------- Main parser ----------

def parse_docx_bytes(data: bytes, spec: str, source_file: str) -> dict:
    """Parse one 3GPP DOCX document into structured sections and blocks."""

    meta = config.SPECS[spec]

    with zipfile.ZipFile(io.BytesIO(data)) as z:
        root = ET.fromstring(z.read("word/document.xml"))

    body = root.find(f"{W}body")

    if body is None:
        raise ValueError(f"No document body found in {source_file}")

    sections: list[dict] = []

    current: dict | None = None

    # Ignore everything before clause 1.
    started = False

    # Persistent exclusion state:
    # None means normal parsing.
    # An integer means skip all descendants deeper than this level.
    skip_level: int | None = None

    pending_th: str | None = None
    last_table: dict | None = None

    stats = {
        "tables": 0,
        "skipped": 0,
    }

    def add(block: dict) -> None:
        """Add a block to the current section if it is not excluded."""
        if current is not None and skip_level is None:
            current["blocks"].append(block)

    def flush_th() -> None:
        """Convert an unused table-heading caption into a paragraph."""
        nonlocal pending_th

        if pending_th is not None:
            add({
                "type": "paragraph",
                "text": pending_th,
            })
            pending_th = None

    for el in body:

        # ----- Tables -----

        if el.tag == f"{W}tbl":

            if started and current is not None and skip_level is None:
                block = {
                    "type": "table",
                    "caption": pending_th or "",
                    "rows": table_rows(el),
                }

                add(block)
                stats["tables"] += 1

                # A table without a preceding TH may receive a TF caption.
                last_table = block if pending_th is None else None

            pending_th = None
            continue

        if el.tag != f"{W}p":
            continue

        style = paragraph_style(el)
        text = paragraph_text(el).strip()

        # ----- Table of contents -----

        if style.startswith("TOC"):
            continue

        # ----- Headings -----

        if HEADING_RE.match(style):

            flush_th()
            last_table = None

            parsed = parse_heading(text)

            # Ignore unnumbered headings such as Foreword.
            if parsed is None:
                continue

            section, title = parsed
            level = section_level(section)

            # Start parsing at clause 1.
            if not started:
                if section != "1":
                    continue

                started = True

            # If currently inside an excluded section, ignore its
            # descendants until a heading at the same or higher level.
            if skip_level is not None:

                if level > skip_level:
                    continue

                # We have reached a new section outside the excluded one.
                skip_level = None

            # Identify sections that must be excluded.
            should_skip = (
                section == meta["skip_annex"]
                or "Change history" in title
                or is_skipped_title(title)
            )

            if should_skip:
                skip_level = level
                stats["skipped"] += 1
                current = None
                continue

            # Create a new section.
            current = {
                "section": section,
                "title": title,
                "level": level,
                "parent": section_parent(section),
                "order": len(sections),
                "blocks": [],
            }

            sections.append(current)
            continue

        # ----- Normal paragraphs -----

        if (
            not started
            or current is None
            or skip_level is not None
            or not text
        ):
            continue

        # A TH paragraph is a caption placed before a table.
        if style == "TH":
            flush_th()
            pending_th = text
            continue

        flush_th()

        # A TF paragraph may be a caption placed after a table.
        if style == "TF" and last_table is not None:
            last_table["caption"] = text
            last_table = None
            continue

        last_table = None

        # Lists.
        match = LIST_RE.match(style)

        if match:
            add({
                "type": "list_item",
                "level": int(match.group(1)),
                "text": text,
            })
            continue

        # Other paragraph types.
        block_type = STYLE_TO_TYPE.get(style, "paragraph")

        if block_type == "figure":
            block = {
                "type": "figure",
                "caption": text,
            }
        else:
            block = {
                "type": block_type,
                "text": text,
            }

        add(block)

    flush_th()

    # Calculate table count from the final parsed sections.
    total_tables = sum(
        1
        for section in sections
        for block in section["blocks"]
        if block["type"] == "table"
    )

    log.info(
        "%s: %d sections, %d tables, %d skipped sections",
        spec,
        len(sections),
        total_tables,
        stats["skipped"],
    )

    return {
        "spec": spec,
        "release": config.RELEASE,
        "version": meta["version"],
        "source_file": source_file,
        "sections": sections,
    }


# ---------- Read and parse source specifications ----------

def parse_spec(spec: str) -> dict:
    """Open the configured ZIP and parse its DOCX file."""

    zip_path = config.DATA_DIR / config.SPECS[spec]["zip"]

    with zipfile.ZipFile(zip_path) as z:
        docx_names = [
            name
            for name in z.namelist()
            if name.lower().endswith(".docx")
        ]

        if len(docx_names) != 1:
            raise RuntimeError(
                f"Expected one .docx in {zip_path}, found {docx_names}"
            )

        source_file = docx_names[0]
        data = z.read(source_file)

        return parse_docx_bytes(data, spec, source_file)


# ---------- Command-line entry point ----------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--sample",
        nargs="*",
        help="TS 24.501 section numbers to copy into the fixture",
    )

    args = parser.parse_args()

    config.PARSED_DIR.mkdir(parents=True, exist_ok=True)

    results = {}

    for spec, meta in config.SPECS.items():

        parsed = parse_spec(spec)
        results[spec] = parsed

        output_path = config.PARSED_DIR / meta["out"]

        output_path.write_text(
            json.dumps(parsed, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

        log.info("Written: %s", output_path)

    if args.sample:
        source = results["TS 24.501"]

        picked = [
            section
            for section in source["sections"]
            if section["section"] in args.sample
        ]

        config.FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

        output_path = config.FIXTURES_DIR / "parsed_sample.json"

        output_path.write_text(
            json.dumps(
                {**source, "sections": picked},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )

        log.info(
            "Fixture written: %s (%d sections)",
            output_path,
            len(picked),
        )


if __name__ == "__main__":
    main()
