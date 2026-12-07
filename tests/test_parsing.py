"""Smoke test: build a tiny fake .docx in memory and check the parser's rules."""
import io
import zipfile

from src.rag.parsing import parse_docx_bytes

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def p(text: str, style: str = "") -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    text = text.replace("\t", "</w:t><w:tab/><w:t>")
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def tbl(rows) -> str:
    trs = "".join("<w:tr>" + "".join(f"<w:tc>{p(c)}</w:tc>" for c in r) + "</w:tr>" for r in rows)
    return f"<w:tbl>{trs}</w:tbl>"


def make_docx(body: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", f"<w:document {NS}><w:body>{body}</w:body></w:document>")
    return buf.getvalue()


def test_parser_rules():
    body = "".join([
        p("Foreword", "Heading1"),
        p("legal text"),
        p("1\tScope", "Heading1"),
        p("5.4.2\tScope of TOC line", "TOC3"),
        p("This spec defines things.", "Normal"),
        p("5\tProcedures", "Heading1"),
        # Void section: its descendants and their text must disappear.
        p("5.1\tVoid", "Heading2"),
        p("This content must disappear.", "Normal"),
        p("5.1.1\tNested Void section", "Heading3"),
        p("This nested content must also disappear.", "Normal"),
        # Normal section: parsing must resume here.
        p("5.2\tReal section", "Heading2"),
        p("A paragraph.", ""),
        p("an item", "B1"),
        p("NOTE: careful", "NO"),
        p("Table 5.2.1: Causes", "TH"),
        tbl([["#", "meaning"], ["9", "UE identity"]]),
        tbl([["bit", "IE"], ["1", "x"]]),
        p("Figure 9.1: IE layout", "TF"),
        # Annex A must be included.
        p("Annex A (informative):Cause values", "Heading1"),
        p("A.1\tCauses related to identification", "Heading2"),
        p("cause #9"),
        # Change History and all its descendants must disappear.
        p("Annex F (informative):Change history", "Heading1"),
        p("huge log"),
        p("F.1\tLog", "Heading2"),
        p("more log"),
        p("F.1.1\tDetailed log", "Heading3"),
        p("nested history content"),
    ])

    out = parse_docx_bytes(make_docx(body), "TS 24.501", "fake.docx")
    secs = {s["section"]: s for s in out["sections"]}

    assert list(secs) == ["1", "5", "5.2", "Annex A", "A.1"]        # TOC/Foreword/Void/history gone
    assert secs["5.2"]["level"] == 2 and secs["5.2"]["parent"] == "5"
    assert secs["Annex A"]["title"] == "Cause values" and secs["Annex A"]["level"] == 1
    assert secs["A.1"]["parent"] == "Annex A" and secs["A.1"]["level"] == 2
    types = [b["type"] for b in secs["5.2"]["blocks"]]
    assert types == ["paragraph", "list_item", "note", "table", "table"]
    t1, t2 = secs["5.2"]["blocks"][3:]
    assert t1["caption"] == "Table 5.2.1: Causes" and t1["rows"][1] == ["9", "UE identity"]
    assert t2["caption"] == "Figure 9.1: IE layout"                 # TF after the table

    # Excluded sections and all their descendants must be absent.
    assert "5.1" not in secs
    assert "5.1.1" not in secs
    assert "Annex F" not in secs
    assert "F.1" not in secs
    assert "F.1.1" not in secs

    # The excluded text must not leak into another section.
    all_text = " ".join(
        block.get("text", "")
        for section in out["sections"]
        for block in section["blocks"]
    )

    assert "This content must disappear" not in all_text
    assert "This nested content must also disappear" not in all_text
    assert "nested history content" not in all_text

    # Parsing must resume correctly after the excluded Void section.
    assert "A paragraph." in [
        block.get("text")
        for block in secs["5.2"]["blocks"]
    ]


def test_cell_lines_stay_separated():
    from src.rag.parsing import table_rows
    import xml.etree.ElementTree as ET
    cell = p("16s") + p("In WB-N1/CE mode, 24s") + p("NOTE 7")
    tbl_el = ET.fromstring(f"<w:tbl {NS}><w:tr><w:tc>{cell}</w:tc></w:tr></w:tbl>")
    assert table_rows(tbl_el) == [["16s / In WB-N1/CE mode, 24s / NOTE 7"]]
