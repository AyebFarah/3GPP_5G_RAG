"""
Reference answers are extracted from the parsed specifications or
explicitly provided as reviewed text.

Run from the project root:
    python -m eval.build_testset_sample
"""

import json

from src.rag import config


S23 = "TS 23.501"
S24 = "TS 24.501"


QUESTIONS = [
    {
        "id": "S24-01",
        "question": "What does cause #9 mean in 5GMM?",
        "type": "simple",
        "expected": [
            (S24, "A.1"),
            (S24, "9.11.3.2"),
        ],
        "ref": (
            "literal",
            "Cause #9 - UE identity cannot be derived by the network. "
            "This 5GMM cause is sent to the UE when the network cannot "
            "derive the UE's identity from the 5G-GUTI or 5G-S-TMSI "
            "because of e.g. no matching identity/context in the network, "
            "failure to validate the UE's identity due to integrity check "
            "failure of the received message."
        ),
        "notes": (
            "Copied from TS 24.501 A.1. Cause #9 is also used in "
            "5.5.1.3.5, 5.6.1.5 and 4.4.4.3 (usage, not definition). "
            "In 9.11.3.2 the cause is coded in bits."
        ),
    },
    {
        "id": "S24-02",
        "question": "What is the value of timer T3510 and when is it started?",
        "type": "simple",
        "expected": [
            (S24, "10.2"),
        ],
        "ref": ("grep", S24, "10.2", "T3510"),
        "notes": (
            "DRAFT: extracted from the timer table. "
            "Verify the correct row and manually review the answer."
        ),
    },
    {
        "id": "S23-01",
        "question": "What is the role of the AMF in the 5G system architecture?",
        "type": "simple",
        "expected": [
            (S23, "6.2.1"),
        ],
        "ref": ("first", S23, "6.2.1", 130),
        "notes": (
            "DRAFT: first 130 words extracted from section 6.2.1 "
            "and its subsections. Review and trim."
        ),
    },
    {
        "id": "X-01",
        "question": (
            "Describe the registration procedure and the NAS messages "
            "exchanged between the UE and the AMF."
        ),
        "type": "cross",
        "expected": [
            (S23, "5.3.2"),
            (S24, "5.5.1.2"),
        ],
        "ref": (
            "combine_first",
            [
                (S23, "5.3.2", 100),
                (S24, "5.5.1.2", 100),
            ],
        ),
        "notes": (
            "DRAFT: combines content from TS 23.501 section 5.3.2 "
            "and TS 24.501 section 5.5.1.2, including their subsections. "
            "Manually review the answer to ensure it explains the "
            "procedure and the NAS message exchange."
        ),
    },
    {
        "id": "O-01",
        "question": "How many subcarriers make up one resource block in 5G NR?",
        "type": "out_of_corpus",
        "expected": [],
        "ref": ("refuse",),
        "notes": (
            "Radio-layer information belongs to TS 38.xxx, "
            "which is not included in this corpus."
        ),
    },
]


# ---------- Load parsed specifications ----------

def load_sections() -> dict:
    """Load both parsed specifications and index their sections."""

    specs = {}

    for spec, meta in config.SPECS.items():
        path = config.PARSED_DIR / meta["out"]

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        specs[spec] = {
            section["section"]: section
            for section in data["sections"]
        }

    return specs


# ---------- Section and block extraction ----------

def get_section_and_descendants(
    sections: dict,
    target: str,
) -> list[dict]:
    """
    Return a section and all its subsections in document order.

    Example:
        target = "5.5.1.2"

        Includes:
            5.5.1.2
            5.5.1.2.1
            5.5.1.2.2
            ...
    """

    return [
        section
        for section in sections.values()
        if (
            section["section"] == target
            or section["section"].startswith(target + ".")
        )
    ]


def extract_text_blocks(
    sections: dict,
    target: str,
) -> list[dict]:
    """Collect text blocks from a section and all its descendants."""

    related_sections = get_section_and_descendants(sections, target)

    blocks = []

    for section in related_sections:
        blocks.extend(section["blocks"])

    return blocks


# ---------- Reference answer extraction ----------

def first_words(
    sections: dict,
    target: str,
    n: int,
) -> str:
    """Extract the first n words from a section and its descendants."""

    blocks = extract_text_blocks(sections, target)

    texts = [
        block["text"]
        for block in blocks
        if block["type"] in ("paragraph", "list_item", "note")
        and block.get("text")
    ]

    words = " ".join(" ".join(texts).split())

    return " ".join(words.split()[:n])


def grep_lines(
    sections: dict,
    target: str,
    keyword: str,
) -> str:
    """Extract matching paragraph and table content from a section tree."""

    blocks = extract_text_blocks(sections, target)

    lines = []
    keyword = keyword.casefold()

    for block in blocks:

        if block["type"] == "table":
            for row in block["rows"]:
                row_text = " | ".join(row)

                if keyword in row_text.casefold():
                    lines.append(row_text)

        elif keyword in block.get("text", "").casefold():
            lines.append(block["text"])

    return "\n".join(lines)


def reference(ref: tuple, specs: dict) -> str:
    """Build a reference answer according to its extraction strategy."""

    kind = ref[0]

    if kind == "literal":
        return ref[1]

    if kind == "refuse":
        return config.REFUSAL

    if kind == "first":
        _, spec, section, word_limit = ref

        return first_words(
            specs[spec],
            section,
            word_limit,
        )

    if kind == "grep":
        _, spec, section, keyword = ref

        return grep_lines(
            specs[spec],
            section,
            keyword,
        )

    if kind == "combine_first":
        _, sources = ref

        parts = []

        for spec, section, word_limit in sources:
            answer = first_words(
                specs[spec],
                section,
                word_limit,
            )

            if answer:
                parts.append(
                    f"[{spec}, Section {section}]\n{answer}"
                )

        return "\n\n".join(parts)

    raise ValueError(f"Unknown reference extraction type: {kind}")


# ---------- Build evaluation fixture ----------

def main() -> None:

    specs = load_sections()

    output = []

    print("Building evaluation sample...\n")

    for question in QUESTIONS:

        answer = reference(question["ref"], specs)

        if not answer:
            print(
                f'{question["id"]}: EMPTY REFERENCE ANSWER '
                f'-- check the section and extraction strategy'
            )
        else:
            print(
                f'{question["id"]}: {len(answer.split())} words'
            )

        output.append({
            "id": question["id"],
            "question": question["question"],
            "type": question["type"],
            "expected": [
                {
                    "spec": spec,
                    "section": section,
                }
                for spec, section in question["expected"]
            ],
            "reference_answer": answer,
            "notes": question["notes"],
        })

    config.FIXTURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = config.FIXTURES_DIR / "testset_sample.json"

    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\nWritten: {output_path}")
    print(f"Total questions: {len(output)}")


if __name__ == "__main__":
    main()
