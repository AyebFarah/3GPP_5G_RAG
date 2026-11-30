
"""Validate an evaluation test set.

Run:
    python -m eval.check_testset tests/fixtures/testset_sample.json
"""

import argparse
import collections
import json

from src.rag import config


VALID_TYPES = {"simple", "cross", "out_of_corpus"}


def load_parsed_specs() -> dict:
    """Load parsed specifications and index their sections."""

    known = {}

    for spec, meta in config.SPECS.items():
        path = config.PARSED_DIR / meta["out"]

        with path.open(encoding="utf-8") as file:
            data = json.load(file)

        known[spec] = {
            section["section"]: section
            for section in data["sections"]
        }

    return known


def section_has_content(sections: dict, target: str) -> bool:
    """Check whether a section or one of its descendants contains blocks."""

    for section in sections.values():
        number = section["section"]

        if number == target or number.startswith(target + "."):
            if section["blocks"]:
                return True

    return False


def validate_testset(data: list, known: dict) -> list[str]:
    """Return all validation problems found in the test set."""

    problems = []

    if not isinstance(data, list):
        return ["Test set must be a JSON list."]

    ids = [q.get("id") for q in data if isinstance(q, dict)]

    for duplicate in {
        item for item in ids
        if item is not None and ids.count(item) > 1
    }:
        problems.append(f"Duplicate question ID: {duplicate}")

    for index, question in enumerate(data):

        if not isinstance(question, dict):
            problems.append(f"Question at index {index} is not an object.")
            continue

        qid = question.get("id", f"index-{index}")
        qtype = question.get("type")
        expected = question.get("expected")
        answer = question.get("reference_answer")

        # Required fields.
        for field in ("id", "question", "type", "expected", "reference_answer"):
            if field not in question:
                problems.append(f"{qid}: missing field {field!r}")

        if not isinstance(qtype, str) or qtype not in VALID_TYPES:
            problems.append(f"{qid}: invalid question type {qtype!r}")
            continue

        if not isinstance(expected, list):
            problems.append(f"{qid}: expected must be a list")
            continue

        if not isinstance(answer, str) or not answer.strip():
            problems.append(f"{qid}: empty or invalid reference_answer")

        # Out-of-corpus questions must not point to source sections.
        if qtype == "out_of_corpus":
            if expected:
                problems.append(
                    f"{qid}: out_of_corpus must have expected = []"
                )

            if answer != config.REFUSAL:
                problems.append(
                    f"{qid}: out_of_corpus reference must match config.REFUSAL"
                )

        else:
            if not expected:
                problems.append(f"{qid}: expected sections are empty")

        # Cross-spec questions must reference at least two specifications.
        if qtype == "cross":
            specs = {
                entry.get("spec")
                for entry in expected
                if isinstance(entry, dict)
            }

            if len(specs) < 2:
                problems.append(
                    f"{qid}: cross question must expect at least two specs"
                )

        # Validate each expected section.
        for entry in expected:

            if not isinstance(entry, dict):
                problems.append(
                    f"{qid}: expected entries must be objects"
                )
                continue

            spec = entry.get("spec")
            section_number = entry.get("section")

            if spec not in known:
                problems.append(
                    f"{qid}: unknown specification {spec!r}"
                )
                continue

            if not isinstance(section_number, str) or not section_number:
                problems.append(
                    f"{qid}: invalid section number {section_number!r}"
                )
                continue

            if section_number not in known[spec]:
                problems.append(
                    f"{qid}: section {spec} §{section_number} does not exist"
                )
                continue

            if not section_has_content(known[spec], section_number):
                problems.append(
                    f"{qid}: section {spec} §{section_number} "
                    "and its descendants contain no blocks"
                )

    return problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a RAG evaluation test set."
    )

    parser.add_argument(
        "path",
        help="Path to the test-set JSON file",
    )

    args = parser.parse_args()

    with open(args.path, encoding="utf-8") as file:
        data = json.load(file)

    known = load_parsed_specs()
    problems = validate_testset(data, known)

    if isinstance(data, list):
        print(
            "by type:",
            dict(
                collections.Counter(
                    q.get("type", "unknown")
                    for q in data
                    if isinstance(q, dict)
                )
            ),
        )

    if problems:
        print("\nValidation problems:")

        for problem in problems:
            print(f"- {problem}")

        raise SystemExit(1)

    print("OK: all validation checks passed.")


if __name__ == "__main__":
    main()
