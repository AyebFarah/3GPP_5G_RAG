"""Shared settings. No paths, model names or magic numbers anywhere else.

Shared file (see PROJECT_PLAN.md §7.2): change a value only after telling the other person.
"""
from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Data"
ARTIFACTS_DIR = ROOT / "artifacts"
PARSED_DIR = ARTIFACTS_DIR / "parsed"
CHUNKS_DIR = ARTIFACTS_DIR / "chunks"
INDEX_DIR = ARTIFACTS_DIR / "index"
FIXTURES_DIR = ROOT / "tests" / "fixtures"

# --- Corpus ------------------------------------------------------------------
RELEASE = "Rel-18"

# One entry per spec: zip file in Data/, and the metadata we attach to everything.
SPECS = {
    "TS 23.501": {"zip": "23501-ic0.zip", "version": "18.12.0",
                  "out": "ts_23501.json", "skip_annex": "Annex R"},
    "TS 24.501": {"zip": "24501-ie0.zip", "version": "18.14.0",
                  "out": "ts_24501.json", "skip_annex": "Annex F"},
}
PARSED_FILES = [PARSED_DIR / meta["out"] for meta in SPECS.values()]

# --- Chunking (PROJECT_PLAN.md §6.3) ----------------------------------------
CHUNKS_FILE = CHUNKS_DIR / "chunks.jsonl"
CHUNK_MAX_WORDS = 350      # max words per chunk, header line included
CHUNK_OVERLAP_WORDS = 50   # words repeated from the previous text chunk
MIN_SECTION_WORDS = 5      # sections with less own content give no chunk

# --- Generation --------------------------------------------------------------
# Must be written exactly like this everywhere (brief + plan section 5.1).
REFUSAL = "I could not find this information in the documents."
