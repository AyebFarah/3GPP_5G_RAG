"""Shared settings. No paths, model names or magic numbers anywhere else."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Data"
PARSED_DIR = ROOT / "artifacts" / "parsed"
FIXTURES_DIR = ROOT / "tests" / "fixtures"

RELEASE = "Rel-18"

# One entry per spec: zip file in Data/, and the metadata we attach to everything.
SPECS = {
    "TS 23.501": {"zip": "23501-ic0.zip", "version": "18.12.0",
                  "out": "ts_23501.json", "skip_annex": "Annex R"},
    "TS 24.501": {"zip": "24501-ie0.zip", "version": "18.14.0",
                  "out": "ts_24501.json", "skip_annex": "Annex F"},
}

# Must be written exactly like this everywhere (brief + plan section 5.1).
REFUSAL = "I could not find this information in the documents."
