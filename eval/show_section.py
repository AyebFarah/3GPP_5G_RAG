"""Print one section: python -m eval.show_section "TS 24.501" 10.2"""
import json
import sys

from eval.find_section import section_text
from src.rag import config

spec, sec = sys.argv[1], sys.argv[2]
data = json.load(open(config.PARSED_DIR / config.SPECS[spec]["out"], encoding="utf-8"))
found = [s for s in data["sections"] if s["section"] == sec]
print(section_text(found[0]) if found else f"No section {sec} in {spec}")
