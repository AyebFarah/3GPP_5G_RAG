"""Generation: prompt + LLM + citation check.

    answer(question, chunks) -> {"question", "answer", "refused", "citations", "context_chunk_ids",
                                 "model", "config", "invalid_citations"}

The LLM is told to answer ONLY from the numbered passages, to cite them as [TS 24.501 §9.11.3.2],
and otherwise to reply with the exact REFUSAL sentence. We then CHECK its work in code: every
citation must point to a passage that was really in the context (trap #6 of BEFORE_WE_START).
"""
from __future__ import annotations

import logging
import re

from src.rag import config, llm

log = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You are an assistant that answers questions about the 3GPP 5G specifications \
TS 23.501 (system architecture) and TS 24.501 (NAS protocol), Release 18.

Answer using ONLY the numbered passages given in the user message.

Rules:
1. Write the answer in English, clearly and precisely. Keep exact names (messages, IEs, timers, cause values).
2. Use only facts stated in the passages. Never use outside knowledge, even if you know the answer.
3. After each statement, cite the passage it comes from using its tag exactly as written, for example \
[TS 24.501 §9.11.3.2]. Cite only tags that appear in the passages.
4. If the passages do not contain the answer, reply with exactly this sentence and nothing else: \
{config.REFUSAL}
5. If the passages answer only part of the question, answer that part with citations and state which part is not covered."""

CITATION_RE = re.compile(r"\[\s*(TS\s*\d{2}\.\d{3})\s*§\s*([^\]]+)\]")


def passage_tag(chunk: dict) -> str:
    """The citation tag of a chunk, e.g. '[TS 24.501 §9.11.3.2]'."""
    return f"[{chunk['spec']} §{chunk['section']}]"


def build_context(chunks: list[dict]) -> str:
    """Numbered passages; each starts with the tag the LLM must copy when citing."""
    parts = []
    for i, c in enumerate(chunks, start=1):
        body = c["text"].split("\n", 1)[-1] if c["text"].startswith("[") else c["text"]
        parts.append(f"Passage {i} {passage_tag(c)} {c['title']}\n{body}")
    return "\n\n".join(parts)


def extract_citations(text: str) -> list[tuple[str, str]]:
    """All (spec, section) pairs cited in the text, in order, without duplicates.
    Also accepts '[TS 24.501 §A.1, §9.11.3.2]'."""
    found: list[tuple[str, str]] = []
    for spec, sections in CITATION_RE.findall(text):
        spec = re.sub(r"\s+", " ", spec).strip()
        for sec in re.split(r"[,;]", sections):
            sec = sec.replace("§", "").strip()
            if sec and (spec, sec) not in found:
                found.append((spec, sec))
    return found


def is_refusal(text: str) -> bool:
    """True if the reply is the refusal sentence and nothing else (quotes / spaces / final dot ignored).
    A partial answer that ends with the sentence is NOT a refusal."""
    rest = text.lower().replace(config.REFUSAL.lower().rstrip("."), "", 1)
    return config.REFUSAL.lower().rstrip(".") in text.lower() and rest.strip(" \n\t\"'.") == ""


def answer(question: str, chunks: list[dict], run_config: dict | None = None, llm_fn=None) -> dict:
    """Answer a question from retrieved chunks. `llm_fn(system, user) -> str` can be injected for tests."""
    llm_fn = llm_fn or llm.complete
    result = {"question": question, "answer": config.REFUSAL, "refused": True, "citations": [],
              "context_chunk_ids": [c["chunk_id"] for c in chunks],
              "model": llm.model_name() if llm_fn is llm.complete else "stub",
              "config": run_config or {}, "invalid_citations": []}
    if not chunks:                                   # nothing retrieved: no need to ask the LLM
        return result

    user = f"Passages:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    text = llm_fn(SYSTEM_PROMPT, user).strip()

    if is_refusal(text):
        return result

    first_chunk = {}                                 # (spec, section) -> best-ranked chunk_id in context
    for c in chunks:
        first_chunk.setdefault((c["spec"], c["section"]), c["chunk_id"])
    for spec, sec in extract_citations(text):
        if (spec, sec) in first_chunk:
            result["citations"].append({"spec": spec, "section": sec, "chunk_id": first_chunk[(spec, sec)]})
        else:
            result["invalid_citations"].append({"spec": spec, "section": sec})
            log.warning("answer cites %s §%s which was not in the context", spec, sec)
    if not result["citations"]:
        log.warning("answer has no valid citation: %r", text[:80])
    result.update(answer=text, refused=False)
    return result