"""Generation: prompt + LLM + citation check (contract: PROJECT_PLAN 5.5 / 5.6).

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
from src.rag.retrieval import key_table_text, query_identifiers

log = logging.getLogger(__name__)

SYSTEM_PROMPT_V1 = f"""You are an assistant that answers questions about the 3GPP 5G specifications \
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

SYSTEM_PROMPT_V2 = f"""You are an assistant that answers questions about the 3GPP 5G specifications \
TS 23.501 (system architecture) and TS 24.501 (NAS protocol), Release 18.

Answer using ONLY the numbered passages given in the user message.

Rules:
1. Write the answer in English, clearly and precisely. Keep exact names (messages, IEs, timers, cause values).
2. Use only facts stated in the passages. Never use outside knowledge, even if you know the answer.
3. EVERY sentence and EVERY list item must end with the tag of the passage it comes from, copied exactly as \
written in the passage header, for example [TS 24.501 §9.11.3.2]. An answer without tags is not acceptable. \
Copy the specification number exactly as it appears in the tag, and cite only tags that appear in the passages.
4. If the passages do not contain the answer, reply with exactly this sentence and nothing else: \
{config.REFUSAL}
5. If the passages answer only part of the question, answer that part with citations and state which part is not covered.

Format example (the content is invented, only the format matters):
The UE starts the timer when it sends the message. [TS 24.501 §5.9.9]
- The timer stops when the reply arrives. [TS 24.501 §5.9.9]
- The network stores the value. [TS 23.501 §4.9.9]"""

SYSTEM_PROMPT = SYSTEM_PROMPT_V1          # kept for backward compatibility


def system_prompt() -> str:
    """The prompt selected by config.PROMPT_VERSION (1 = baseline, 2 = stricter citation rule)."""
    return SYSTEM_PROMPT_V2 if getattr(config, "PROMPT_VERSION", 1) == 2 else SYSTEM_PROMPT_V1


RETRY_NOTE = """

Your previous answer was:
{previous}

It contains no valid citation tag. Rewrite the answer using only facts from the passages, and end EVERY sentence \
and EVERY list item with the tag of its passage, copied exactly (for example [TS 24.501 §9.11.3.2])."""

CITATION_RE = re.compile(r"\[\s*(TS\s*\d{2}\.\d{3})\s*§\s*([^\]]+)\]")


def passage_tag(chunk: dict) -> str:
    """The citation tag of a chunk, e.g. '[TS 24.501 §9.11.3.2]'."""
    return f"[{chunk['spec']} §{chunk['section']}]"


def build_context(chunks: list[dict], question: str | None = None) -> str:
    """Numbered passages; each starts with the tag the LLM must copy when citing.
    Table chunks are shown as 'HEADER: value' rows (only the rows matching the question's identifiers)."""
    ids = query_identifiers(question) if question else []
    parts = []
    for i, c in enumerate(chunks, start=1):
        text = c["text"]
        if c.get("type") == "table":
            text = (key_table_text(text, ids) if ids else None) or key_table_text(text) or text
        body = text.split("\n", 1)[-1] if text.startswith("[") else text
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

    user = f"Passages:\n\n{build_context(chunks, question)}\n\nQuestion: {question}"
    if getattr(config, "CITATION_REMINDER", False):
        user += ("\n\nAnswer in your own words in 1 to 4 short sentences. Do not copy the passage text or "
                 "table rows. If the passage lists several items (causes, values, steps), list ALL of them: go through the numbered entries one by one, in order, and do not skip any. "
                 "End every sentence with the tag of the passage it comes from, copied exactly "
                 "from that passage's header.")
    prompt = system_prompt()
    text = llm_fn(prompt, user).strip()

    result["config"] = {**result["config"], "prompt_version": getattr(config, "PROMPT_VERSION", 1),
                        "citation_retry": bool(getattr(config, "CITATION_RETRY", False))}
    if is_refusal(text):
        return result

    first_chunk = {}                                 # (spec, section) -> best-ranked chunk_id in context
    for c in chunks:
        first_chunk.setdefault((c["spec"], c["section"]), c["chunk_id"])

    def check(reply: str) -> tuple[list, list]:
        valid, invalid = [], []
        for spec, sec in extract_citations(reply):
            if (spec, sec) in first_chunk:
                valid.append({"spec": spec, "section": sec, "chunk_id": first_chunk[(spec, sec)]})
            else:
                invalid.append({"spec": spec, "section": sec})
                log.warning("answer cites %s §%s which was not in the context", spec, sec)
        return valid, invalid

    valid, invalid = check(text)
    if not valid and getattr(config, "CITATION_RETRY", False):      # one retry, only when no tag is usable
        retry_text = llm_fn(prompt, user + RETRY_NOTE.format(previous=text)).strip()
        if not is_refusal(retry_text):
            retry_valid, retry_invalid = check(retry_text)
            if retry_valid:
                text, valid, invalid = retry_text, retry_valid, retry_invalid
                result["config"]["retried"] = True
    if not valid:
        log.warning("answer has no valid citation: %r", text[:80])
    result.update(answer=text, refused=False, citations=valid, invalid_citations=invalid)
    return result