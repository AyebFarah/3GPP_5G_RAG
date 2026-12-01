"""Query routing: decide which spec(s) to search.

    route("What does cause #9 mean in 5GMM?")  ->  ["TS 24.501"]
    route("What is the role of the UPF?")      ->  ["TS 23.501"]
    route("What is an S-NSSAI?")               ->  ["TS 23.501", "TS 24.501"]   (not sure -> both)

How it works: regex "clues" add points to a spec. The spec with clearly more points wins;
if it is close, or there are no clues at all, we search BOTH. Wrongly dropping a spec loses the
answer for good, while searching both only adds a little noise, so we err towards "both".

Usage (to see why a question was routed this way):
    python -m src.rag.routing "Describe the registration procedure and the NAS messages"
"""
from __future__ import annotations

import re
import sys

S23, S24 = "TS 23.501", "TS 24.501"
ALL_SPECS = [S23, S24]
MARGIN = 2.0   # a spec wins alone only if it has at least MARGIN x the other's points
MIN_OTHER = 2  # if the other spec also has this many points, the question touches both: search both

_MSG = (r"(registration|service|configuration update|authentication|identity|security mode|"
        r"de-?registration|pdu session (establishment|modification|release)|notification|"
        r"ul nas transport|dl nas transport)\s+(request|accept|reject|complete|command|"
        r"response|failure|result)")

# (regex, spec, points, label). Clues about NAS signalling -> TS 24.501; architecture -> TS 23.501.
CLUES: list[tuple[re.Pattern, str, int, str]] = [(re.compile(p, re.I), s, w, label) for p, s, w, label in [
    # --- NAS protocol: TS 24.501 ---
    (r"\b5g(mm|sm)\b",                       S24, 3, "5GMM/5GSM"),
    (r"\bnas\b",                             S24, 3, "NAS"),
    (r"\bt3\d{3}\b",                         S24, 3, "timer name T3xxx"),
    (r"cause\s*(code|value)?\s*#?\s*\d+|#\d{1,3}\b", S24, 3, "cause number"),
    (r"\bcause (code|value)s?\b",            S24, 2, "cause code"),
    (_MSG,                                   S24, 3, "NAS message name"),
    (r"\binformation elements?\b|\bIEs?\b",  S24, 2, "information element"),
    (r"\btimers?\b|\boctets?\b",             S24, 2, "timer / octet"),
    (r"\b(coded|coding|encoded|format)\b",   S24, 1, "coding"),
    (r"\bmessages?\b",                       S24, 1, "message"),
    (r"\b(rejected|reject)\b",               S24, 1, "reject"),
    # --- architecture: TS 23.501 ---
    (r"\barchitecture\b",                    S23, 3, "architecture"),
    (r"\breference points?\b",               S23, 3, "reference point"),
    (r"\bservice[- ]based\b|\bSBA\b",        S23, 3, "service-based"),
    (r"\bQoS\b|\bQFI\b|\b5QI\b",             S23, 3, "QoS"),
    (r"\bnetwork slic\w+|\bslic(e|es|ing)\b", S23, 2, "slicing"),
    (r"\broaming\b",                         S23, 2, "roaming"),
    (r"\bnetwork functions?\b|\bNFs?\b",     S23, 2, "network function"),
    (r"\b(UPF|NRF|NSSF|PCF|NEF)\b",          S23, 2, "NF name"),
    (r"\b(SMF|UDM|AUSF)\b",                  S23, 1, "NF name"),
    (r"\b(RM|CM) states?\b|\b(RM|CM)-(IDLE|CONNECTED|REGISTERED|DEREGISTERED)\b"
     r"|registration management|connection management", S23, 2, "RM/CM"),
    (r"\bSSC modes?\b|\bLADN\b", S23, 2, "SSC mode / LADN"),
    (r"\b(role|responsibilit\w+|functions?)\b", S23, 1, "role/function"),
    (r"\bN(1[0-9]|[2-9])\b",                 S23, 2, "reference point Nx"),
]]

# Words showing the question is about a *procedure* (the why + the exact messages): when they come
# with a NAS clue, the question needs both specs.
CROSS_CUE = re.compile(r"\b(procedures?|exchang\w+|flows?|steps?|interact\w*|involv\w+)\b", re.I)
CROSS_POINTS = 3


def explain(question: str) -> dict:
    """Points per spec and the clues that fired (to understand / debug a decision)."""
    score = {S23: 0, S24: 0}
    fired = []
    for pattern, spec, points, label in CLUES:
        if pattern.search(question):
            score[spec] += points
            fired.append(f"{spec} +{points} ({label})")
    if score[S24] > 0 and CROSS_CUE.search(question):
        score[S23] += CROSS_POINTS
        fired.append(f"{S23} +{CROSS_POINTS} (procedure cue next to a NAS clue)")
    return {"scores": score, "fired": fired}


def route(question: str) -> list[str]:
    """Returns the specs to search, e.g. ["TS 24.501"] or ["TS 23.501", "TS 24.501"]."""
    scores = explain(question)["scores"]
    s23, s24 = scores[S23], scores[S24]
    if (s23 == 0 and s24 == 0) or min(s23, s24) >= MIN_OTHER:
        return list(ALL_SPECS)
    if s23 >= MARGIN * s24:
        return [S23]
    if s24 >= MARGIN * s23:
        return [S24]
    return list(ALL_SPECS)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:])
    info = explain(q)
    print("scores:", info["scores"])
    print("\n".join("  " + f for f in info["fired"]) or "  (no clue found)")
    print("route ->", route(q))