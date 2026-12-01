"""One function to call an LLM, whatever the provider: complete(system, user) -> text.

Keys live in .env (never committed):  ANTHROPIC_API_KEY=...
Local alternative: install Ollama, `ollama pull <model>`, set LLM_PROVIDER = "ollama" in config.py.
"""
from __future__ import annotations

import json
import urllib.request

from src.rag import config

try:                                    # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def model_name() -> str:
    return f"{config.LLM_PROVIDER}:{config.LLM_MODEL}"


def complete(system: str, user: str) -> str:
    """Send one system + user message, return the text of the reply (temperature 0)."""
    if config.LLM_PROVIDER == "anthropic":
        import anthropic
        client = anthropic.Anthropic()                       # reads ANTHROPIC_API_KEY
        reply = client.messages.create(
            model=config.LLM_MODEL, max_tokens=config.LLM_MAX_TOKENS, system=system,
            messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in reply.content if b.type == "text")
    if config.LLM_PROVIDER == "ollama":
        body = json.dumps({"model": config.LLM_MODEL, "stream": False,
                           "options": {"temperature": config.LLM_TEMPERATURE},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(config.OLLAMA_URL + "/api/chat", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["message"]["content"]
    raise ValueError(f"unknown LLM_PROVIDER {config.LLM_PROVIDER!r}")