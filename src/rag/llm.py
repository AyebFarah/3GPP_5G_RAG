"""One function to call an LLM, whatever the provider: complete(system, user) -> text.

Keys live in .env (never committed):  ANTHROPIC_API_KEY=...
Local alternative: install Ollama, `ollama pull <model>`, set LLM_PROVIDER = "ollama" in config.py.
`provider` / `model` can be overridden per call (used by the evaluation judge).
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from src.rag import config

try:                                    # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(override=True)          # .env wins over a stale variable exported in the shell
except ImportError:
    pass


def model_name() -> str:
    return f"{config.LLM_PROVIDER}:{config.LLM_MODEL}"


def complete(system: str, user: str, *, provider: str | None = None, model: str | None = None) -> str:
    """Send one system + user message, return the text of the reply."""
    provider = provider or config.LLM_PROVIDER
    model = model or config.LLM_MODEL
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic()                       # reads ANTHROPIC_API_KEY
        reply = client.messages.create(
            model=model, max_tokens=config.LLM_MAX_TOKENS, system=system,
            messages=[{"role": "user", "content": user}])   # no temperature: rejected by this SDK/model
        return "".join(b.text for b in reply.content if b.type == "text")
    if provider == "ollama":
        body = json.dumps({
            "model": model, "stream": False,
            "options": {"temperature": config.LLM_TEMPERATURE,
                        "num_predict": config.LLM_MAX_TOKENS,                 # cap on generated tokens
                        "num_ctx": getattr(config, "OLLAMA_NUM_CTX", 8192)},  # prompt window (avoid silent cut)
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}).encode()
        req = urllib.request.Request(config.OLLAMA_URL + "/api/chat", body,
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)["message"]["content"]
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Ollama answered {e.code}: {e.read().decode()[:300]} "
                               f"(model={model!r}: is it pulled? run `ollama list`)") from None
        except urllib.error.URLError as e:
            raise RuntimeError(f"Cannot reach Ollama at {config.OLLAMA_URL}: {e.reason}. "
                               "Is it running? (`ollama serve`)") from None
    raise ValueError(f"unknown LLM provider {provider!r}")