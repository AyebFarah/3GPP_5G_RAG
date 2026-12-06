import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.rag import config, llm


def serve(status, reply, seen):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *a):
            pass
    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_ollama_request_has_limits_and_model_override(monkeypatch):
    seen = []
    server = serve(200, {"message": {"content": "hi"}}, seen)
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    assert llm.complete("sys", "usr", provider="ollama", model="other:7b") == "hi"
    server.shutdown()
    body = seen[0]
    assert body["model"] == "other:7b" and body["stream"] is False
    assert body["options"]["num_predict"] == config.LLM_MAX_TOKENS
    assert body["options"]["num_ctx"] >= 4096


def test_ollama_404_gives_a_readable_error(monkeypatch):
    server = serve(404, {"error": 'model "x" not found'}, [])
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{server.server_port}")
    with pytest.raises(RuntimeError, match="not found.*ollama list"):
        llm.complete("s", "u", provider="ollama", model="x")
    server.shutdown()