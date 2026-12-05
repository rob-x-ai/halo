"""Serve a KAI Decider print over HTTP with the System One interface, or answer one request from a file.

    python -m kai_decider.serve --model <hub id or path> [--port 8000]       # POST /v1/systemone, GET /health
    python -m kai_decider.serve --model <hub id or path> --request req.json  # one answer, printed as JSON

The server binds to 127.0.0.1 and has no authentication: it is for local use. It answers one request at a time.
"""

from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import DecisionEngine, RequestError


def make_handler(engine: DecisionEngine):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path in ("/health", "/ping"):
                self._send(200, {"status": "ok", "model": engine.name})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/v1/systemone":
                self._send(404, {"error": "not found"})
                return
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with lock:
                    self._send(200, engine.evaluate(req))
            except (json.JSONDecodeError, RequestError) as e:
                self._send(400, {"error": str(e)})

        def log_message(self, fmt, *args):  # quiet
            pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--print", dest="print_path", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--request", type=Path, default=None, help="answer this request file and exit")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    engine = DecisionEngine(a.model, a.print_path, a.temperature)
    if a.request:
        print(json.dumps(engine.evaluate(json.loads(a.request.read_text())), indent=1))
        return
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine))
    print(f"serving {engine.name} on http://127.0.0.1:{a.port}/v1/systemone", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
