"""Tiny JSON HTTP API on the standard library http.server.

  GET  /health                      {"ok": true, "version": ...}
  GET  /classify?q=headline         one prediction
  POST /classify  {"text": "..."}   one prediction
  POST /classify  {"texts": [...]}  {"results": [...]}

Add "explain": N to the body (or &explain=N to the query) for top words.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__
from .model import Model

MAX_BODY = 1_000_000
MAX_TEXTS = 1000


def make_handler(model: Model, quiet: bool = False):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"headline-classifier/{__version__}"

        def log_message(self, fmt, *args):
            if not quiet:
                super().log_message(fmt, *args)

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _predict(self, text, explain) -> dict:
            if not isinstance(text, str):
                raise ValueError("text must be a string")
            return model.predict(text, explain=explain).to_dict()

        @staticmethod
        def _explain(value) -> int:
            try:
                n = int(value or 0)
            except (TypeError, ValueError):
                raise ValueError("explain must be a number")
            return max(0, min(n, 50))

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/health":
                return self._send(200, {"ok": True, "version": __version__, "labels": model.labels})
            if url.path == "/classify":
                qs = parse_qs(url.query)
                if "q" not in qs:
                    return self._send(400, {"error": "missing ?q="})
                try:
                    return self._send(200, self._predict(qs["q"][0], self._explain(qs.get("explain", [0])[0])))
                except ValueError as e:
                    return self._send(400, {"error": str(e)})
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if urlparse(self.path).path != "/classify":
                return self._send(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY:
                return self._send(400 if length <= 0 else 413, {"error": "body must be JSON, at most 1 MB"})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                explain = self._explain(body.get("explain"))
                if "texts" in body:
                    texts = body["texts"]
                    if not isinstance(texts, list) or len(texts) > MAX_TEXTS:
                        raise ValueError(f"texts must be a list of at most {MAX_TEXTS} strings")
                    return self._send(200, {"results": [self._predict(t, explain) for t in texts]})
                if "text" in body:
                    return self._send(200, self._predict(body["text"], explain))
                raise ValueError('send {"text": "..."} or {"texts": [...]}')
            except (ValueError, UnicodeDecodeError) as e:
                return self._send(400, {"error": str(e)})

    return Handler


def serve(model: Model, host: str = "127.0.0.1", port: int = 8000, quiet: bool = False) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(model, quiet))
    print(f"serving on http://{host}:{httpd.server_port}  (POST /classify, GET /classify?q=, GET /health)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
