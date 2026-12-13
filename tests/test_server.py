import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from headline_classifier.model import Model
from headline_classifier.server import make_handler


@pytest.fixture(scope="module")
def base():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Model.load(), quiet=True))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_health(base):
    status, body = call(base + "/health")
    assert status == 200 and body["ok"] and "sports" in body["labels"]


def test_get_classify(base):
    status, body = call(base + "/classify?q=Oil+prices+jump+after+OPEC+cuts&explain=2")
    assert status == 200 and body["label"] == "business"
    assert len(body["top_terms"]) == 2


def test_post_single_and_batch(base):
    status, body = call(base + "/classify", {"text": "Pakistan beat India by 5 wickets"})
    assert status == 200 and body["label"] == "sports"
    status, body = call(base + "/classify", {"texts": ["UN calls for ceasefire", "Apple unveils new iPhone"]})
    assert [r["label"] for r in body["results"]] == ["world", "scitech"]


def test_unicode_round_trip(base):
    text = "اقوام متحدہ کا اجلاس"
    status, body = call(base + "/classify", {"text": text})
    assert status == 200 and body["text"] == text


@pytest.mark.parametrize("payload", [b"not json", {"nothing": 1}, {"text": 5}, {"texts": "x"}, [1, 2], {"text": "a", "explain": "x"}])
def test_bad_requests(base, payload):
    status, body = call(base + "/classify", payload)
    assert status == 400 and "error" in body


def test_missing_query_and_404(base):
    assert call(base + "/classify")[0] == 400
    assert call(base + "/nope")[0] == 404
