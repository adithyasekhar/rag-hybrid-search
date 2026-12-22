"""Bad days in production, against a real server process, a real index on disk, and two services it depends on over
HTTP: an embedding endpoint (Databricks API) and an LLM gateway. Either can be broken or frozen while people search."""
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from rag.embeddings import DatabricksEmbedder, HashEmbedder
from rag.index import build_index

ROOT = Path(__file__).resolve().parents[1]
COOLDOWN_S = 1.0
TOPICS = ["parking", "payroll", "badges", "printers", "travel", "training", "visitors", "laptops", "holidays", "phones",
          "recycling", "mentoring", "contracts", "invoices", "security", "wellness", "furniture", "catering", "archives",
          "translation"]
hasher = HashEmbedder(1024)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Dependencies(ThreadingHTTPServer):
    """embeddings: ok | down (503) | frozen | bad_request.  llm: ok | down | verifier_down."""
    daemon_threads = True
    request_queue_size = 128

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.embeddings, self.llm, self.embed_calls = "ok", "ok", 0
        self.thaw = threading.Event()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def handle_error(self, request, client_address):
        pass  # clients that gave up waiting


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, status, obj):
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(404, {})

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        if "/serving-endpoints/" in self.path:
            s.embed_calls += 1
            if s.embeddings == "frozen":
                s.thaw.wait(60)
            if s.embeddings == "down":
                return self.reply(503, {"error": "temporarily unavailable"})
            if s.embeddings == "bad_request":
                return self.reply(400, {"error": "input rejected"})
            vecs = hasher.embed_documents(body["input"])
            return self.reply(200, {"data": [{"index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)]})
        system, user = (m["content"] for m in body["messages"])
        verifying = "check whether claims" in system
        if s.llm == "down" or (s.llm == "verifier_down" and verifying):
            return self.reply(502, {"error": {"code": "upstream_unavailable", "message": "all down"}})
        if verifying:
            text = '[{"claim": 1, "supported": true, "reason": "stated"}]'
        else:  # answer with the first source, as a grounded model would
            text = re.search(r"\[1\] \(.*?\)\n(.*?)(?:\n|$)", user).group(1).rstrip(".") + " [1]."
        self.reply(200, {"choices": [{"message": {"content": text}}], "usage": {}, "x_gateway": {"served_by": "fake/m"}})


class World:
    def __init__(self, tmp_path):
        self.index_dir, self.deps, self.proc = tmp_path / "index", Dependencies(), None
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABRICKS", "RAG_", "QDRANT"))}
        self.env |= {"DATABRICKS_HOST": self.deps.url, "DATABRICKS_TOKEN": "test", "GATEWAY_URL": self.deps.url,
                     "GATEWAY_API_KEY": "test",
                     "DATABRICKS_CONFIG_FILE": str(tmp_path / "none"), "RAG_AUTH": "off", "RAG_MIN_RERANK_SCORE": "0.2",
                     "RAG_INDEX_DIR": str(self.index_dir), "RAG_EMBED_COOLDOWN_S": str(COOLDOWN_S)}
        corpus = tmp_path / "pages"
        corpus.mkdir()
        for i, t in enumerate(TOPICS):
            (corpus / f"{t}.md").write_text(f"# {t.title()}\n\nThe {t} desk is on floor {i + 1} and opens at nine.\n")
        saved = dict(os.environ)
        os.environ.update({k: v for k, v in self.env.items() if k.startswith("DATABRICKS")})
        os.environ.pop("DATABRICKS_CONFIG_PROFILE", None)
        try:
            build_index(corpus, self.index_dir, DatabricksEmbedder(min_interval_s=0))
        finally:
            os.environ.clear()
            os.environ.update(saved)

    def start(self):
        port = free_port()
        self.proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "live_app:create_app", "--port",
                                      str(port), "--log-level", "warning", "--app-dir", str(ROOT / "tests")],
                                     cwd=ROOT, env=self.env | {"PYTHONPATH": str(ROOT)})
        self.http = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=15,
                                 limits=httpx.Limits(max_connections=60))
        for _ in range(300):
            try:
                self.http.get("/healthz").raise_for_status()
                return
            except httpx.TransportError:
                time.sleep(0.1)
        raise RuntimeError("the service did not start")

    def kill(self):
        self.proc.kill()
        self.proc.wait(10)

    def search(self, query, mode="hybrid_rerank"):
        return self.http.post("/search", json={"query": query, "k": 3, "mode": mode})

    def ask(self, question):
        return self.http.post("/ask", json={"question": question, "k": 3}).json()


@pytest.fixture
def world(tmp_path):
    w = World(tmp_path)
    w.start()
    yield w
    w.kill()
    w.deps.thaw.set()
    w.deps.shutdown()


def test_forty_people_ask_at_once(world):
    """Each gets the answer to their own question, from the right page."""
    asked = [(t, f"Where is the {t} desk, asks person {n}?") for n in range(2) for t in TOPICS]
    with ThreadPoolExecutor(40) as pool:
        answers = list(pool.map(lambda a: world.ask(a[1]), asked))
    for (topic, question), a in zip(asked, answers):
        assert a["question"] == question and a["status"] == "answered" and "degraded" in a and not a["degraded"]
        assert a["answer"].startswith(f"The {topic} desk is on floor {TOPICS.index(topic) + 1} ")


@pytest.mark.parametrize("failure", ["down", "frozen"])
def test_embedding_service_outage(world, failure):
    """Keyword search still works, so searching should too: quickly, and saying that it's running on one leg."""
    world.deps.embeddings = failure
    t = time.monotonic()
    r = world.search("which floor is the parking desk on")
    assert r.status_code == 200 and time.monotonic() - t < 12
    assert r.json()["hits"][0]["chunk_id"].startswith("parking") and r.json()["degraded"] == ["dense"]
    calls, t = world.deps.embed_calls, time.monotonic()
    a = world.ask("Where is the payroll desk?")
    assert a["status"] == "answered" and a["degraded"] == ["dense"] and "floor 2" in a["answer"]
    assert world.deps.embed_calls == calls and time.monotonic() - t < 3  # nobody else waits for it to time out

    world.deps.embeddings = "ok"
    world.deps.thaw.set()
    time.sleep(COOLDOWN_S)
    r = world.search("which floor is the badges desk on")
    assert r.json()["degraded"] == [] and "dense" in r.json()["hits"][0]["retriever_ranks"]


def test_dense_only_search_cannot_fall_back(world):
    world.deps.embeddings = "down"
    r = world.search("parking", mode="dense")
    assert r.status_code == 503 and r.headers["retry-after"]


def test_one_rejected_query_does_not_switch_dense_search_off_for_everyone(world):
    world.deps.embeddings = "bad_request"
    assert world.search("something the endpoint refuses").json()["degraded"] == ["dense"]
    world.deps.embeddings = "ok"
    assert world.search("where is the travel desk").json()["degraded"] == []


def test_known_questions_survive_a_crash_and_an_outage(world):
    """The server is killed and restarted while the embedding service is down. Cached questions lose nothing."""
    q = "which floor is the laptops desk on"
    before = world.search(q).json()["hits"]
    world.deps.embeddings = "down"
    world.kill()
    world.start()
    r = world.search(q).json()
    assert r["degraded"] == [] and r["hits"] == before


def test_checker_outage_is_not_reported_as_missing_from_the_handbook(world):
    """The answer is in the handbook. If it can't be checked, say that, instead of claiming it isn't there."""
    world.deps.llm = "verifier_down"
    a = world.ask("Where is the parking desk?")
    assert a["status"] == "declined" and a["decline_reason"] == "error"
    assert "couldn't find" not in a["answer"] and "unavailable" in a["answer"]
    world.deps.llm = "down"
    assert world.ask("Where is the parking desk?")["decline_reason"] == "error"
    world.deps.llm = "ok"
    assert world.ask("Where is the parking desk?")["status"] == "answered"
