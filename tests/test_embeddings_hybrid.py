from concurrent.futures import ThreadPoolExecutor
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch

from rag_probe.embeddings import HttpEmbeddingRetriever
from rag_probe.hybrid import RrfRetriever
from rag_probe.models import BaseRetriever, Chunk, ConfigError, RagProbeError
from rag_probe.retrieval import BM25Retriever


def chunk(cid, text, headings=None):
    return Chunk(cid, "doc", 0, text, 0, len(text), len(text), 1, headings or [])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server.calls.append(("GET", self.headers.get("Authorization")))
        self.send_error(404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        texts = req["input"]
        auth = self.headers.get("Authorization")
        self.server.calls.append((texts, auth, req["model"], self.path))
        mode = texts[0]
        if mode == "slow":
            self.server.started.set()
            self.server.release.wait(3)
            return
        status = {"redirect": 302, "error": 500}.get(mode, 200)
        mapping = {"zero": [0, 0], "negative": [-1, 0], "near": [1, 1],
                   "wrong": [1], "nan": [float("nan"), 0], "inf": [1, float("inf")],
                   "bad": [True, 1], "empty": []}
        data = [dict(index=i, embedding=mapping.get(t, [1, 0])) for i, t in enumerate(texts)]
        if mode == "missing":
            data.pop()
        if mode == "duplicate":
            data[-1]["index"] = 0
        if mode == "out":
            data[0]["index"] = len(data)
        body = (auth if status != 200 or mode == "broken" else json.dumps({"data": data[::-1]}))
        self.send_response(status)
        if status == 302:
            self.send_header("Location", self.server.url + "/leak")
        self.end_headers()
        self.wfile.write(body.encode())


class Embeddings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.url = "http://127.0.0.1:%s/v1/embeddings" % cls.server.server_port
        cls.server.started, cls.server.release = Event(), Event()
        thread = Thread(target=cls.server.serve_forever, daemon=True)
        thread.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def setUp(self):
        self.server.calls = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "cache.jsonl"
        env = patch.dict(os.environ, {"RAG_PROBE_TEST_KEY": "dummy-secret"})
        env.start()
        self.addCleanup(env.stop)

    def make(self, **extra):
        opts = dict(url=self.server.url, model="test", batch_size=2, cache_path=self.path,
                    headers={"Authorization": "Bearer ${RAG_PROBE_TEST_KEY}"})
        return HttpEmbeddingRetriever({**opts, **extra})

    def test_batch_order_cosine_ties_and_zero(self):
        r = self.make()
        self.assertEqual(r.search("q"), [])
        r.index([chunk(t, v) for t, v in zip("bacde", ["same","same","near","zero","negative"])])
        self.assertEqual([c[0] for c in self.server.calls], [["same","near"],["zero","negative"]])
        self.assertEqual(r.search("  "), [])
        self.assertEqual(r.search("zero"), [])
        self.assertEqual(len(self.server.calls), 2)
        self.assertEqual(r.search("q", 2), [("a", 1.), ("b", 1.)])
        self.assertAlmostEqual(r.search("q")[2][1], 2 ** -.5)
        self.assertEqual(len(r.search("q")), 3)
        r.index([])
        self.assertEqual(r.search("q"), [])

    def test_persistent_incremental_cache_and_headings(self):
        docs = [chunk("a", "private", ["A","B"])]
        for _ in range(2):
            r = self.make()
            r.index(docs)
            r.search("query")
        self.assertEqual(self.server.calls, [
            ([t], "Bearer dummy-secret", "test", "/v1/embeddings")
            for t in ("A\nB\nprivate", "query")])
        r.index(docs + [chunk("b","new")])
        self.assertEqual(self.server.calls[-1][0], ["new"])
        self.make(include_heading_path=False).index(docs)
        self.assertEqual(self.server.calls[-1][0], ["private"])
        self.make(model="other").index(docs)
        raw = self.path.read_text()
        self.assertEqual(len(raw.splitlines()), 5)
        for value in ("private","dummy-secret","Authorization"):
            self.assertNotIn(value, raw)
        for line in raw.splitlines():
            self.assertEqual(set(json.loads(line)), {"model","text_sha256","vector"})

    def test_invalid_cache(self):
        for value in ("{", "[]", *[json.dumps(dict(model="test", text_sha256="0"*64, vector=v))
                                    for v in ([], [False], ["str"], [float("inf")])]):
            self.path.write_text(value)
            with self.assertRaises(ConfigError):
                self.make()

    def test_invalid_options_and_missing_env(self):
        for key, value in (("url","ftp://x"), ("url","http://"), ("model"," "),
                           ("batch_size", True), ("timeout_s", 0), ("timeout_s", float("nan")),
                           ("include_heading_path", 1), ("headers", {"x":1})):
            with self.assertRaises(ConfigError):
                self.make(**{key:value})
        for value in ("", None):
            os.environ.pop("RAG_PROBE_TEST_KEY", None)
            if value is not None:
                os.environ["RAG_PROBE_TEST_KEY"] = value
            with self.assertRaises(ConfigError):
                self.make()

    def test_errors_no_redirect_no_leaks(self):
        r = self.make()
        r.index([chunk("a", "ok")])
        before = self.path.read_bytes()
        close = http.client.HTTPConnection.close
        closed = set()

        def track(conn):
            closed.add(conn)
            close(conn)

        with patch.object(http.client.HTTPConnection, "close", track):
            for mode in ("redirect","error","broken","wrong","missing","out","nan","inf","bad","empty"):
                with self.subTest(mode=mode):
                    count = len(self.server.calls)
                    with self.assertRaises(RagProbeError) as caught:
                        r.search(mode)
                    self.assertNotIn("dummy-secret", str(caught.exception))
                    self.assertEqual(len(self.server.calls), count + 1)
                    self.assertEqual(len(closed), count)
                    self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(all(conn.sock is None for conn in closed))
        with self.assertRaises(RagProbeError):
            r.index([chunk("a","duplicate"), chunk("b","other")])
        with self.assertRaises(RagProbeError):
            r.index([chunk(t,t) for t in ("first","second","error")])
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(r.search("ok"), [("a",1.)])

    def test_timeout_while_cache_hit(self):
        r = self.make(timeout_s=.6)
        r.index([chunk("a","fast")])
        before = self.path.read_bytes()
        with ThreadPoolExecutor(2) as pool:
            slow = pool.submit(r.search, "slow")
            try:
                self.assertTrue(self.server.started.wait(2))
                self.assertEqual(pool.submit(r.search, "fast").result(1), [("a",1.)])
                self.assertFalse(slow.done())
                with self.assertRaises(RagProbeError) as caught:
                    slow.result(2)
                self.assertNotIn("dummy-secret", str(caught.exception))
                self.assertEqual(self.path.read_bytes(), before)
            finally:
                self.server.release.set()

    def test_real_hybrid(self):
        r = RrfRetriever([dict(retriever=BM25Retriever()), dict(retriever=self.make(), weight=2)],
                         rrf_k=1, candidate_k=1)
        r.index([chunk("b","q"), chunk("a","other")])
        self.assertEqual(r.search("q",1), [("a",1.)])
        self.assertEqual(r.search("q",2), [("b",.5+2/3), ("a",1.)])


class Ranked(BaseRetriever):
    def index(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k=5):
        self.depth = top_k
        return [(cid, 1.) for cid in self.options["order"]]


class Hybrid(unittest.TestCase):
    def test_depth_and_ties(self):
        a, b = Ranked({"order":"ba"}), Ranked({"order":"ab"})
        children = [dict(retriever=a),dict(retriever=b)]
        for depth, k, expected in [(None,1,20),(None,6,24),(3,2,3),(1,2,2)]:
            r = RrfRetriever(children, candidate_k=depth)
            r.index([])
            self.assertEqual(r.search("q",k)[0], ("a",1/61+1/62))
            self.assertEqual((a.depth,b.depth),(expected,expected))

    def test_invalid(self):
        child = dict(retriever=Ranked())
        for args in [([],), ([{}],), ([dict(child, weight=False)],), ([child],0),
                     ([child],float("inf")), ([child],1,0), ([child],1,True)]:
            with self.assertRaises(ConfigError):
                RrfRetriever(*args)
