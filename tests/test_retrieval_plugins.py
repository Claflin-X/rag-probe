import json
import math
from pathlib import Path
import tempfile
import unittest

from rag_probe.models import (BaseLoader, BaseRetriever, BaseSplitter, BaseTokenizer,
                              Chunk, ConfigError, EvalCase, PluginError)
from rag_probe.plugins import load_plugin
from rag_probe.splitters import FixedSplitter
from rag_probe.retrieval import BM25Retriever, CjkBigramTokenizer, evaluate_retrieval


def make(cid, text, path=None):
    return Chunk(cid, "doc"+cid, 0, text, 0, len(text), len(text), 1, path or [])


class RetrievalTests(unittest.TestCase):
    def test_same_target_multiple_hits(self):
        chunks = [make("a", "test"), make("b", "test")]
        case = EvalCase("q", "test", expected_substrings=["test", "missing"])
        result = evaluate_retrieval(BM25Retriever(), chunks, [case]).results[0]
        self.assertEqual(result.recall_at_k, .5)
        self.assertEqual(result.mrr_at_k, 1)
        self.assertTrue(all(h.matched for h in result.hits))

    def test_tokenizer(self):
        tok = CjkBigramTokenizer()
        self.assertCountEqual(tok.tokenize("医用泵，RAG 123"), ["医", "用", "泵", "医用", "用泵", "rag", "123"])
        self.assertEqual(tok.estimate_tokens(""), 0)
        self.assertGreaterEqual(tok.estimate_tokens(" "), 1)

    def test_search(self):
        r = BM25Retriever()
        self.assertEqual(r.search("x"), [])
        r.index([make("z", "!")])
        self.assertEqual(r.search("x"), [])
        chunks = [make("b", "输液泵 RAG"), make("a", "输液泵 RAG"), make("c", "输液器")]
        r.index(chunks)
        self.assertEqual(r.search(" "), [])
        self.assertEqual(r.search("unknown"), [])
        self.assertEqual([cid for cid, _ in r.search("输液泵 rag", 2)], ["a", "b"])
        self.assertEqual(r.search("液泵", 1)[0][0], "a")
        r.index([make("x", "abc")])
        self.assertAlmostEqual(r.search("ABC")[0][1], math.log(1+0.5/1.5))

    def test_heading(self):
        c = make("c", "details", ["医疗器械"])
        for flag in (True, False):
            r = BM25Retriever(include_heading_path=flag)
            r.index([c])
            self.assertEqual(bool(r.search("医疗")), flag)
            self.assertEqual(c.text, "details")

    def test_metrics(self):
        chunks = [make("a", "pump"), make("b", "pump test")]
        cases = [EvalCase("q", "pump", ["docb"], ["b", "c"], ["test"]),
                 EvalCase("miss", "unknown", ["doca"])]
        r = BM25Retriever()
        summary = evaluate_retrieval(r, chunks, cases, top_k=2)
        self.assertEqual(summary.hit_rate_at_k, .5)
        self.assertEqual(summary.mean_recall_at_k, .375)
        self.assertEqual(summary.mrr_at_k, .25)
        result = summary.results[0]
        self.assertEqual(result.missed_targets, ["chunk:c"])
        self.assertEqual(result.matched_targets, ["doc:docb", "chunk:b", "substring:test"])
        self.assertEqual([h.matched for h in result.hits], [False, True])
        json.dumps(summary.to_dict(), allow_nan=False)
        self.assertEqual(evaluate_retrieval(r, chunks, cases, top_k=1).hit_rate_at_k, 0)
        self.assertEqual(evaluate_retrieval(r, [], []).total_queries, 0)
        with self.assertRaises(ConfigError):
            evaluate_retrieval(r, chunks, [EvalCase("bad", "x")])


SOURCE = """
from rag_probe.models import BaseLoader, BaseSplitter, BaseTokenizer, BaseRetriever, Document
class Loader(BaseLoader):
    extensions = ('.x',)
    def load(self, path, *, doc_id=None): return Document(doc_id, str(path), 'abc')
class Splitter(BaseSplitter):
    def split(self, doc): return []
class Tokenizer(BaseTokenizer):
    def tokenize(self, text): return [self.options.get('prefix', '') + text]
    def estimate_tokens(self, text): return 7
class Retriever(BaseRetriever):
    def index(self, chunks): self.chunks = chunks
    def search(self, query, top_k=5): return [(c.chunk_id, 1.) for c in self.chunks[:top_k]]
class Broken(Loader):
    def __init__(self, options): raise ValueError('init failed')
"""


class PluginTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "plugin.py"
        self.path.write_text(SOURCE, encoding="utf-8")

    def test_absolute_and_relative(self):
        loader = load_plugin(f"{self.path}:Loader", BaseLoader)
        doc = loader.load(self.path, doc_id="d")
        self.assertEqual(doc.text, "abc")
        splitter = load_plugin("plugin.py:Splitter", BaseSplitter, base_dir=self.root)
        self.assertEqual(splitter.split(doc), [])
        tok = load_plugin("plugin.py:Tokenizer", BaseTokenizer, {"prefix": "+"}, base_dir=self.root)
        self.assertEqual(tok.tokenize("a"), ["+a"])
        self.assertEqual(FixedSplitter(tokenizer=tok).split(doc)[0].est_tokens, 7)
        r = load_plugin(f"{self.path}:Retriever", BaseRetriever)
        r.index([make("c", "hi")])
        self.assertEqual(r.search("x"), [("c", 1.)])

    def test_same_name(self):
        other = self.root / "sub" / "plugin.py"
        other.parent.mkdir()
        other.write_text(SOURCE.replace("return 7", "return 8"), encoding="utf-8")
        a, b = [load_plugin(f"{p}:Tokenizer", BaseTokenizer) for p in (self.path, other)]
        self.assertNotEqual(type(a).__module__, type(b).__module__)
        self.assertEqual([t.estimate_tokens("x") for t in (a, b)], [7, 8])

    def test_invalid(self):
        (self.root / "bad.py").write_text("raise RuntimeError('oops')")
        (self.root / "bad.txt").write_text(SOURCE)
        for spec in ("plugin.py", "plugin.py:", "absent.py:X", "bad.txt:Loader",
                     "plugin.py:Missing", "plugin.py:BaseLoader", "plugin.py:Tokenizer",
                     "plugin.py:Broken", "bad.py:X"):
            with self.subTest(spec=spec), self.assertRaises(PluginError) as caught:
                load_plugin(spec, BaseLoader, base_dir=self.root)
            self.assertIn(spec, str(caught.exception))
