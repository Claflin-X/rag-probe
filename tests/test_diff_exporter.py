import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from rag_probe.cli import main
from rag_probe.config import assemble_config
from rag_probe.diff import compare_eval_files, compare_eval_reports
from rag_probe.exporter import export_eval_file, export_eval_to_traces
from rag_probe.models import ConfigError
from rag_probe.retrieval import BM25Retriever


def row(qid, hit=True):
    hits = [dict(rank=i, chunk_id=cid, doc_id=doc, matched=doc == "z", score=1/i)
            for i, (cid, doc) in enumerate(zip("abc", "zzd"), 1)]
    return dict(query_id=qid, query="ask", hit_at_k=hit, recall_at_k=.5 if hit else 0.,
                mrr_at_k=1. if hit else 0., matched_targets=["doc:z"] if hit else [],
                missed_targets=["doc:x"] if hit else ["doc:z", "doc:x"],
                hits=hits[::-1] if hit else [])


def report(*rows, k=3):
    n = len(rows)
    rate = sum(r["hit_at_k"] for r in rows) / (n or 1)
    return dict(chunks=[dict(chunk_id=c, text=c.upper()) for c in "abc"],
                stats=dict(chunk_count=3, char_p50=1, char_p90=1, token_total=3,
                           issue_counts=dict(severity=dict(error=1, warn=2))),
                eval=dict(k=k, total_queries=n, results=list(rows), hit_rate_at_k=rate,
                          mean_recall_at_k=rate/2, mrr_at_k=rate))


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a, self.b = self.root / "a.json", self.root / "b.json"

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding="utf-8")
        return path


class Compare(Files):
    def test_multidocument_cli_roundtrip(self):
        docs = self.root / "docs"
        docs.mkdir()
        (docs / "one.txt").write_text("apple", encoding="utf-8")
        cases = self.write(self.root / "cases.jsonl", dict(
            query_id="q", query="orange", expected_doc_ids=["two.txt"]))
        for target in (self.a, self.b):
            if target == self.b:
                (docs / "two.txt").write_text("orange juice", encoding="utf-8")
            with patch("builtins.print"):
                self.assertEqual(main(["eval", "--input", str(docs), "--cases", str(cases),
                                       "--out-json", str(target)]), 0)
        result = compare_eval_files(self.a, self.b)
        self.assertEqual(result["delta"], dict(chunk_count=1, char_p50=0, char_p90=7,
                         token_total=4, lint_error_count=0, lint_warn_count=1,
                         hit_rate_at_k=1, mean_recall_at_k=1, mrr_at_k=1))
        trace = export_eval_to_traces(json.loads(self.b.read_text(encoding="utf-8")))[0]
        self.assertEqual((trace["retrieved_ids"], trace["output"]), (["two.txt"], "orange juice"))

    def test_diff(self):
        a = report(row("down"), row("up",False), row("same"), row("old",False))
        b = report(row("up"), row("down",False), row("new"), row("same"), k=5)
        b["stats"].update(chunk_count=7, char_p50=3, char_p90=5, token_total=12,
                          issue_counts=dict(severity=dict(warn=5)))
        result = compare_eval_files(self.write(self.a,a), self.write(self.b,b))
        self.assertEqual(result, compare_eval_reports(a,b))
        self.assertEqual(result["delta"], dict(chunk_count=4, char_p50=2, char_p90=4,
                         token_total=9, lint_warn_count=3, lint_error_count=-1,
                         hit_rate_at_k=.25, mean_recall_at_k=.125, mrr_at_k=.25))
        self.assertEqual((result["k_mismatch"],result["base_k"],result["cand_k"]), (True,3,5))
        for group, qid in zip(("regressed","improved","unchanged","only_in_base","only_in_cand"),
                              ("down","up","same","old","new")):
            self.assertEqual([q["query_id"] for q in result[group]], [qid])
        detail = result["regressed"][0]
        self.assertEqual(detail["lost_matched_targets"],["doc:z"])
        self.assertEqual(detail["added_missed_targets"],["doc:z"])
        self.assertEqual(detail["delta"]["recall_at_k"],-.5)
        self.assertEqual(detail["base"]["hits"][0]["chunk_id"],"a")
        self.assertEqual(detail["cand"]["hits"],[])
        json.dumps(result,allow_nan=False)

    def test_tolerance_and_precedence(self):
        a = report(row("q"))
        for delta,mrr,group in [(5e-13,1,"unchanged"),(5e-13,.5,"regressed"),(2e-12,.5,"improved")]:
            b = report(dict(row("q"), recall_at_k=.5+delta, mrr_at_k=mrr))
            result = compare_eval_reports(a,b)
            self.assertFalse(result["k_mismatch"])
            self.assertEqual(len(result[group]),1)

    def test_invalid(self):
        a = report(row("q"))
        for bad in ({}, {"eval":{}}, report(row("q"),row("q")), report(row("q"),k=True),
                    report(dict(row("q"), recall_at_k=float("nan"))),
                    report(dict(row("q"), hits=[{}])), report(dict(row("q"),matched_targets="x")),
                    dict(a,eval=dict(a["eval"],total_queries=0))):
            with self.assertRaises(ConfigError):
                compare_eval_reports(a,bad)
            with self.assertRaises(ConfigError):
                export_eval_to_traces(bad)
        self.a.write_text("{")
        with self.assertRaises(ConfigError):
            compare_eval_files(self.a,self.a)


class Export(Files):
    def test_contract(self):
        data = report(row("q"),row("miss",False))
        first, miss = export_eval_to_traces(data)
        metrics = dict(hit_at_k=True,recall_at_k=.5,mrr_at_k=1.)
        self.assertEqual(first, dict(case_id="q", retrieved_ids=["z","d"], tool_calls=[],
                         output="A\nB\nC", metrics=dict(metrics,top_k=3,hit_count=3),
                         post_state=dict(metrics,lint_error_count=1,lint_warn_count=2,
                                         matched_count=1,missed_count=1)))
        self.assertEqual((miss["output"], miss["retrieved_ids"]),("",[]))
        self.assertEqual(export_eval_file(self.write(self.a,data),self.b,id_field="chunk"),2)
        lines = self.b.read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(lines[0])["retrieved_ids"],list("abc"))
        self.assertEqual(json.loads(lines[1]),miss)
        with self.assertRaises(ConfigError):
            export_eval_to_traces(data,id_field="bad")

    def test_atomic(self):
        self.write(self.a,report(row("q")))
        self.b.write_bytes(b"old")
        for target in ("rag_probe.exporter.os.replace","rag_probe.exporter.json.dumps"):
            with patch(target,side_effect=OSError), self.assertRaises(OSError):
                export_eval_file(self.a,self.b)
            self.assertEqual(self.b.read_bytes(),b"old")
            self.assertEqual(set(self.root.iterdir()),{self.a,self.b})
        with self.assertRaises(ConfigError):
            export_eval_file(self.write(self.a,{}),self.b)
        self.assertEqual(self.b.read_bytes(),b"old")


class Config(Files):
    def setUp(self):
        super().setUp()
        self.http = dict(type="builtin:http_embedding",
                         options=dict(url="http://127.0.0.1:1/v1/embeddings", model="fake",
                                      cache_path="vectors.jsonl",
                                      headers={"Authorization":"${RAG_PROBE_TEST_KEY}"}))
        self.plugin = dict(type="plugin",path="plugin.py:Example",weight=3)
        self.rrf = dict(type="builtin:rrf", options=dict(rrf_k=2,candidate_k=4,
                        retrievers=[dict(type="builtin:bm25"),self.http,self.plugin]))

    def config(self, spec, **kw):
        return assemble_config(self.write(self.a,dict(retriever=spec)), **kw)

    def test_no_construction(self):
        with patch.dict(os.environ,{"RAG_PROBE_TEST_KEY":""}):
            for spec in (self.http,self.rrf):
                self.assertIsNone(self.config(spec,include_retriever=False)["retriever"])
                with self.assertRaises(ConfigError):
                    self.config(spec)
        self.assertFalse((self.root/"vectors.jsonl").exists())

    def test_paths_plugin_and_tokenizer(self):
        (self.root/"plugin.py").write_text(
            "from rag_probe.models import BaseRetriever\n"
            "class Example(BaseRetriever):\n"
            "    def index(self,chunks): self.ids = chunks\n"
            "    def search(self,query,top_k=5): return [('p', 9)] if top_k==4 else []\n")
        self.assertNotEqual(self.root,Path.cwd())
        with patch.dict(os.environ,{"RAG_PROBE_TEST_KEY":"dummy"}):
            for spec in (self.http,self.rrf):
                config = self.config(spec)
                r = config["retriever"]
                if spec is self.rrf:
                    bm25, emb, plugin = r.retrievers
                    self.assertIsInstance(bm25[0],BM25Retriever)
                    self.assertIs(bm25[0].tokenizer,config["tokenizer"])
                    r.index([])
                    self.assertEqual(r.search("q",1),[("p",1.)])
                    r = emb[0]
                self.assertEqual(r.cache_path,self.root/"vectors.jsonl")

    def test_invalid_nested(self):
        for child in (self.rrf,dict(type="no"),dict(self.http,weight=0),
                      dict(self.plugin,weight=True),dict(type="builtin:http_embedding")):
            spec = dict(type="builtin:rrf",options=dict(retrievers=[child]))
            with self.assertRaises(ConfigError):
                self.config(spec,include_retriever=False)
