import json
import unittest

from rag_probe.models import BaseSplitter, Chunk, ConfigError, Document
from rag_probe.loaders import MarkdownLoader
from rag_probe.splitters import FixedSplitter, RecursiveSplitter, MarkdownSplitter
from rag_probe.linter import lint_chunks


def markdown(text):
    return Document("d", "x.md", text, list(MarkdownLoader()._blocks(text)))


DOC = markdown("# T\n正文 abc。\n\n## Sub\n正文\n~~~py\n# hidden\n123456789\n~~~\n\n"
               "| H |\n| --- |\n| 123456 |\n\n尾巴。" + " long. 测试！" * 10)


class SplitTests(unittest.TestCase):
    def test_heading_chain(self):
        doc = markdown("# A\n## B\nbody\n## C\nnext")
        chunks = MarkdownSplitter().split(doc)
        self.assertEqual([c.heading_path for c in chunks], [["A", "B"], ["A", "C"]])
        self.assertFalse(lint_chunks(doc, chunks, min_chars=0)["issues"])

    def test_odd_fence(self):
        doc = markdown("~~~py\nunclosed")
        issues = lint_chunks(doc, MarkdownSplitter().split(doc))["issues"]
        self.assertIn("broken_code_fence", {i.rule for i in issues})

    def test_offsets(self):
        for cls in (FixedSplitter, RecursiveSplitter, MarkdownSplitter):
            self.assertEqual(cls().split(markdown("")), [])
            for size in (1, 4, 13, 24, 60, 500):
                for overlap in {0, size//2, size-1}:
                    chunks = cls(dict(chunk_size=size, chunk_overlap=overlap)).split(DOC)
                    previous = 0
                    for i, c in enumerate(chunks):
                        json.dumps(c.to_dict())
                        s, e = c.start_offset, c.end_offset
                        self.assertTrue(0 <= s < e <= len(DOC.text))
                        self.assertFalse(DOC.text[previous:s].strip())
                        self.assertEqual(c.text, DOC.text[s:e])
                        self.assertEqual(c.char_len, e-s)
                        self.assertEqual(c.chunk_id, f"d#c{i:04d}")
                        self.assertEqual(c.meta["overlap_chars"], max(0, previous-s))
                        self.assertTrue(e-s <= size or c.meta["oversized_atomic"])
                        previous = e
                    self.assertEqual(previous, len(DOC.text))
                    if cls is MarkdownSplitter:
                        self.assertFalse([i for i in lint_chunks(DOC, chunks)["issues"]
                                          if i.severity == "error"])

    def test_structure(self):
        issues = lint_chunks(DOC, FixedSplitter(chunk_size=4).split(DOC))["issues"]
        rules = {i.rule for i in issues}
        self.assertTrue({"broken_code_fence", "broken_table", "orphan_heading"} <= rules)
        chunks = MarkdownSplitter(chunk_size=14, chunk_overlap=3).split(DOC)
        self.assertEqual(chunks[0].heading_path, ["T"])
        self.assertIn("正文", chunks[0].text)
        atoms = [c for c in chunks if c.meta.get("oversized_atomic")]
        self.assertEqual(len(atoms), 2)
        self.assertEqual(atoms[0].heading_path, ["T", "Sub"])
        result = lint_chunks(DOC, chunks)
        self.assertEqual(result["stats"]["issue_counts"]["rule"]["oversized_chunk"], 2)
        self.assertFalse(any(i.rule == "orphan_heading" for i in result["issues"]))
        raw = MarkdownSplitter(chunk_size=5, protect_code_blocks=False, protect_tables=False)
        self.assertIn("broken_table", {i.rule for i in lint_chunks(DOC, raw.split(DOC))["issues"]})

    def test_config(self):
        for size, overlap in [(0, 0), (True, 0), (3, 3), (2, -1), (1.5, 0)]:
            with self.assertRaises(ConfigError):
                FixedSplitter(chunk_size=size, chunk_overlap=overlap)
        chunks = RecursiveSplitter(chunk_size=5, chunk_overlap=1, separators=["/"]).split(markdown("ab/cdef"))
        self.assertEqual([c.text for c in chunks], ["ab/", "/cdef"])

    def test_buggy_plugin(self):
        class Bad(BaseSplitter):
            def split(self, doc):
                return [Chunk("c", "d", 0, "bad", 2, 5, 3, 1)]
        issues = lint_chunks(DOC, Bad().split(DOC))["issues"]
        self.assertEqual(issues[0].rule, "offset_mismatch")
        json.dumps(issues[0].to_dict())

    def test_stats(self):
        doc = markdown("a b a\tb ")
        chunks = FixedSplitter(chunk_size=4).split(doc)
        stats = lint_chunks(doc, chunks, max_chars=3)["stats"]
        self.assertEqual(stats["issue_counts"], {"severity": {"warn": 5},
                         "rule": {"tiny_chunk": 2, "oversized_chunk": 2, "duplicate_chunk": 1}})
        self.assertEqual(stats["char_p90"], 4)
        self.assertEqual(stats["token_total"], 4)
        self.assertEqual(lint_chunks(doc, [])["stats"]["char_p50"], 0)
