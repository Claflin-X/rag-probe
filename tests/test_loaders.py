import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile, ZIP_DEFLATED

from rag_probe.loaders import load_document, TextLoader
from rag_probe.models import LoaderError


class LoadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def read(self, name, data, **kwargs):
        path = self.root / name
        path.write_bytes(data.encode() if isinstance(data, str) else data)
        return load_document(path, **kwargs)

    def check(self, doc, expected):
        json.dumps(doc.to_dict())
        self.assertNotIn("\r", doc.text)
        self.assertEqual([(b.kind, doc.text[b.start_offset:b.end_offset]) for b in doc.blocks],
                         expected)

    def test_txt(self):
        doc = self.read("t.TXT", "\ufeff甲\r\n乙\r \r\n丙")
        self.check(doc, [("paragraph", "甲\n乙"), ("paragraph", "丙")])
        with self.assertRaises(LoaderError):
            self.read("x.txt", b"\xff")

    def test_dispatch(self):
        class Custom(TextLoader):
            extensions = (".md", ".new")
        for name in ("x.md", "x.new"):
            doc = self.read(name, "# x", loaders=[Custom()], doc_id="custom")
            self.assertEqual(doc.doc_id, "custom")
            self.check(doc, [("paragraph", "# x")])
        with self.assertRaises(LoaderError):
            self.read("x.new", "x")

    def test_markdown(self):
        for fence in ("~~~", "\x60"*3):
            code = fence + "py\n# hidden\n" + fence
            table = "| A |\n| --- |\n| x |"
            doc = self.read("x.markdown", "###### T\r\nabc\r" + code + "\r\n" + table)
            self.check(doc, [("heading", "###### T"), ("paragraph", "abc"),
                             ("code_fence", code), ("table", table)])
            self.assertEqual(doc.blocks[0].level, 6)

    def test_html(self):
        doc = self.read("x.htm", """<style>bad</style><h2>Title</h2><script>bad</script>
        <noscript>bad</noscript><p>A <b>B</b></p><pre> a\r\n# b</pre>
        <table><tr><th>H</th></tr><tr><td>x</td></tr></table>""")
        self.check(doc, [("heading", "## Title"), ("paragraph", "A B"),
                         ("code_fence", " a\n# b"), ("table", "| H |\n| --- |\n| x |")])

    def archive(self, xml=None):
        data = io.BytesIO()
        with ZipFile(data, "w", ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
            <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
            <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>""")
            z.writestr("_rels/.rels", """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
            <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>""")
            if xml is not None:
                z.writestr("word/document.xml", xml)
        return data.getvalue()

    def test_docx(self):
        xml = """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
        <w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>T</w:t></w:r></w:p>
        <w:p><w:r><w:t>before</w:t></w:r></w:p>
        <w:tbl><w:tblPr/><w:tblGrid><w:gridCol/></w:tblGrid>
        <w:tr><w:tc><w:p><w:r><w:t>H</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
        <w:p><w:r><w:t>after</w:t></w:r></w:p></w:body></w:document>"""
        doc = self.read("x.docx", self.archive(xml))
        self.check(doc, [("heading", "# T"), ("paragraph", "before"),
                         ("table", "| H |\n| --- |"), ("paragraph", "after")])

    def test_invalid_docx(self):
        for data, message in [(b"bad", "zip"), (self.archive(), "document.xml"),
                              (self.archive(b"x" * (20*1024*1024+1)), "exceeds")]:
            with self.assertRaisesRegex(LoaderError, message):
                self.read("bad.docx", data)
