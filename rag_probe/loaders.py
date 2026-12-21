import re
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .models import BaseLoader, Document, LoaderError, SourceBlock


def _normalize(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _table(rows):
    width = max(map(len, rows), default=0)
    if not width:
        return ""
    lines = []
    for row in rows:
        cells = [" ".join(cell.split()).replace("|", r"\|") for cell in row]
        lines.append("| " + " | ".join(cells + [""] * (width - len(row))) + " |")
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


def _assemble(items):
    parts, blocks = [], []
    for kind, text, level in items:
        text = _normalize(text)
        if kind != "code_fence":
            text = text.strip()
        if not text:
            continue
        if level:
            text = "#" * level + " " + text
        start = blocks[-1].end_offset + 2 if blocks else 0
        parts.append(text)
        blocks.append(SourceBlock(kind, start, start + len(text), level))
    return "\n\n".join(parts), blocks


class _Loader(BaseLoader):
    def load(self, path, *, doc_id=None):
        path = Path(path)
        try:
            text, blocks = self._read(path)
            return Document(doc_id if doc_id is not None else path.stem, str(path), text, blocks)
        except Exception as exc:
            raise LoaderError(f"{path}: {exc}") from exc


class TextLoader(_Loader):
    extensions = (".txt",)

    def _read(self, path):
        text = _normalize(path.read_text(encoding="utf-8-sig"))
        return text, list(self._blocks(text))

    def _blocks(self, text):
        start = None
        offset = 0
        for line in text.split("\n") + [""]:
            if line.strip():
                if start is None:
                    start = offset
            elif start is not None:
                yield SourceBlock("paragraph", start, offset - 1)
                start = None
            offset += len(line) + 1


_HEADING = re.compile(r" {0,3}(#{1,6})(?=\s|$)")
_FENCE = re.compile(r" {0,3}(\x60{3,}|~{3,})")


def _divider(line):
    cells = line.strip().removeprefix("|").removesuffix("|").split("|")
    return "|" in line and all(re.fullmatch(r"\s*:?-+:?\s*", c) for c in cells)


class MarkdownLoader(TextLoader):
    extensions = (".md", ".markdown")

    def _blocks(self, text):
        lines = text.split("\n")
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line) + 1)

        def table_at(i):
            return "|" in lines[i] and i + 1 < len(lines) and _divider(lines[i + 1])

        def special(i):
            return _HEADING.match(lines[i]) or _FENCE.match(lines[i]) or table_at(i)

        i = 0
        while i < len(lines):
            line = lines[i]
            first = i
            i += 1
            level = 0
            if not line.strip():
                continue
            if fence := _FENCE.match(line):
                kind = "code_fence"
                mark = fence[1]
                close = re.compile(r" {0,3}" + mark[0] + "{%d,}" % len(mark) + r"[ \t]*")
                while i < len(lines):
                    i += 1
                    if close.fullmatch(lines[i - 1]):
                        break
            elif heading := _HEADING.match(line):
                kind, level = "heading", len(heading[1])
            elif table_at(first):
                kind = "table"
                i += 1
                while i < len(lines) and "|" in lines[i] and not special(i):
                    i += 1
            else:
                kind = "paragraph"
                while i < len(lines) and lines[i].strip() and not special(i):
                    i += 1
            yield SourceBlock(kind, starts[first], starts[i] - 1, level)


class _Html(HTMLParser):
    ignored = {"script", "style", "noscript", "head"}
    boundaries = {"p", "div", "li", "section", "article", "pre", "table",
                  "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self):
        super().__init__()
        self.items = []
        self.skip = []
        self.buf = []
        self.tag = ""
        self.rows = None
        self.cell = None

    def flush(self):
        text = "".join(self.buf)
        self.buf.clear()
        if self.tag == "pre":
            self.items.append(("code_fence", text, 0))
        else:
            level = int(self.tag[1]) if self.tag.startswith("h") else 0
            self.items.append(("heading" if level else "paragraph", " ".join(text.split()), level))
        self.tag = ""

    def handle_data(self, data):
        if self.skip:
            return
        if self.cell is not None:
            self.cell.append(data)
        elif self.rows is None:
            self.buf.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in self.ignored:
            self.skip.append(tag)
        if self.skip:
            return
        if tag == "br":
            self.handle_data("\n")
        elif self.rows is not None:
            if tag == "tr":
                self.rows.append([])
            elif tag in ("td", "th"):
                self.cell = []
            elif tag == "p":
                self.handle_data(" ")
        elif self.tag != "pre" and tag in self.boundaries:
            self.flush()
            if tag == "table":
                self.rows = []
            else:
                self.tag = tag

    def handle_endtag(self, tag):
        if self.skip:
            if self.skip[-1] == tag:
                self.skip.pop()
        elif self.rows is not None:
            if tag in ("td", "th") and self.cell is not None:
                if not self.rows:
                    self.rows.append([])
                self.rows[-1].append("".join(self.cell))
                self.cell = None
            elif tag == "table":
                self.items.append(("table", _table(self.rows), 0))
                self.rows = None
        elif tag in self.boundaries and (self.tag != "pre" or tag == "pre"):
            self.flush()


class HtmlLoader(_Loader):
    extensions = (".html", ".htm")

    def _read(self, path):
        parser = _Html()
        parser.feed(path.read_text(encoding="utf-8-sig"))
        parser.close()
        parser.flush()
        return _assemble(parser.items)


def _paragraph(p):
    return "".join((n.text or "") if n.tag == "t" else "\t" if n.tag == "tab" else "\n"
                   for n in p.iter() if n.tag in {"t", "tab", "br", "cr"})


class DocxLoader(_Loader):
    extensions = (".docx",)

    def _read(self, path):
        limit = self.options.get("max_uncompressed_bytes", 20 * 1024 * 1024)
        with ZipFile(path) as archive:
            if sum(item.file_size for item in archive.infolist()) > limit:
                raise LoaderError(f"uncompressed DOCX exceeds {limit} bytes")
            with archive.open("word/document.xml") as stream:
                data = stream.read(limit + 1)
            if len(data) > limit:
                raise LoaderError("document.xml exceeds size limit")
        root = ET.fromstring(data)
        for node in root.iter():
            node.tag = node.tag.split("}")[-1]
        body = root.find("body")
        if body is None:
            raise LoaderError("missing document body")
        items = []
        for node in body:
            if node.tag == "p":
                style = node.find("pPr/pStyle")
                value = ""
                if style is not None:
                    value = next((v for k, v in style.attrib.items() if k.split("}")[-1] == "val"), "")
                match = re.fullmatch(r"(?:Heading|标题)\s*([1-6])", value, re.I)
                level = int(match[1]) if match else 0
                items.append(("heading" if level else "paragraph", _paragraph(node), level))
            elif node.tag == "tbl":
                rows = [[" ".join(_paragraph(p) for p in cell.findall("p"))
                         for cell in row.findall("tc")] for row in node.findall("tr")]
                items.append(("table", _table(rows), 0))
        return _assemble(items)


def load_document(path, *, loaders=None, doc_id=None):
    path = Path(path)
    defaults = [TextLoader(), MarkdownLoader(), HtmlLoader(), DocxLoader()]
    routes = {ext: loader for loader in defaults for ext in loader.extensions}
    if isinstance(loaders, dict):
        routes.update({ext.lower(): loader for ext, loader in loaders.items()})
    else:
        routes.update({ext.lower(): loader for loader in loaders or [] for ext in loader.extensions})
    loader = routes.get(path.suffix.lower())
    if loader is None:
        raise LoaderError(f"Unsupported extension: {path.suffix}")
    return loader.load(path, doc_id=doc_id)
