import re

from .models import BaseSplitter, Chunk, ConfigError
from .retrieval import CjkBigramTokenizer


class FixedSplitter(BaseSplitter):
    _section_aware = False

    def __init__(self, options=None, *, chunk_size=500, chunk_overlap=0, tokenizer=None):
        super().__init__(options)
        self.size = self.options.get("chunk_size", chunk_size)
        self.overlap = self.options.get("chunk_overlap", chunk_overlap)
        self.tokenizer = self.options.get("tokenizer", tokenizer) or CjkBigramTokenizer()
        if (type(self.size) is not int or type(self.overlap) is not int
                or not 0 <= self.overlap < self.size):
            raise ConfigError("Expected integer 0 <= chunk_overlap < chunk_size")

    def _cut(self, text, start, end):
        return end

    def _ranges(self, doc):
        start = 0
        while start < len(doc.text):
            end = start + self.size
            if end >= len(doc.text):
                yield start, len(doc.text), {}
                return
            end = self._cut(doc.text, start, end)
            yield start, end, {}
            start = end - self.overlap

    def split(self, doc):
        chunks = []
        previous = 0
        headings = iter(b for b in doc.blocks if b.kind == "heading")
        heading = next(headings, None)
        stack = []
        for i, (start, end, meta) in enumerate(self._ranges(doc)):
            heading_limit = end - 1 if self._section_aware else start
            while heading and heading.start_offset <= heading_limit:
                while stack and stack[-1][0] >= heading.level:
                    stack.pop()
                title = doc.text[heading.start_offset:heading.end_offset].strip()
                title = re.sub(r"^#{1,6}(?:\s+|$)|\s+#+$", "", title)
                stack.append((heading.level, title))
                heading = next(headings, None)
            text = doc.text[start:end]
            meta["overlap_chars"] = max(0, previous - start)
            chunks.append(Chunk(f"{doc.doc_id}#c{i:04d}", doc.doc_id, i, text, start, end,
                                len(text), self.tokenizer.estimate_tokens(text),
                                [title for _, title in stack], meta))
            previous = end
        return chunks


class RecursiveSplitter(FixedSplitter):
    def __init__(self, options=None, *, separators=None, **kwargs):
        super().__init__(options, **kwargs)
        if separators is None:
            separators = ["\n\n", "\n", "。", "！", "？", ". ", " ", ""]
        self.separators = self.options.get("separators", separators)
        if not isinstance(self.separators, (list, tuple)) or not all(
                isinstance(s, str) for s in self.separators):
            raise ConfigError("separators must be a sequence of strings")

    def _cut(self, text, start, end):
        # Descend to a finer separator only if the coarser level cannot advance.
        for sep in self.separators:
            if not sep:
                break
            pos = text.rfind(sep, start, end)
            if pos >= start and pos + len(sep) > start + self.overlap:
                return pos + len(sep)
        return end


class MarkdownSplitter(RecursiveSplitter):
    _section_aware = True

    def __init__(self, options=None, *, protect_code_blocks=True, protect_tables=True, **kwargs):
        super().__init__(options, **kwargs)
        self.protected = {"code_fence": self.options.get("protect_code_blocks", protect_code_blocks),
                          "table": self.options.get("protect_tables", protect_tables)}

    def _ranges(self, doc):
        text = doc.text
        sections = [0]
        atoms = {}
        previous = None
        for b in doc.blocks:
            if b.kind == "heading" and b.start_offset:
                consecutive = (previous and previous.kind == "heading"
                               and not text[previous.end_offset:b.start_offset].strip())
                if not consecutive or b.end_offset - sections[-1] >= self.size:
                    sections.append(b.start_offset)
            if self.protected.get(b.kind) or b.kind == "heading":
                atoms[b.start_offset] = b.end_offset
            previous = b
        sections.append(len(text))
        pending = iter(atoms.items())
        atom = next(pending, None)
        for start, stop in zip(sections, sections[1:]):
            floor = start
            while start < stop:
                while atom and atom[1] <= start:
                    atom = next(pending, None)
                limit = min(start + self.size, stop)
                meta = {}
                # Consume whole atoms and forbid overlap from restarting inside one.
                while atom and atom[1] <= limit:
                    floor = atom[1]
                    atom = next(pending, None)
                if atom and atom[0] == start:
                    end = floor = atom[1]
                    meta["oversized_atomic"] = True
                elif atom and atom[0] < limit:
                    end = atom[0]
                elif limit == stop:
                    end = stop
                else:
                    end = self._cut(text, start, limit)
                    if end < floor or (floor > start and not text[floor:end].strip()):
                        end = limit
                if text[start:end].strip() or (start in atoms and end == atoms[start]):
                    yield start, end, meta
                if end == stop:
                    break
                if atom and end == atom[0]:
                    start = end
                else:
                    start = max(start + 1, floor, end - self.overlap)
