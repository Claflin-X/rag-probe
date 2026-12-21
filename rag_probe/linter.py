import math
import re
from collections import Counter

from .models import Chunk, Document, LintIssue


def lint_chunks(doc: Document, chunks: list[Chunk], *, min_chars=40, max_chars=1200,
                dup_threshold=0.9) -> dict:
    """dup_threshold is reserved. Only exact whitespace-normalized duplicates count."""
    issues = []
    seen = {}
    blocks = [b for b in doc.blocks if b.kind in ("heading", "table", "code_fence")]
    for c in chunks:
        def report(rule, severity, message, **details):
            issues.append(LintIssue(rule, severity, doc.doc_id, c.chunk_id, message, details))

        s, e = c.start_offset, c.end_offset
        if not 0 <= s < e <= len(doc.text) or doc.text[s:e] != c.text:
            report("offset_mismatch", "error", "Chunk does not match source range", start=s, end=e)
        broken = set()
        orphan = False
        for b in blocks:
            if b.start_offset >= e:
                break
            if b.end_offset <= s:
                continue
            if b.kind == "heading":
                orphan |= s <= b.start_offset and b.end_offset <= e and not doc.text[b.end_offset:e].strip()
            elif s > b.start_offset or e < b.end_offset:
                broken.add(b.kind)
        if "code_fence" in broken or len(re.findall(r"(?m)^ {0,3}(?:\x60{3,}|~{3,})", c.text)) % 2:
            report("broken_code_fence", "error", "Truncated code block or unmatched fence")
        if "table" in broken:
            report("broken_table", "error", "Truncated table")
        if orphan or (not doc.blocks and re.search(r"(?m)^ {0,3}#{1,6}(?:[ \t]+[^\n]*)?\s*\Z", c.text)):
            report("orphan_heading", "warn", "Heading without following content")
        if c.char_len < min_chars:
            report("tiny_chunk", "warn", "Below minimum length", length=c.char_len)
        if c.char_len > max_chars or c.meta.get("oversized_atomic"):
            report("oversized_chunk", "warn", "Length limit exceeded", length=c.char_len,
                   oversized_atomic=bool(c.meta.get("oversized_atomic")))
        key = " ".join(c.text.split())
        if key in seen:
            report("duplicate_chunk", "warn", "Duplicate content", first_chunk_id=seen[key])
        else:
            seen[key] = c.chunk_id

    lengths = sorted(c.char_len for c in chunks)

    def percentile(p):
        return lengths[math.ceil(p * len(lengths)) - 1] if lengths else 0

    counts = {field: dict(Counter(getattr(i, field) for i in issues)) for field in ("severity", "rule")}
    stats = dict(chunk_count=len(chunks), char_min=min(lengths, default=0),
                 char_p50=percentile(.5), char_p90=percentile(.9), char_max=percentile(1),
                 token_total=sum(c.est_tokens for c in chunks), issue_counts=counts)
    return {"issues": issues, "stats": stats}
