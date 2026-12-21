import math
import re
from collections import Counter, defaultdict

from .models import (BaseRetriever, BaseTokenizer, ConfigError, EvalSummary,
                     QueryEvalResult, RetrievalHit)


_HAN = r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
_RUN = re.compile(_HAN + r"+|[A-Za-z0-9]+")


class CjkBigramTokenizer(BaseTokenizer):
    def tokenize(self, text):
        terms = []
        for run in _RUN.findall(text):
            if run.isascii():
                terms.append(run.lower())
            else:
                terms.extend(run)
                terms.extend(run[i:i+2] for i in range(len(run)-1))
        return terms

    def estimate_tokens(self, text):
        words = re.findall(_HAN + r"|[A-Za-z0-9]+|\S", text)
        return max(int(bool(text)), sum(math.ceil(len(w)/4) for w in words))


class BM25Retriever(BaseRetriever):
    def __init__(self, options=None, *, k1=1.5, b=0.75, tokenizer=None, include_heading_path=True):
        super().__init__(options)
        self.k1 = self.options.get("k1", k1)
        self.b = self.options.get("b", b)
        self.tokenizer = self.options.get("tokenizer", tokenizer) or CjkBigramTokenizer()
        self.include_heading_path = self.options.get("include_heading_path", include_heading_path)
        if not (math.isfinite(self.k1) and self.k1 >= 0 and 0 <= self.b <= 1):
            raise ConfigError("Expected finite k1 >= 0 and b in [0,1]")
        self.index([])

    def index(self, chunks):
        postings = defaultdict(dict)
        lengths = {}
        for c in chunks:
            if c.chunk_id in lengths:
                raise ConfigError(f"Duplicate chunk_id: {c.chunk_id}")
            text = "\n".join([*c.heading_path, c.text]) if self.include_heading_path else c.text
            tokens = self.tokenizer.tokenize(text)
            lengths[c.chunk_id] = len(tokens)
            for term, count in Counter(tokens).items():
                postings[term][c.chunk_id] = count
        self.postings, self.lengths = postings, lengths
        self.avgdl = sum(lengths.values()) / max(1, len(lengths))

    def search(self, query, top_k=5):
        if not self.avgdl or top_k <= 0:
            return []
        scores = defaultdict(float)
        for term in dict.fromkeys(self.tokenizer.tokenize(query)):
            posting = self.postings.get(term, {})
            df = len(posting)
            idf = math.log1p((len(self.lengths) - df + .5) / (df + .5))
            for cid, tf in posting.items():
                norm = 1 - self.b + self.b * self.lengths[cid] / self.avgdl
                scores[cid] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(((cid, s) for cid, s in scores.items() if s > 0),
                      key=lambda pair: (-pair[1], pair[0]))[:top_k]


def _targets(case):
    targets = {}
    for kind, values in (("doc", case.expected_doc_ids), ("chunk", case.expected_chunk_ids),
                         ("substring", case.expected_substrings)):
        for value in values:
            if not isinstance(value, str) or not value:
                raise ConfigError(f"Invalid target for {case.query_id}")
            targets[f"{kind}:{value}"] = (kind, value)
    if not targets:
        raise ConfigError(f"No expected targets for {case.query_id}")
    return targets


def evaluate_retrieval(retriever, chunks, cases, *, top_k=5):
    if type(top_k) is not int or top_k < 1:
        raise ConfigError("top_k must be a positive integer")
    prepared = [(case, _targets(case)) for case in cases]
    lookup = {c.chunk_id: c for c in chunks}
    retriever.index(chunks)
    results = []
    for case, targets in prepared:
        hits, matched = [], set()
        rr = 0.0
        for rank, (cid, score) in enumerate(retriever.search(case.query, top_k=top_k)[:top_k], 1):
            c = lookup[cid]
            found = {key for key, (kind, value) in targets.items()
                     if (kind == "doc" and value == c.doc_id)
                     or (kind == "chunk" and value == cid)
                     or (kind == "substring" and value in c.text)}
            hits.append(RetrievalHit(cid, c.doc_id, score, rank, bool(found)))
            if found and not matched:
                rr = 1 / rank
            matched.update(found)
        results.append(QueryEvalResult(case.query_id, case.query, hits, bool(matched),
                                       len(matched) / len(targets), rr,
                                       [t for t in targets if t in matched],
                                       [t for t in targets if t not in matched]))
    n = len(results)
    return EvalSummary(top_k, n, sum(r.hit_at_k for r in results) / (n or 1),
                       sum(r.recall_at_k for r in results) / (n or 1),
                       sum(r.mrr_at_k for r in results) / (n or 1), results)
