from collections import defaultdict
import sys

from .models import BaseRetriever, ConfigError


def positive_number(value, name):
    if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
        raise ConfigError(f"{name} must be finite and positive")
    return float(value)


def validate_rrf(retrievers, rrf_k, candidate_k):
    if not isinstance(retrievers, list) or not retrievers:
        raise ConfigError("Expected a nonempty retrievers list")
    positive_number(rrf_k, "rrf_k")
    if candidate_k is not None and (type(candidate_k) is not int or candidate_k < 1):
        raise ConfigError("candidate_k must be a positive integer")


class RrfRetriever(BaseRetriever):
    def __init__(self, retrievers, rrf_k=60.0, candidate_k=None):
        super().__init__()
        validate_rrf(retrievers, rrf_k, candidate_k)
        self.rrf_k = float(rrf_k)
        self.candidate_k = candidate_k
        self.retrievers = []
        for entry in retrievers:
            if (not isinstance(entry, dict) or entry.keys() - {"retriever", "weight"}
                    or not isinstance(entry.get("retriever"), BaseRetriever)):
                raise ConfigError("Invalid RRF child")
            self.retrievers.append((entry["retriever"], positive_number(entry.get("weight", 1), "weight")))

    def index(self, chunks):
        for child, _ in self.retrievers:
            child.index(chunks)

    def search(self, query, top_k=5):
        if top_k <= 0:
            return []
        depth = max(top_k, self.candidate_k or max(4 * top_k, 20))
        scores = defaultdict(float)
        for child, weight in self.retrievers:
            for rank, (cid, _) in enumerate(child.search(query, top_k=depth)[:depth], 1):
                scores[cid] += weight / (self.rrf_k + rank)
        return sorted(scores.items(), key=lambda row: (-row[1], row[0]))[:top_k]
