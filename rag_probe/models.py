from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


class RagProbeError(Exception):
    pass


class ConfigError(RagProbeError):
    pass


class PluginError(RagProbeError):
    pass


class LoaderError(RagProbeError):
    pass


class _Model:
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SourceBlock(_Model):
    kind: Literal["heading", "paragraph", "code_fence", "table"]
    start_offset: int
    end_offset: int
    level: int = 0
    meta: dict = field(default_factory=dict)


@dataclass
class Document(_Model):
    doc_id: str
    source_path: str
    text: str
    blocks: list[SourceBlock] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class Chunk(_Model):
    chunk_id: str
    doc_id: str
    index: int
    text: str
    start_offset: int
    end_offset: int
    char_len: int
    est_tokens: int
    heading_path: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class LintIssue(_Model):
    rule: str
    severity: Literal["error", "warn", "info"]
    doc_id: str
    chunk_id: str
    message: str
    details: dict = field(default_factory=dict)


@dataclass
class EvalCase(_Model):
    query_id: str
    query: str
    expected_doc_ids: list[str] = field(default_factory=list)
    expected_chunk_ids: list[str] = field(default_factory=list)
    expected_substrings: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@dataclass
class RetrievalHit(_Model):
    chunk_id: str
    doc_id: str
    score: float
    rank: int
    matched: bool


@dataclass
class QueryEvalResult(_Model):
    query_id: str
    query: str
    hits: list[RetrievalHit]
    hit_at_k: bool
    recall_at_k: float
    mrr_at_k: float
    matched_targets: list[str]
    missed_targets: list[str]


@dataclass
class EvalSummary(_Model):
    k: int
    total_queries: int
    hit_rate_at_k: float
    mean_recall_at_k: float
    mrr_at_k: float
    results: list[QueryEvalResult]


class _Plugin(ABC):
    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})


class BaseLoader(_Plugin):
    extensions: tuple[str, ...] = ()

    @abstractmethod
    def load(self, path: Path, *, doc_id: str | None = None) -> Document: ...


class BaseSplitter(_Plugin):
    @abstractmethod
    def split(self, doc: Document) -> list[Chunk]: ...


class BaseTokenizer(_Plugin):
    @abstractmethod
    def tokenize(self, text: str) -> list[str]: ...

    @abstractmethod
    def estimate_tokens(self, text: str) -> int: ...


class BaseRetriever(_Plugin):
    @abstractmethod
    def index(self, chunks: list[Chunk]) -> None: ...

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]: ...
