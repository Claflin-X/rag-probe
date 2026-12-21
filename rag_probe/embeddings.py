"""OpenAI-compatible embeddings. Never persist input text or request headers."""
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from threading import Lock
from urllib.parse import urlsplit

from .models import BaseRetriever, ConfigError, RagProbeError

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}")
_CACHE_LOCK = Lock()


def _expand(match):
    value = os.environ.get(match[1])
    if not value or not value.strip():
        raise ConfigError("Missing embedding header environment variable")
    return value


def validate_options(options):
    allowed = {"url", "model", "headers", "timeout_s", "batch_size",
               "include_heading_path", "cache_path"}
    if not isinstance(options, dict) or options.keys() - allowed:
        raise ConfigError("Invalid embedding options")
    model = options.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ConfigError("Embedding model required")
    url = options.get("url")
    try:
        if not isinstance(url, str) or re.search(r"[\s#\\\x00-\x1f]", url):
            raise ValueError
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or not parts.hostname
                or parts.username is not None or parts.port == 0 or parts.netloc.endswith(":")):
            raise ValueError
    except ValueError:
        raise ConfigError("Invalid embedding URL") from None
    headers = options.get("headers", {})
    if not isinstance(headers, dict):
        raise ConfigError("Invalid embedding headers")
    for name, value in headers.items():
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_~|-]+", name)
                or not isinstance(value, str) or re.search(r"[\r\n]", value)
                or "${" in _ENV.sub("", value)):
            raise ConfigError("Invalid embedding header")
    timeout = options.get("timeout_s", 30.0)
    batch = options.get("batch_size", 32)
    if (type(timeout) not in (int, float) or not 0 < timeout <= sys.float_info.max
            or type(batch) is not int or batch < 1
            or type(options.get("include_heading_path", True)) is not bool):
        raise ConfigError("Invalid embedding timeout, batch size or heading flag")
    path = options.get("cache_path")
    if path is not None and (not isinstance(path, (str, Path)) or not str(path).strip()
                             or "\x00" in str(path)):
        raise ConfigError("Invalid cache_path")
    return parts


def _vector(values):
    if not isinstance(values, list) or not values or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError
    return list(map(float, values))


def _unit(values):
    scale = max(map(abs, values))
    if not scale:
        return values
    scaled = [v / scale for v in values]
    norm = math.hypot(*scaled)
    return [v / norm for v in scaled]


def _read_cache(path):
    records, dims = {}, {}
    if path and path.exists():
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    row = json.loads(line)
                    model, key = row["model"], row["text_sha256"]
                    vector = _vector(row["vector"])
                    if (not isinstance(model, str) or not model.strip()
                            or not re.fullmatch("[0-9a-f]{64}", key)
                            or dims.setdefault(model, len(vector)) != len(vector)):
                        raise ValueError
                    records[model, key] = vector
        except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError):
            raise ConfigError("Invalid embedding cache") from None
    return records, dims


def _persist(path, model, updates, dimension):
    # Merge under a process-local lock so sibling retrievers can share a file.
    with _CACHE_LOCK:
        records, dims = _read_cache(path)
        if dims.get(model, dimension) != dimension:
            raise ConfigError("Inconsistent cache dimensions")
        records.update({(model, key): v for key, v in updates.items()})
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                             delete=False) as stream:
                tmp = Path(stream.name)
                for (m, key), vector in records.items():
                    print(json.dumps(dict(model=m, text_sha256=key, vector=vector),
                                     allow_nan=False), file=stream)
            os.replace(tmp, path)
        except OSError:
            raise RagProbeError("Cannot write embedding cache") from None
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)


class HttpEmbeddingRetriever(BaseRetriever):
    def __init__(self, options):
        self.url = validate_options(options)
        super().__init__(options)
        self.model = options["model"]
        self.batch_size = options.get("batch_size", 32)
        self.timeout_s = options.get("timeout_s", 30.0)
        self.include_heading_path = options.get("include_heading_path", True)
        self._headers = {"Content-Type": "application/json"}
        for name, template in options.get("headers", {}).items():
            value = _ENV.sub(_expand, template)
            if re.search(r"[\r\n]", value):
                raise ConfigError("Invalid embedding header")
            self._headers[name] = value
        self.cache_path = Path(options["cache_path"]) if options.get("cache_path") else None
        records, dims = _read_cache(self.cache_path)
        self._cache = {key: v for (m, key), v in records.items() if m == self.model}
        self._dim = dims.get(self.model)
        self._lock = Lock()
        self._index = {}

    def _request(self, texts):
        url = self.url
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        target = (url.path or "/") + ("?" + url.query if url.query else "")
        try:
            conn = cls(url.hostname, url.port, timeout=self.timeout_s)
            try:
                conn.set_debuglevel(0)
                body = json.dumps({"model": self.model, "input": texts}).encode()
                conn.request("POST", target, body, self._headers)
                with conn.getresponse() as response:
                    if not 200 <= response.status < 300:
                        raise RagProbeError(f"Embedding HTTP {response.status}")
                    data = json.loads(response.read())["data"]
            finally:
                conn.close()
            if not isinstance(data, list) or len(data) != len(texts):
                raise ValueError
            ordered = [None] * len(texts)
            for item in data:
                i = item["index"]
                if type(i) is not int or not 0 <= i < len(texts) or ordered[i] is not None:
                    raise ValueError
                ordered[i] = _vector(item["embedding"])
            return ordered
        except RagProbeError:
            raise
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError,
                OverflowError, RecursionError):
            raise RagProbeError("Embedding request failed or invalid response") from None

    def _encode(self, texts):
        keys = [hashlib.sha256(t.encode()).hexdigest() for t in texts]
        with self._lock:
            missing = {k: t for k, t in zip(keys, texts) if k not in self._cache}
            if not missing:
                return [self._cache[k] for k in keys]
        pending = {}
        dim = self._dim
        items = list(missing.items())
        for start in range(0, len(items), self.batch_size):
            batch = items[start:start + self.batch_size]
            vectors = self._request([t for _, t in batch])
            dim = dim or len(vectors[0])
            if any(len(v) != dim for v in vectors):
                raise RagProbeError("Inconsistent embedding dimensions")
            pending.update((key, v) for (key, _), v in zip(batch, vectors))
        with self._lock:
            if self._dim is not None and self._dim != dim:
                raise RagProbeError("Inconsistent embedding dimensions")
            if self.cache_path:
                _persist(self.cache_path, self.model, pending, dim)
            self._dim = dim
            self._cache.update(pending)
            return [self._cache[k] for k in keys]

    def index(self, chunks):
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ConfigError("Duplicate chunk_id")
        texts = ["\n".join([*c.heading_path, c.text]) if self.include_heading_path
                 else c.text for c in chunks]
        self._index = dict(zip(ids, map(_unit, self._encode(texts))))

    def search(self, query, top_k=5):
        if not self._index or top_k <= 0 or not query.strip():
            return []
        q = _unit(self._encode([query])[0])
        scores = ((cid, math.fsum(x*y for x, y in zip(q, vector)))
                  for cid, vector in self._index.items())
        return sorted(((cid, s) for cid, s in scores if s > 0),
                      key=lambda row: (-row[1], row[0]))[:top_k]
