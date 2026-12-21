"""Validation and comparison of v0.1 eval JSON reports."""
import math
from pathlib import Path

from .config import strict_json
from .models import ConfigError

SUMMARY = ("hit_rate_at_k", "mean_recall_at_k", "mrr_at_k")
METRICS = ("hit_at_k", "recall_at_k", "mrr_at_k")
TARGETS = ("matched_targets", "missed_targets")


def read_report(path):
    try:
        return strict_json(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, OSError, RecursionError) as exc:
        raise ConfigError("Cannot read eval report") from exc


def _require(condition, field):
    if not condition:
        raise ConfigError(f"Invalid eval report field: {field}")


def _identifier(value):
    return isinstance(value, str) and bool(value.strip())


def _metric(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _query(row, k):
    _require(isinstance(row, dict) and _identifier(row.get("query_id"))
             and _identifier(row.get("query")), "query_id/query")
    _require(type(row.get("hit_at_k")) is bool and _metric(row.get("recall_at_k"))
             and _metric(row.get("mrr_at_k")), "query metrics")
    result = {name: row[name] for name in ("query_id", "query", *METRICS)}
    for name in TARGETS:
        values = row.get(name)
        _require(isinstance(values, list) and all(map(_identifier, values))
                 and len(set(values)) == len(values), name)
        result[name] = values.copy()
    hits = row.get("hits")
    _require(isinstance(hits, list) and len(hits) <= k, "hits")
    ordered = []
    for hit in hits:
        _require(isinstance(hit, dict) and _identifier(hit.get("chunk_id"))
                 and _identifier(hit.get("doc_id")) and type(hit.get("rank")) is int
                 and type(hit.get("matched")) is bool
                 and type(hit.get("score")) in (int, float)
                 and -math.inf < hit["score"] < math.inf, "hit")
        ordered.append({key: hit[key] for key in ("rank", "chunk_id", "doc_id", "score", "matched")})
    ordered.sort(key=lambda h: h["rank"])
    _require(all(hit["rank"] == i for i, hit in enumerate(ordered, 1)), "rank")
    result["hits"] = ordered
    return result


def parse_report(report):
    ev = report.get("eval") if isinstance(report, dict) else None
    _require(isinstance(ev, dict), "eval")
    k = ev.get("k")
    _require(type(k) is int and k > 0, "k")
    rows = ev.get("results")
    _require(isinstance(rows, list) and type(ev.get("total_queries")) is int
             and ev["total_queries"] == len(rows), "results/total_queries")
    _require(all(_metric(ev.get(name)) for name in SUMMARY), "summary metrics")
    queries = {}
    for row in rows:
        item = _query(row, k)
        qid = item["query_id"]
        _require(qid not in queries, "duplicate query_id")
        queries[qid] = item

    # CLI diagnose computes percentiles across all chunks, including multi-file inputs.
    stats = report.get("stats", {})
    _require(isinstance(stats, dict), "stats")
    counts = stats.get("issue_counts", {})
    _require(isinstance(counts, dict) and isinstance(counts.get("severity", {}), dict), "issue_counts")
    severity = counts.get("severity", {})
    totals = {name: stats.get(name, 0) for name in ("chunk_count", "char_p50", "char_p90", "token_total")}
    totals.update(lint_error_count=severity.get("error", 0), lint_warn_count=severity.get("warn", 0))
    _require(all(type(v) is int and v >= 0 for v in totals.values()), "stats counts")
    totals.update({name: ev[name] for name in SUMMARY})
    return k, totals, queries


def _classify(delta):
    for name in METRICS:
        if abs(delta[name]) > 1e-12:
            return "improved" if delta[name] > 0 else "regressed"
    return "unchanged"


def compare_eval_reports(base_report: dict, cand_report: dict):
    bk, base, left = parse_report(base_report)
    ck, cand, right = parse_report(cand_report)
    result = dict(base_k=bk, cand_k=ck, k_mismatch=bk != ck, base=base, cand=cand,
                  delta={name: cand[name] - base[name] for name in base},
                  improved=[], regressed=[], unchanged=[], only_in_base=[], only_in_cand=[])
    for qid in sorted(left.keys() | right.keys()):
        a, b = left.get(qid), right.get(qid)
        delta = {name: b[name] - a[name] for name in METRICS} if a and b else None
        group = "only_in_cand" if not a else "only_in_base" if not b else _classify(delta)
        detail = dict(query_id=qid, base=a, cand=b, delta=delta)
        for name in TARGETS:
            old, new = set((a or {}).get(name, [])), set((b or {}).get(name, []))
            detail["added_" + name] = sorted(new - old)
            detail["lost_" + name] = sorted(old - new)
        result[group].append(detail)
    return result


def compare_eval_files(base_path, cand_path):
    return compare_eval_reports(read_report(base_path), read_report(cand_path))
