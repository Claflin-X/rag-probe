"""Export ranked retrieval evidence as agent-gate JSONL."""
import json
import os
from pathlib import Path
import tempfile

from .diff import METRICS, parse_report, read_report
from .models import ConfigError


def export_eval_to_traces(eval_report: dict, *, id_field: str = "doc") -> list[dict]:
    if id_field not in ("doc", "chunk"):
        raise ConfigError("id_field must be doc or chunk")
    k, totals, queries = parse_report(eval_report)
    chunks = eval_report.get("chunks", [])
    if not isinstance(chunks, list):
        raise ConfigError("Expected chunks list")
    texts = {}
    for chunk in chunks:
        if (not isinstance(chunk, dict) or not isinstance(chunk.get("chunk_id"), str)
                or chunk["chunk_id"] in texts or not isinstance(chunk.get("text"), str)):
            raise ConfigError("Invalid or duplicate chunk")
        texts[chunk["chunk_id"]] = chunk["text"]

    traces = []
    for qid, query in queries.items():
        hits = query["hits"]
        ids = [h[id_field + "_id"] for h in hits]
        if id_field == "doc":
            ids = list(dict.fromkeys(ids))
        if any(h["chunk_id"] not in texts for h in hits):
            raise ConfigError("Missing retrieved chunk text")
        metrics = {name: query[name] for name in METRICS}
        traces.append(dict(
            case_id=qid, retrieved_ids=ids, tool_calls=[],
            output="\n".join(texts[h["chunk_id"]] for h in hits),
            metrics=dict(metrics, top_k=k, hit_count=len(hits)),
            post_state=dict(metrics, lint_error_count=totals["lint_error_count"],
                            lint_warn_count=totals["lint_warn_count"],
                            matched_count=len(query["matched_targets"]),
                            missed_count=len(query["missed_targets"]))))
    return traces


def export_eval_file(input_path, out_path, *, id_field: str = "doc") -> int:
    traces = export_eval_to_traces(read_report(input_path), id_field=id_field)
    path = Path(out_path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8",
                                         delete=False) as stream:
            tmp = Path(stream.name)
            for trace in traces:
                print(json.dumps(trace, ensure_ascii=False, allow_nan=False), file=stream)
        os.replace(tmp, path)
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    return len(traces)
