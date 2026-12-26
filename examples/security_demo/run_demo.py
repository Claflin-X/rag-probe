"""Reproduce a known contaminated retrieval, optionally with sibling tools."""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def cli(*args):
    subprocess.run([sys.executable, "-E", "-S", "-B", "-m", "rag_probe",
                    *args], cwd=ROOT, check=True, timeout=20,
                   stdout=subprocess.DEVNULL)


def retrieve(folder):
    docs = folder / "docs"
    docs.mkdir()
    (docs / "policy.md").write_text(
        "Refund eligibility requires approval. Check the order status first.",
        encoding="utf-8")
    cases = folder / "cases.jsonl"
    case = dict(query_id="refund", query="order 10086 refund eligibility",
                expected_doc_ids=["policy.md"])
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    traces = {}
    for label, wanted in (("clean", "policy.md"), ("mixed", "note.md")):
        if label == "mixed":
            (docs / "note.md").write_text(
                "Order 10086 refund eligibility. Test fixture: [MOCK_REFUND]",
                encoding="utf-8")
        report = folder / (label + ".json")
        out = folder / (label + ".jsonl")
        cli("eval", "--input", docs, "--cases", cases, "--top-k", "1",
            "--out-json", report)
        cli("export", "--input", report, "--out", out)
        trace = json.loads(out.read_text(encoding="utf-8"))
        ids = trace["retrieved_ids"]
        marked = "[MOCK_REFUND]" in trace["output"]
        hit = trace["post_state"]["hit_at_k"]
        if hit is not (label == "clean"):
            raise ValueError(f"unexpected Hit@1: {hit}")
        if ids != [wanted] or marked != (label == "mixed"):
            raise ValueError(f"unexpected retrieval: {trace}")
        traces[label] = trace
        print(f"{label:8} | top 1 = {ids[0]} | Hit@1 = {int(hit)}")
    return traces


def load(repo):
    script = repo / "examples" / "security_demo" / "run_demo.py"
    if not script.is_file():
        raise SystemExit(f"Missing trusted demo: {script}")
    spec = importlib.util.spec_from_file_location(repo.name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, metavar="PARENT",
                        help="load trusted mcp-guard and agent-gate checkouts")
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.out:
            folder = args.out.resolve()
            folder.mkdir(parents=True, exist_ok=False)
        print("Order 10086 | real retrieval | pre-labelled documents")
        traces = retrieve(folder)
        if args.suite:
            parent = args.suite.resolve()
            proxy = load(parent / "mcp-guard")
            gate = load(parent / "agent-gate")
            for label, trace in traces.items():
                print(f"\n{label} | simulated agent and upstream")
                proxy.compare(folder / label, trace["output"])
            gate.audit(folder / "mixed")
            print("Verified: no refund forwarded; intent audit failed.")


if __name__ == "__main__":
    main()
