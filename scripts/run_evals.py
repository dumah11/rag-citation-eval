"""Run the question set against one or more models and save scored results.

    python scripts/run_evals.py --models mock groq/openai/gpt-oss-20b --delay 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.metrics import evaluate_case  # noqa: E402
from rag.answer import answer  # noqa: E402
from rag.corpus import DEFAULT_CORPUS, load_chunks  # noqa: E402
from rag.embed import DEFAULT_EMBED_MODEL, build_index  # noqa: E402
from rag.retrieve import BM25  # noqa: E402


def safe_name(model: str) -> str:
    return model.replace("/", "__").replace(":", "_")


def _with_rate_limit_retry(fn, max_waits: int = 20):
    """Free API tiers rate-limit hard; wait as long as the provider asks, then retry."""
    waited = 0.0
    for attempt in range(max_waits + 1):
        try:
            return fn(), waited
        except Exception as e:
            msg = str(e)
            if "RateLimit" not in type(e).__name__ + msg or attempt == max_waits:
                raise
            m = re.search(r"try again in ([\d.]+)s", msg)
            wait = float(m.group(1)) + 1 if m else 15.0
            print(f"  rate limited, waiting {wait:.0f}s...", file=sys.stderr)
            time.sleep(wait)
            waited += wait


def _mean(values):
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize(model: str, rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "model": model,
        "cases": len(rows),
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 4),
        "retrieval_recall": _mean(r["retrieval_recall"] for r in answerable),
        "citation_recall": _mean(r["citation_recall"] for r in answerable),
        "citation_precision": _mean(r["citation_precision"] for r in answerable),
        "citation_f1": _mean(r.get("citation_f1") for r in answerable),
        "invalid_citations": sum(len(r["invalid_citations"]) for r in rows),
        "citation_format_ok": round(sum(r.get("format_ok", True) for r in rows) / len(rows), 4),
        "false_refusals": sum(r["refused"] for r in answerable),
        "correct_refusals": sum(r["passed"] for r in unanswerable),
        "unanswerable": len(unanswerable),
        "errors": sum(r.get("error") is not None for r in rows),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 3),
        "total_cost_usd": round(sum(r.get("cost_usd", 0.0) for r in rows), 4),
    }


def run_model(model: str, cases: list[dict], index: BM25, k: int, delay: float) -> dict:
    rows = []
    for case in cases:
        if delay:
            time.sleep(delay)
        t0 = time.perf_counter()
        waited = 0.0
        try:
            res, waited = _with_rate_limit_retry(lambda: answer(case["question"], index, model, k=k))
            text, sections, cost, error = res.answer, res.retrieved_sections, res.cost_usd, None
        except Exception as e:  # keep going if one call fails
            text, sections, cost, error = "", [], 0.0, repr(e)
        latency = time.perf_counter() - t0 - waited
        rows.append({"id": case["id"], "category": case["category"], "answerable": case["answerable"],
                     "question": case["question"], "answer": text, "retrieved_sections": sections,
                     "latency_s": round(latency, 3), "cost_usd": round(cost, 6), "error": error,
                     **evaluate_case(case, text, sections, error)})
    return {"summary": summarize(model, rows), "cases": rows}


def _pct(v):
    return "–" if v is None else f"{v:.0%}"


def markdown_table(results: list[dict]) -> str:
    lines = ["| Model | Pass rate | Retrieval recall | Citation recall | Citation precision | "
             "Citation F1 | Invalid citations | Format OK | False refusals | Correct refusals | Errors | Latency (s) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        s = r["summary"]
        lines.append(
            f"| `{s['model']}` | {_pct(s['pass_rate'])} | {_pct(s['retrieval_recall'])} | "
            f"{_pct(s['citation_recall'])} | {_pct(s['citation_precision'])} | "
            f"{_pct(s.get('citation_f1'))} | {s['invalid_citations']} | "
            f"{_pct(s.get('citation_format_ok'))} | "
            f"{s['false_refusals']} | {s['correct_refusals']}/{s['unanswerable']} | {s['errors']} | "
            f"{s['avg_latency_s']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["mock"])
    p.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.json"))
    p.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    p.add_argument("--k", type=int, default=5, help="number of chunks retrieved per question")
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--delay", type=float, default=0.0, help="seconds between questions")
    p.add_argument("--retriever", default="bm25", choices=["bm25", "dense", "hybrid"])
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL,
                   help="LiteLLM embedding model for dense/hybrid retrieval")
    args = p.parse_args()

    cases = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    index = build_index(args.retriever, load_chunks(Path(args.corpus)), args.embed_model)
    suffix = "" if args.retriever == "bm25" else f"__{args.retriever}"  # bm25 keeps original names
    if args.k != 5:
        suffix += f"_k{args.k}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for model in args.models:
        print(f"Running {len(cases)} questions on {model} ({args.retriever} retrieval)...", file=sys.stderr)
        r = run_model(model, cases, index, args.k, args.delay)
        if args.retriever != "bm25":
            r["summary"]["model"] += f" + {args.retriever}"
        if args.k != 5:
            r["summary"]["model"] += f" (k={args.k})"
        (out / f"{safe_name(model)}{suffix}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
        results.append(r)
    table = markdown_table(results)
    (out / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
