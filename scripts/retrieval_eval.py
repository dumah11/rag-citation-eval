"""Compare retrievers on their own, without calling an LLM (fast and free).

    python scripts/retrieval_eval.py --retrievers bm25 dense hybrid --k 5

Recall@k: share of answerable questions whose gold section is in the top-k chunks.
MRR: mean of 1/rank of the first gold section (rewards putting it near the top).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.corpus import load_chunks  # noqa: E402
from rag.embed import DEFAULT_EMBED_MODEL, build_index  # noqa: E402


def evaluate(index, cases: list[dict], k: int) -> dict:
    hits, rr, misses = 0.0, 0.0, []
    for case in cases:
        gold = set(case["gold_sections"])
        sections = [c.section for c, _ in index.search(case["question"], k=k)]
        recall = len(gold & set(sections)) / len(gold)
        hits += recall
        rank = next((i for i, s in enumerate(sections, 1) if s in gold), None)
        rr += 1 / rank if rank else 0.0
        if recall < 1:
            misses.append({"id": case["id"], "gold": sorted(gold), "got": list(dict.fromkeys(sections))})
    n = len(cases)
    return {"recall": round(hits / n, 4), "mrr": round(rr / n, 4), "misses": misses}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--retrievers", nargs="+", default=["bm25", "dense", "hybrid"])
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p.add_argument("--k", nargs="+", type=int, default=[3, 5, 10])
    args = p.parse_args()

    cases = [c for c in json.loads((ROOT / "evals" / "dataset.json").read_text(encoding="utf-8"))
             if c["answerable"]]
    chunks = load_chunks()
    header = "| Retriever | " + " | ".join(f"Recall@{k}" for k in args.k) + f" | MRR@{max(args.k)} |"
    lines = [header, "|---|" + "---|" * (len(args.k) + 1)]
    detail = []
    for kind in args.retrievers:
        index = build_index(kind, chunks, args.embed_model)
        res = {k: evaluate(index, cases, k) for k in args.k}
        top = res[max(args.k)]
        lines.append(f"| {kind} | " + " | ".join(f"{res[k]['recall']:.0%}" for k in args.k)
                     + f" | {top['mrr']:.2f} |")
        k5 = res.get(5, top)
        detail.append(f"\n{kind} misses at k={5 if 5 in res else max(args.k)}:")
        detail += [f"  {m['id']}: gold {m['gold']}, got {m['got']}" for m in k5["misses"]] or ["  none"]
    print("\n".join(lines))
    print("\n".join(detail))


if __name__ == "__main__":
    main()
