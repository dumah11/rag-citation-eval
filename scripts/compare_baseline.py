"""Compare a run against a saved baseline; exit 1 on regression (used in CI).

A regression is: a previously-passing question now failing, the pass rate dropping, or
more invalid (hallucinated) citations than before.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def compare(base: dict, new: dict) -> tuple[str, bool]:
    bs, ns = base["summary"], new["summary"]
    before = {c["id"]: c for c in base["cases"]}
    newly_failing = [c for c in new["cases"] if before.get(c["id"], {}).get("passed") and not c["passed"]]
    regression = (bool(newly_failing) or ns["pass_rate"] < bs["pass_rate"]
                  or ns["invalid_citations"] > bs["invalid_citations"])
    lines = [f"## {'❌ RAG eval regression' if regression else '✅ No RAG eval regression'} — `{ns['model']}`",
             "", "| Metric | Baseline | This run |", "|---|---|---|"]
    for key in ["pass_rate", "retrieval_recall", "citation_recall", "citation_precision", "citation_f1",
                "invalid_citations", "false_refusals", "correct_refusals"]:
        lines.append(f"| {key.replace('_', ' ')} | {bs.get(key)} | {ns.get(key)} |")
    if newly_failing:
        lines += ["", "**Newly failing questions**", ""]
        lines += [f"- `{c['id']}`: cited {c['cited_sections']}, answer: _{c['answer'][:120]}_"
                  for c in newly_failing]
    return "\n".join(lines) + "\n", regression


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("baseline")
    p.add_argument("current")
    p.add_argument("--report", default="eval_report.md")
    a = p.parse_args()
    report, regression = compare(json.loads(Path(a.baseline).read_text(encoding="utf-8")),
                                 json.loads(Path(a.current).read_text(encoding="utf-8")))
    Path(a.report).write_text(report, encoding="utf-8")
    print(report)
    sys.exit(1 if regression else 0)


if __name__ == "__main__":
    main()
