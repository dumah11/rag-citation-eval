"""Request tracing and live quality checks for the RAG service.

Every /ask request is stored as a trace in SQLite: timings, tokens, cost, what was retrieved
and cited, and the result of live checks. There are no gold answers in production, so the live
checks are the parts of the offline eval that don't need them:

  - invalid_citation : the answer cites a section that was not in the retrieved sources
                       (the "looks right but made up" failure the offline eval exists to catch)
  - uncited_answer   : an answer that isn't a refusal but cites nothing
  - bad_format       : citations not in the requested [s.N] format
  - low_retrieval    : retrieval's best match is weak, so the answer is likely unsupported
  - error            : the model call failed
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.metrics import bracketed_sections, cited_sections, is_refusal  # noqa: E402

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY, ts REAL, model TEXT, retriever TEXT, question TEXT, answer TEXT,
    retrieved TEXT, cited TEXT, flags TEXT, error TEXT, refused INTEGER,
    retrieval_ms REAL, llm_ms REAL, total_ms REAL,
    prompt_tokens INTEGER, completion_tokens INTEGER, cost_usd REAL,
    top_score REAL, feedback INTEGER, rate_limit_wait_ms REAL DEFAULT 0
)"""


def live_checks(answer: str, retrieved_sections: list[str], top_score: float | None,
                error: str | None, low_score: float | None) -> tuple[list[str], list[str], bool]:
    """Return (flags, cited_sections, refused) for one answer."""
    if error:
        return ["error"], [], False
    cited = cited_sections(answer)
    refused = is_refusal(answer)
    flags = []
    if set(cited) - {s.upper() for s in retrieved_sections}:
        flags.append("invalid_citation")
    if not refused and not cited:
        flags.append("uncited_answer")
    if cited and not bracketed_sections(answer):
        flags.append("bad_format")
    if low_score is not None and not refused and (top_score is None or top_score < low_score):
        flags.append("low_retrieval")
    return flags, cited, refused


class TraceStore:
    def __init__(self, path: str | Path):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute(SCHEMA)
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(traces)")}
        if "rate_limit_wait_ms" not in cols:  # databases created before this column existed
            self.db.execute("ALTER TABLE traces ADD COLUMN rate_limit_wait_ms REAL DEFAULT 0")
        self.db.commit()

    def add(self, **t) -> str:
        t.setdefault("id", uuid.uuid4().hex[:12])
        t.setdefault("ts", time.time())
        for key in ("retrieved", "cited", "flags"):
            t[key] = json.dumps(t.get(key, []))
        t["refused"] = int(bool(t.get("refused")))
        cols = ", ".join(t)
        with self.lock:
            self.db.execute(f"INSERT INTO traces ({cols}) VALUES ({', '.join('?' * len(t))})",
                            list(t.values()))
            self.db.commit()
        return t["id"]

    def feedback(self, trace_id: str, helpful: bool) -> bool:
        with self.lock:
            cur = self.db.execute("UPDATE traces SET feedback = ? WHERE id = ?",
                                  (1 if helpful else 0, trace_id))
            self.db.commit()
        return cur.rowcount == 1

    def recent(self, limit: int = 50) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for key in ("retrieved", "cited", "flags"):
                d[key] = json.loads(d[key] or "[]")
            out.append(d)
        return out

    def stats(self, window: int = 1000, model: str | None = None) -> dict:
        rows = self.recent(window)
        if model:
            rows = [r for r in rows if r["model"] == model]
        n = len(rows)
        if not n:
            return {"requests": 0}
        ok = [r for r in rows if not r["error"]]
        # model latency excludes time spent waiting out provider rate limits
        lat = sorted(r["total_ms"] - (r.get("rate_limit_wait_ms") or 0) for r in ok) or [0.0]

        def pct(p: float) -> float:
            return round(lat[min(len(lat) - 1, int(p * len(lat)))], 1)

        flag_counts: dict[str, int] = {}
        for r in rows:
            for f in r["flags"]:
                flag_counts[f] = flag_counts.get(f, 0) + 1
        rated = [r["feedback"] for r in rows if r["feedback"] is not None]
        return {
            "requests": n,
            "errors": n - len(ok),
            "latency_ms_p50": pct(0.5),
            "latency_ms_p95": pct(0.95),
            "latency_ms_mean": round(statistics.mean(lat), 1),
            "retrieval_ms_mean": round(statistics.mean(r["retrieval_ms"] or 0 for r in rows), 1),
            "refusal_rate": round(sum(r["refused"] for r in ok) / max(len(ok), 1), 3),
            "flagged_rate": round(sum(bool(r["flags"]) for r in rows) / n, 3),
            "flags": flag_counts,
            "tokens": sum((r["prompt_tokens"] or 0) + (r["completion_tokens"] or 0) for r in rows),
            "cost_usd": round(sum(r["cost_usd"] or 0 for r in rows), 6),
            "feedback_helpful_rate": round(sum(rated) / len(rated), 3) if rated else None,
            "rate_limit_wait_s": round(sum(r.get("rate_limit_wait_ms") or 0 for r in rows) / 1000, 1),
            "by_model": {m: sum(r["model"] == m for r in rows) for m in {r["model"] for r in rows}},
        }

    def prometheus(self) -> str:
        """Prometheus text format, so a standard Prometheus/Grafana setup can scrape /metrics."""
        s = self.stats()
        lines = ["# HELP rag_requests_total Requests answered by the RAG service.",
                 "# TYPE rag_requests_total counter",
                 f"rag_requests_total {s.get('requests', 0)}",
                 "# TYPE rag_errors_total counter",
                 f"rag_errors_total {s.get('errors', 0)}",
                 "# TYPE rag_latency_ms gauge"]
        for q in ("p50", "p95", "mean"):
            lines.append(f'rag_latency_ms{{quantile="{q}"}} {s.get(f"latency_ms_{q}", 0)}')
        lines += ["# TYPE rag_flags_total counter"]
        lines += [f'rag_flags_total{{flag="{f}"}} {c}' for f, c in sorted(s.get("flags", {}).items())]
        lines += ["# TYPE rag_refusal_rate gauge", f"rag_refusal_rate {s.get('refusal_rate', 0)}",
                  "# TYPE rag_cost_usd_total counter", f"rag_cost_usd_total {s.get('cost_usd', 0)}",
                  "# TYPE rag_tokens_total counter", f"rag_tokens_total {s.get('tokens', 0)}"]
        return "\n".join(lines) + "\n"
