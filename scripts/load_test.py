"""Send the eval questions to a running RAG service, to fill the dashboard with real traffic.

    python -m uvicorn service.app:create_app --factory --port 8000     (in another terminal)
    python scripts/load_test.py --url http://localhost:8000 --delay 1
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": e.code, "detail": e.read().decode()[:200]}
    except Exception as e:  # timeout or service down: report it and keep going
        return {"error": type(e).__name__, "detail": str(e)[:200]}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between requests")
    p.add_argument("--feedback", action="store_true",
                   help="also send simulated thumbs up/down (helpful if no flags)")
    p.add_argument("--start", type=int, default=1, help="question number to start from (resume a run)")
    args = p.parse_args()

    cases = json.loads((ROOT / "evals" / "dataset.json").read_text(encoding="utf-8"))
    flagged = 0
    for i, case in enumerate(cases, 1):
        if i < args.start:
            continue
        r = post(f"{args.url}/ask", {"question": case["question"]})
        flags = r.get("flags", ["error"] if "error" in r else [])
        flagged += bool(flags)
        print(f"[{i}/{len(cases)}] {r.get('latency_ms', '-'):>8} ms  "
              f"{','.join(flags) or 'ok':<20} {case['question'][:60]}")
        if args.feedback and "trace_id" in r:
            post(f"{args.url}/feedback", {"trace_id": r["trace_id"],
                                          "helpful": not flags and random.random() > 0.1})
        if args.delay:
            time.sleep(args.delay)
    print(f"\n{flagged}/{len(cases)} answers flagged. Dashboard: {args.url}/dashboard", file=sys.stderr)


if __name__ == "__main__":
    main()
