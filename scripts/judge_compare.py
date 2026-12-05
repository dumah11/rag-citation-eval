"""Compare this project's citation metrics with LLM-judged faithfulness from DeepEval and RAGAS.

For each saved answer, the exact sources the bot saw are rebuilt (BM25 retrieval is
deterministic), then DeepEval's FaithfulnessMetric and RAGAS's Faithfulness score how well the
answer is supported by them. The interesting output is where the three methods DISAGREE.

    pip install -r requirements-judge.txt
    set GROQ_API_KEY=...
    python scripts/judge_compare.py results/ollama_chat__llama3.2.json --delay 2

Scores are cached in results/judged/ so a run interrupted by rate limits can be resumed.
Refusals and errored runs are skipped: faithfulness is not meaningful for "I can't answer".
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from rag.corpus import load_chunks  # noqa: E402
from rag.retrieve import BM25  # noqa: E402

# Judge models are given as "<provider>/<model>". Both providers offer an OpenAI-compatible API,
# which RAGAS uses; DeepEval goes through LiteLLM.
PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY"},
}


def split_judge(judge: str) -> tuple[str, str]:
    """'gemini/gemini-4-hydrogen' -> ('gemini', 'gemini-4-hydrogen'); bare names default to Groq."""
    provider, _, model = judge.partition("/")
    if provider in PROVIDERS:
        return provider, model
    return "groq", judge
FAITHFUL = 0.7  # a judge score at or above this counts as "supported"


def contexts_for(question: str, index: BM25, k: int) -> list[str]:
    return [chunk.source_line for chunk, _ in index.search(question, k=k)]


class DailyLimitReached(RuntimeError):
    pass


def _retry(fn, max_waits: int = 60):
    """Wait out per-minute rate limits (Groq free tier); stop at once on a daily limit."""
    for attempt in range(max_waits + 1):
        try:
            return fn()
        except Exception as e:
            msg = f"{type(e).__name__} {e}"
            if re.search(r"per day|\bTPD\b|\bRPD\b|PerDay|per_day", msg):
                raise DailyLimitReached(
                    "Groq's DAILY limit for this judge model is used up. Progress is saved; "
                    "re-run tomorrow, or pass --judge with another model.") from e
            if not re.search(r"rate.?limit|429|RESOURCE_EXHAUSTED", msg, re.I) or attempt == max_waits:
                raise
            m = re.search(r"try again in ([\d.]+)s|retry in ([\d.]+)s|\"retryDelay\": ?\"(\d+)s", msg)
            wait = float(next(g for g in m.groups() if g)) + 1 if m else 15.0
            print(f"  rate limited, waiting {wait:.0f}s...", file=sys.stderr)
            time.sleep(wait)


class DeepEvalJudge:
    name = "deepeval"
    strict = False   # default DeepEval: only claims the sources CONTRADICT count against the answer

    def __init__(self, judge_model: str):
        import litellm
        from deepeval.metrics import FaithfulnessMetric
        from deepeval.models import LiteLLMModel
        litellm.suppress_debug_info = True   # rate-limit retries otherwise print a help banner each time
        provider, model = split_judge(judge_model)
        litellm.drop_params = True   # some models (e.g. newer Gemini) reject settings like temperature
        kwargs = {"temperature": 0} if provider == "groq" else {}
        self.model = LiteLLMModel(model=f"{provider}/{model}", **kwargs)
        self.Metric = FaithfulnessMetric

    def score(self, question: str, answer: str, contexts: list[str]) -> tuple[float, str]:
        from deepeval.test_case import LLMTestCase
        case = LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)
        for attempt in range(3):   # smaller judges occasionally return malformed JSON; just ask again
            metric = self.Metric(model=self.model, async_mode=False, include_reason=True,
                                 penalize_ambiguous_claims=self.strict)
            try:
                metric.measure(case)
                return float(metric.score), metric.reason or ""
            except Exception as e:
                if "invalid JSON" not in str(e) or attempt == 2:
                    raise


class StrictDeepEvalJudge(DeepEvalJudge):
    """DeepEval with penalize_ambiguous_claims=True: claims the sources don't mention also count."""
    name = "deepeval_strict"
    strict = True


class RagasJudge:
    name = "ragas"

    def __init__(self, judge_model: str):
        import instructor
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
        # One event loop for the whole run: the async client is tied to the loop it first runs on,
        # so creating a fresh loop per call (asyncio.run) fails with "Event loop is closed".
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        provider, model = split_judge(judge_model)
        cfg = PROVIDERS[provider]
        client = AsyncOpenAI(base_url=cfg["base_url"], api_key=os.environ[cfg["key_env"]], max_retries=0)
        llm = llm_factory(model, provider="openai", client=client, mode=instructor.Mode.MD_JSON)
        self.metric = Faithfulness(llm=llm)

    def score(self, question: str, answer: str, contexts: list[str]) -> tuple[float, str]:
        result = self.loop.run_until_complete(
            self.metric.ascore(user_input=question, response=answer, retrieved_contexts=contexts))
        return float(result.value), getattr(result, "reason", "") or ""


def summarize(rows: list[dict], judges: list[str]) -> dict:
    out = {"judged_answers": len(rows)}
    for j in judges:
        scores = [r[j]["score"] for r in rows if r.get(j, {}).get("score") is not None]
        out[f"{j}_mean_faithfulness"] = round(sum(scores) / len(scores), 3) if scores else None
        both = [r for r in rows if r.get(j, {}).get("score") is not None]
        agree = sum((r[j]["score"] >= FAITHFUL) == r["citation_pass"] for r in both)
        out[f"{j}_agreement_with_citation_eval"] = round(agree / len(both), 3) if both else None
    for i, a in enumerate(judges):
        for b in judges[i + 1:]:
            both = [r for r in rows if r.get(a, {}).get("score") is not None and r.get(b, {}).get("score") is not None]
            agree = sum((r[a]["score"] >= FAITHFUL) == (r[b]["score"] >= FAITHFUL) for r in both)
            out[f"{a}_vs_{b}_agreement"] = round(agree / len(both), 3) if both else None
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", help="saved result files from run_evals.py")
    p.add_argument("--judge", default="groq/openai/gpt-oss-20b",
                   help='judge model as "<provider>/<model>", e.g. gemini/gemini-4-hydrogen or groq/openai/gpt-oss-20b')
    p.add_argument("--sample", type=int, default=0,
                   help="judge every failed answer plus up to N passed ones (0 = judge all)")
    p.add_argument("--frameworks", nargs="+", default=["deepeval", "ragas"], choices=["deepeval", "deepeval_strict", "ragas"])
    p.add_argument("--k", type=int, default=5, help="must match the k used when the answers were made")
    p.add_argument("--delay", type=float, default=0.0, help="seconds between judged answers")
    p.add_argument("--dry-run", action="store_true", help="rebuild contexts only, call no judge")
    args = p.parse_args()

    dataset = {c["id"]: c for c in json.loads((ROOT / "evals" / "dataset.json").read_text(encoding="utf-8"))}
    index = BM25(load_chunks())
    judge_classes = {"deepeval": DeepEvalJudge, "deepeval_strict": StrictDeepEvalJudge, "ragas": RagasJudge}
    judges = [] if args.dry_run else [judge_classes[f](args.judge) for f in args.frameworks]

    out_dir = ROOT / "results" / "judged"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.results:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = data["summary"]["model"]
        judge_tag = args.judge.replace("/", "_")
        cache_path = out_dir / f"{Path(path).stem}__judge_{judge_tag}.json"   # one cache per judge model
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {"rows": {}}

        todo = [c for c in data["cases"] if not c["refused"] and not c.get("error") and c["answer"].strip()]
        if args.sample:   # failures are where judges and citation checks are most likely to disagree
            todo = [c for c in todo if not c["passed"]] + [c for c in todo if c["passed"]][:args.sample]
        print(f"{model}: judging {len(todo)} answers (skipping refusals/errors)", file=sys.stderr)
        for case in todo:
            row = cache["rows"].setdefault(case["id"], {
                "id": case["id"], "question": case["question"], "answer": case["answer"],
                "answerable": dataset[case["id"]]["answerable"], "citation_pass": case["passed"],
                "cited_sections": case["cited_sections"]})
            row["citation_pass"] = case["passed"]   # keep in sync with the latest re-score
            contexts = contexts_for(case["question"], index, args.k)
            for judge in judges:
                if row.get(judge.name, {}).get("score") is not None:
                    continue   # already judged in an earlier run
                if args.delay:
                    time.sleep(args.delay)
                try:
                    score, reason = _retry(lambda: judge.score(case["question"], case["answer"], contexts))
                    row[judge.name] = {"score": round(score, 3), "reason": reason[:400]}
                except DailyLimitReached as e:   # noqa: F841
                    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
                    sys.exit(f"\nStopped: {e}")
                except Exception as e:
                    row[judge.name] = {"score": None, "error": repr(e)[:800]}
                    print(f"  {case['id']} {judge.name} failed: {repr(e)[:160]}", file=sys.stderr)
                cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
            if args.dry_run:
                print(f"  {case['id']}: {len(contexts)} contexts rebuilt", file=sys.stderr)

        rows = list(cache["rows"].values())
        names = [j.name for j in judges] or args.frameworks
        cache["model"] = model
        cache["judge"] = args.judge
        cache["summary"] = summarize(rows, names)
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

        print(f"\n## {model} (judge: {args.judge})")
        print("| Question | Citation eval | " + " | ".join(names) + " |")
        print("|---|---|" + "---|" * len(names))
        for r in rows:
            cells = []
            for n in names:
                s = r.get(n, {}).get("score")
                cells.append("–" if s is None else f"{s:.2f}")
            flag = " ⚠" if any(r.get(n, {}).get("score") is not None and
                              (r[n]["score"] >= FAITHFUL) != r["citation_pass"] for n in names) else ""
            print(f"| `{r['id']}`{flag} | {'pass' if r['citation_pass'] else 'FAIL'} | " + " | ".join(cells) + " |")
        print("\n" + json.dumps(cache["summary"], indent=2))


if __name__ == "__main__":
    main()
