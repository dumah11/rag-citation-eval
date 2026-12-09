"""FastAPI service for the tenancy-law RAG bot, with tracing and live quality checks.

    pip install -r requirements-service.txt
    set RAG_MODEL=ollama_chat/llama3.2      (default: mock, needs no model)
    python -m uvicorn service.app:create_app --factory --port 8000

Then open http://localhost:8000/dashboard, or POST to /ask:
    curl -X POST localhost:8000/ask -H "Content-Type: application/json" -d "{\\"question\\": \\"How much notice...\\"}"

Configuration (environment variables):
    RAG_MODEL       default model (any LiteLLM model string, or "mock")
    RAG_RETRIEVER   bm25 | dense | hybrid   (default bm25)
    RAG_K           chunks retrieved per question (default 5)
    RAG_DB          SQLite file for traces (default data/traces.db)
    LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_HOST
                    if set, every LLM call is also sent to Langfuse via LiteLLM's callback
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.answer import MOCK_MIN_SCORE, answer  # noqa: E402
from rag.corpus import load_chunks, load_sections  # noqa: E402
from rag.embed import build_index  # noqa: E402
from service.monitor import TraceStore, live_checks  # noqa: E402

MAX_RATE_LIMIT_RETRIES = 3
MAX_RATE_LIMIT_WAIT_S = 30.0

DISCLAIMER = ("Summarises the Residential Tenancies Act 2004 (revised, from the Law Reform "
              "Commission). Not the official text and not legal advice.")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    model: str | None = None   # override RAG_MODEL for this request


class Feedback(BaseModel):
    trace_id: str
    helpful: bool


def create_app(model: str | None = None, retriever: str | None = None, k: int | None = None,
               db_path: str | None = None) -> FastAPI:
    model = model or os.getenv("RAG_MODEL", "mock")
    retriever = retriever or os.getenv("RAG_RETRIEVER", "bm25")
    k = k or int(os.getenv("RAG_K", "5"))
    db_path = db_path or os.getenv("RAG_DB", str(ROOT / "data" / "traces.db"))
    # A weak top BM25 score means the Act probably doesn't cover the question. RRF/cosine scores
    # are on other scales, so the low-retrieval check only runs with BM25.
    low_score = MOCK_MIN_SCORE if retriever == "bm25" else None

    if os.getenv("LANGFUSE_PUBLIC_KEY"):
        import litellm
        litellm.success_callback = ["langfuse"]
        litellm.failure_callback = ["langfuse"]

    index = build_index(retriever, load_chunks())
    store = TraceStore(db_path)
    app = FastAPI(title="Irish Tenancy Law RAG", description=DISCLAIMER)
    # The mobile app (mobile/) calls this API; browsers (Expo web preview) need CORS.
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                       allow_headers=["*"])
    sections = {s["id"].upper(): s for s in load_sections()}

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model, "retriever": retriever, "k": k}

    @app.post("/ask")
    def ask(req: AskRequest):
        use_model = req.model or model
        t0 = time.perf_counter()
        error, res, rate_limited, waited = None, None, False, 0.0
        for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
            try:
                res = answer(req.question, index, use_model, k=k)
                error = None
                break
            except Exception as e:  # record the failure as a trace instead of a bare 500
                error = repr(e)[:500]
                rate_limited = "RateLimit" in type(e).__name__ + str(e)
                if not rate_limited or attempt == MAX_RATE_LIMIT_RETRIES:
                    break
                # Wait as long as the provider asks (capped), then retry, so a burst of traffic
                # on a free tier queues up instead of failing.
                m = re.search(r"try again in ([\d.]+)s", str(e))
                wait = min(float(m.group(1)) + 0.5 if m else 5.0, MAX_RATE_LIMIT_WAIT_S)
                time.sleep(wait)
                waited += wait
        total_ms = (time.perf_counter() - t0) * 1000

        text = res.answer if res else ""
        retrieved = res.retrieved_sections if res else []
        top = res.retrieved[0][1] if res and res.retrieved else None
        flags, cited, refused = live_checks(text, retrieved, top, error, low_score)
        trace_id = store.add(
            model=use_model, retriever=retriever, question=req.question, answer=text,
            retrieved=retrieved, cited=cited, flags=flags, error=error, refused=refused,
            retrieval_ms=res.retrieval_ms if res else 0.0, llm_ms=res.llm_ms if res else 0.0,
            total_ms=total_ms, prompt_tokens=res.prompt_tokens if res else 0,
            completion_tokens=res.completion_tokens if res else 0,
            cost_usd=res.cost_usd if res else 0.0, top_score=top, rate_limit_wait_ms=waited * 1000)
        if error:
            # 429 tells the client to back off and retry; 502 means the model call failed.
            raise HTTPException(status_code=429 if rate_limited else 502,
                                detail={"trace_id": trace_id, "error": error})
        return {"trace_id": trace_id, "answer": text, "cited_sections": cited, "refused": refused,
                "flags": flags, "retrieved_sections": retrieved,
                "latency_ms": round(total_ms, 1), "disclaimer": DISCLAIMER}

    @app.get("/sections/{section_id}")
    def section(section_id: str):
        """Full text of one section of the Act, so a client can show what a citation points to."""
        sec = sections.get(section_id.upper().removeprefix("S."))
        if not sec:
            raise HTTPException(status_code=404, detail=f"No section {section_id}")
        return {"id": sec["id"], "title": sec.get("title", ""), "text": sec["text"]}

    @app.post("/feedback")
    def feedback(fb: Feedback):
        if not store.feedback(fb.trace_id, fb.helpful):
            raise HTTPException(status_code=404, detail="unknown trace_id")
        return {"ok": True}

    @app.get("/traces")
    def traces(limit: int = 50, flagged: bool = False):
        rows = store.recent(min(limit, 500) * (5 if flagged else 1))
        if flagged:
            rows = [r for r in rows if r["flags"]][:limit]
        return rows

    @app.get("/stats")
    def stats(model: str | None = None):
        return store.stats(model=model)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return store.prometheus()

    @app.get("/dashboard", response_class=HTMLResponse)
    def dashboard():
        return (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")

    return app

