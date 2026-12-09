import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from service.app import create_app  # noqa: E402
from service.monitor import live_checks  # noqa: E402


def _client(tmp_path):
    return TestClient(create_app(model="mock", retriever="bm25", k=5, db_path=str(tmp_path / "t.db")))


def test_ask_returns_answer_and_records_trace(tmp_path):
    c = _client(tmp_path)
    r = c.post("/ask", json={"question": "How much notice does a landlord have to give to end a "
                                         "tenancy that has lasted less than 6 months?"})
    assert r.status_code == 200
    body = r.json()
    assert body["trace_id"] and body["answer"] and "disclaimer" in body
    traces = c.get("/traces").json()
    assert traces[0]["id"] == body["trace_id"] and traces[0]["question"].startswith("How much notice")
    assert c.get("/stats").json()["requests"] == 1


def test_out_of_scope_question_is_refused_not_flagged(tmp_path):
    c = _client(tmp_path)
    body = c.post("/ask", json={"question": "Can I keep a pet hamster in my flat?"}).json()
    assert body["refused"] and body["flags"] == []


def test_feedback_and_unknown_trace(tmp_path):
    c = _client(tmp_path)
    tid = c.post("/ask", json={"question": "What's the most a landlord can ask for as a deposit?"}).json()["trace_id"]
    assert c.post("/feedback", json={"trace_id": tid, "helpful": True}).status_code == 200
    assert c.post("/feedback", json={"trace_id": "nope", "helpful": True}).status_code == 404
    assert c.get("/stats").json()["feedback_helpful_rate"] == 1.0


def test_metrics_endpoint_is_prometheus_text(tmp_path):
    c = _client(tmp_path)
    c.post("/ask", json={"question": "What does a notice of termination need to include?"})
    text = c.get("/metrics").text
    assert "rag_requests_total 1" in text and 'rag_latency_ms{quantile="p95"}' in text


def test_model_failure_is_traced_as_error(tmp_path):
    c = _client(tmp_path)
    r = c.post("/ask", json={"question": "How much notice do I need to give?", "model": "nonexistent/model-x"})
    assert r.status_code == 502
    t = c.get("/traces").json()[0]
    assert t["flags"] == ["error"] and t["error"]
    assert c.get("/stats").json()["errors"] == 1


def test_live_checks_catch_made_up_citation():
    flags, cited, refused = live_checks("The deposit is one month's rent [s.12].", ["19B", "16"], 9.0, None, 7.0)
    assert "invalid_citation" in flags and cited == ["12"] and not refused


def test_live_checks_catch_uncited_answer_and_bad_format():
    assert "uncited_answer" in live_checks("You need 28 days' notice.", ["62"], 9.0, None, 7.0)[0]
    assert "bad_format" in live_checks("Under section 62 you need 28 days.", ["62"], 9.0, None, 7.0)[0]


def test_live_checks_clean_answer_and_refusal():
    assert live_checks("Landlords must give 90 days' notice [s.66(1)].", ["66"], 12.0, None, 7.0)[0] == []
    flags, _, refused = live_checks("[NO_ANSWER] The provided sections don't cover this.", [], None, None, 7.0)
    assert refused and flags == []


def test_rate_limit_is_retried(tmp_path, monkeypatch):
    import service.app as A
    calls = {"n": 0}
    real = A.answer

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("RateLimitError: Please try again in 0.01s.")
        return real(*a, **kw)

    monkeypatch.setattr(A, "answer", flaky)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    c = _client(tmp_path)
    r = c.post("/ask", json={"question": "What's the most a landlord can ask for as a deposit?"})
    assert r.status_code == 200 and calls["n"] == 2
    assert c.get("/stats").json()["errors"] == 0


def test_stats_can_be_filtered_by_model(tmp_path):
    c = _client(tmp_path)
    c.post("/ask", json={"question": "What's the most a landlord can ask for as a deposit?"})
    assert c.get("/stats?model=mock").json()["requests"] == 1
    assert c.get("/stats?model=other").json()["requests"] == 0


def test_section_text_endpoint(tmp_path):
    c = _client(tmp_path)
    r = c.get("/sections/19b")
    assert r.status_code == 200 and r.json()["id"] == "19B" and r.json()["text"]
    assert c.get("/sections/9999").status_code == 404
