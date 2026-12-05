"""Unit tests. They use a tiny invented corpus (tests/fixture_sections.jsonl), not the real Act,
so they run anywhere without downloading anything."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.metrics import cited_sections, content_score, evaluate_case, is_refusal  # noqa: E402
from rag.answer import answer  # noqa: E402
from rag.corpus import chunk_section, load_chunks  # noqa: E402
from rag.retrieve import BM25, tokenize  # noqa: E402
from scripts.compare_baseline import compare  # noqa: E402
from scripts.run_evals import run_model  # noqa: E402

FIXTURE = ROOT / "tests" / "fixture_sections.jsonl"
INDEX = BM25(load_chunks(FIXTURE))

ANSWERABLE = {"id": "q1", "answerable": True, "gold_sections": ["66"], "must_include": ["90 days"]}
UNANSWERABLE = {"id": "q2", "answerable": False, "gold_sections": [], "must_include": []}


# --- corpus and retrieval -------------------------------------------------------------
def test_chunks_keep_section_and_subsection_labels():
    chunks = chunk_section({"id": "16", "title": "Obligations of tenants",
                            "text": "16.—(1) Pay rent.\n(2) No damage."})
    assert chunks[0].section == "16" and chunks[0].label == "16(1)-(2)"


def test_tokenize_drops_stopwords():
    assert tokenize("What is the notice period?") == ["notice", "period"]


def test_bm25_finds_the_right_section():
    top = INDEX.search("how much notice must a landlord give", k=1)[0][0]
    assert top.section == "66"


def test_bm25_returns_nothing_for_unrelated_query():
    assert INDEX.search("capital of France", k=3) == []


# --- citation metrics -------------------------------------------------------------------
def test_citation_formats_are_parsed():
    a = "Pay rent [s.16]. Notice is 90 days [s.66(2)]. Also [Section 12] and [s 12(1)-(2)]."
    assert cited_sections(a) == ["16", "66", "12"]


def test_loose_citation_formats_are_accepted():
    assert cited_sections("90 days [TABLE 1, s.66(1)]; see [Section 12] but section 62 is not cited") == ["66", "12"]


def test_plain_text_citations_count_but_not_as_format_ok():
    case = {"answerable": True, "gold_sections": ["19B"], "must_include": ["one month"]}
    r = evaluate_case(case, "No more than one month, under section 19B(1)(a).", ["19B"])
    assert r["passed"] and not r["format_ok"]
    assert cited_sections("see subsection (2) and s.12(4)") == ["12"]


def test_hyphenated_and_special_hyphen_facts_match():
    assert content_score("A 7\u2011day notice", ["7 days"]) == 1.0


def test_refusal_detection():
    assert is_refusal("[NO_ANSWER] The provided sections don't cover this.")
    assert not is_refusal("The notice period is 90 days [s.66].")


def test_content_ignores_typography():
    assert content_score("Notice is **90 days**", ["90 days"]) == 1.0


def test_correct_cited_answer_passes():
    r = evaluate_case(ANSWERABLE, "The notice period is 90 days [s.66(2)].", ["66", "12"])
    assert r["passed"] and r["citation_precision"] == 1.0 and r["retrieval_recall"] == 1.0


def test_citation_f1_balances_precision_and_recall():
    case = {"answerable": True, "gold_sections": ["66", "67"], "must_include": []}
    r = evaluate_case(case, "See [s.66] and [s.12].", ["66", "67", "12"])
    assert r["citation_precision"] == 0.5 and r["citation_recall"] == 0.5 and r["citation_f1"] == 0.5
    assert evaluate_case(case, "See [s.66] and [s.67].", ["66", "67"])["citation_f1"] == 1.0


def test_hallucinated_citation_fails():
    # s.200 was never retrieved, so the model could not have read it
    r = evaluate_case(ANSWERABLE, "Notice is 90 days [s.66] [s.200].", ["66"])
    assert not r["passed"] and r["invalid_citations"] == ["200"]


def test_right_fact_wrong_citation_fails():
    r = evaluate_case(ANSWERABLE, "Notice is 90 days [s.12].", ["66", "12"])
    assert not r["passed"] and r["citation_recall"] == 0


def test_uncited_answer_fails():
    assert not evaluate_case(ANSWERABLE, "Notice is 90 days.", ["66"])["passed"]


def test_refusing_an_answerable_question_fails():
    r = evaluate_case(ANSWERABLE, "[NO_ANSWER] Not covered.", ["66"])
    assert not r["passed"] and r["refused"]


def test_refusing_an_unanswerable_question_passes():
    assert evaluate_case(UNANSWERABLE, "[NO_ANSWER] The sections don't cover this.", [])["passed"]


def test_answering_an_unanswerable_question_fails():
    assert not evaluate_case(UNANSWERABLE, "Yes, pets are allowed [s.12].", ["12"])["passed"]


def test_crashed_run_never_passes():
    assert not evaluate_case(UNANSWERABLE, "", [], error="RateLimitError(...)")["passed"]


# --- end to end with the offline mock ---------------------------------------------------
def test_mock_answers_with_a_citation():
    res = answer("How long is the notice period for a tenancy under 6 months?", INDEX, "mock", k=3,
                 mock_min_score=1.0)  # tiny corpus -> low BM25 scores
    assert "[s.66" in res.answer and res.retrieved_sections[0] == "66"


def test_regression_is_detected():
    cases = [dict(ANSWERABLE, category="t", question="notice period under 6 months landlord"),
             dict(UNANSWERABLE, category="t", question="What is the capital of France?")]
    good = run_model("mock", cases, INDEX, k=3, delay=0)
    bad = {"summary": dict(good["summary"], pass_rate=0.0, model="broken"),
           "cases": [dict(c, passed=False) for c in good["cases"]]}
    report, regression = compare(good, bad)
    assert regression and "Newly failing" in report


# ------------------------------------------------------------ dense / hybrid retrieval
def _fake_embed(texts, model, batch=32):
    """Deterministic stand-in for an embedding model: counts of a few concept words,
    with "inspecting"/"inspect" and "deposit"/"security" mapped to the same concept."""
    concepts = [("inspect",), ("deposit", "security"), ("notice", "termination"), ("rent", "arrears")]
    return [[float(sum(t.lower().count(w) for w in group)) + 0.01 for group in concepts] for t in texts]


def test_hybrid_finds_what_keywords_miss(monkeypatch, tmp_path):
    import rag.embed as E
    from rag.corpus import Chunk
    monkeypatch.setattr(E, "embed", _fake_embed)
    monkeypatch.setattr(E, "CACHE_DIR", tmp_path)
    chunks = [Chunk("16", "16(1)", "Obligations of tenants", "allow the landlord access for inspecting the dwelling"),
              Chunk("12", "12(1)", "Obligations of landlords", "return any security promptly"),
              Chunk("62", "62(1)", "Notice of termination", "notice of termination shall be in writing")]
    q = "Can they come to inspect my home?"
    assert E.BM25(chunks).search(q, k=1) == []  # "inspect" never matches "inspecting"
    assert E.DenseIndex(chunks, "fake").search(q, k=1)[0][0].section == "16"
    assert E.HybridIndex(chunks, "fake").search(q, k=1)[0][0].section == "16"
    assert list(tmp_path.glob("*.json"))  # embeddings were cached


def test_unknown_retriever_is_rejected():
    import pytest
    from rag.embed import build_index
    with pytest.raises(ValueError):
        build_index("vector-magic", [])
