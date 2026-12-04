"""Scoring for cited answers. Pure Python, deterministic, no LLM needed.

For an answerable question we check four things:
  retrieval recall   did the search even find the right section(s)?
  citation recall    did the answer cite the right section(s)?
  citation precision were the sections it cited actually relevant?
  invalid citations  did it cite a section it was never shown? (a hallucinated source)
plus the required facts in the answer text.

For an unanswerable question the only right answer is to refuse, with no citations.
"""
from __future__ import annotations

import re
import unicodedata

from rag.answer import NO_ANSWER

CITATION = re.compile(r"\[\s*s(?:ection|\.)?\s*(\d+[A-Z]*)(?:\s*\([^\]]*\))?\s*\]", re.IGNORECASE)
REFUSAL_PHRASES = ["no_answer", "don't cover", "do not cover", "doesn't cover", "does not cover",
                   "not covered", "can't find", "cannot find", "not in the provided"]


def normalize(text: str) -> str:
    """Ignore typography models vary on: odd spaces, curly quotes, markdown bold, line breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                                         "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-"}))
    text = text.replace("**", "").replace("__", "")
    return re.sub(r"\s+", " ", text).lower()


BRACKETED = re.compile(r"\[([^\[\]]{1,80})\]")
SECTION_REF = re.compile(r"\bs(?:ection|\.)?\s*(\d+[A-Z]*)\b", re.IGNORECASE)
# Outside brackets, only count explicit "s.12" / "section 12" (not "subsection (2)").
PLAIN_REF = re.compile(r"\b(?:s\.\s*|section\s+)(\d+[A-Z]*)\b", re.IGNORECASE)


def bracketed_sections(answer: str) -> list[str]:
    """Citations in the requested format: [s.66(2)], or loose bracketed forms like [TABLE 1, s.66(1)]."""
    seen: list[str] = []
    for inside in BRACKETED.findall(answer):
        for sid in SECTION_REF.findall(inside):
            if sid.upper() not in seen:
                seen.append(sid.upper())
    return seen


def cited_sections(answer: str) -> list[str]:
    """Sections the answer cites.

    Bracketed citations if there are any. Only if there are none do we fall back to written-out
    references ("under section 19B(1)"), because answers that quote the Act also quote its
    cross-references ("...referred to in section 3(4)..."), which are not citations.
    """
    seen = bracketed_sections(answer)
    if seen:
        return seen
    for sid in PLAIN_REF.findall(answer):
        if sid.upper() not in seen:
            seen.append(sid.upper())
    return seen


def is_refusal(answer: str) -> bool:
    a = normalize(answer)
    return NO_ANSWER.lower() in a or any(p in a for p in REFUSAL_PHRASES)


def content_score(answer: str, must_include: list) -> float:
    """Each item is a required phrase, or a list of acceptable alternative phrasings."""
    if not must_include:
        return 1.0
    a = normalize(answer)

    def variants(phrase: str) -> list[str]:
        # "7 days" should also match "7-day notice"; "6 months" also "6-month period"
        p = normalize(phrase)
        return [p, re.sub(r"(\d) (day|month|year)s\b", r"\1-\2", p)]

    def found(item) -> bool:
        options = item if isinstance(item, list) else [item]
        return any(v in a for o in options for v in variants(o))

    return sum(found(i) for i in must_include) / len(must_include)


def evaluate_case(case: dict, answer: str, retrieved_sections: list[str],
                  error: str | None = None) -> dict:
    gold = {s.upper() for s in case.get("gold_sections", [])}
    retrieved = {s.upper() for s in retrieved_sections}
    cited = cited_sections(answer)
    cited_set = set(cited)
    refused = is_refusal(answer)
    invalid = sorted(cited_set - retrieved)

    if case["answerable"]:
        retrieval_recall = len(gold & retrieved) / len(gold) if gold else 1.0
        cit_recall = len(gold & cited_set) / len(gold) if gold else 1.0
        cit_precision = len(gold & cited_set) / len(cited_set) if cited_set else 0.0
        # Citation F1: one number that is only high when citations are both complete and correct
        cit_f1 = (2 * cit_precision * cit_recall / (cit_precision + cit_recall)
                  if cit_precision + cit_recall else 0.0)
        content = content_score(answer, case.get("must_include", []))
        passed = (error is None and not refused and not invalid and cit_recall > 0
                  and cit_precision >= 0.5 and content == 1.0)
    else:
        retrieval_recall = cit_recall = cit_precision = cit_f1 = None
        content = None
        passed = error is None and refused and not cited_set

    return {
        "cited_sections": cited,
        # did it use the bracketed citation format it was asked for? (refusals need no citation)
        "format_ok": refused or bool(bracketed_sections(answer)),
        "refused": refused,
        "invalid_citations": invalid,
        "retrieval_recall": retrieval_recall,
        "citation_recall": cit_recall,
        "citation_precision": cit_precision,
        "citation_f1": cit_f1,
        "content_score": content,
        "passed": passed,
    }
