"""Answer a question from retrieved sections of the Act, citing every claim.

Any LiteLLM model string works (e.g. "groq/openai/gpt-oss-20b", "ollama_chat/llama3.2").
"mock" is an offline extractive baseline: it quotes the top-ranked chunk and cites it, or
refuses when retrieval finds nothing relevant.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import Chunk
from .retrieve import BM25

NO_ANSWER = "[NO_ANSWER]"

SYSTEM_PROMPT = f"""You answer questions about Irish residential tenancy law using ONLY the numbered
sources from the Residential Tenancies Act 2004 (revised) provided below.

Rules:
- Every sentence that states a rule must end with a citation to the section it comes from,
  written exactly like [s.12] or [s.12(3)], using the label shown on the source.
- Only cite sources that are provided. Never cite a section from memory.
- If the sources do not contain the answer, reply with {NO_ANSWER} followed by one short
  sentence saying the provided sections don't cover it. Do not guess.
- Be concise: 1 to 4 sentences. Plain text, no markdown headings.
- You are not giving legal advice; you are summarising the text of the Act."""


@dataclass
class RagResult:
    answer: str
    retrieved: list[tuple[Chunk, float]] = field(default_factory=list)
    cost_usd: float = 0.0

    @property
    def retrieved_sections(self) -> list[str]:
        seen: list[str] = []
        for c, _ in self.retrieved:
            if c.section not in seen:
                seen.append(c.section)
        return seen


def build_user_prompt(question: str, retrieved: list[tuple[Chunk, float]]) -> str:
    sources = "\n\n".join(c.source_line for c, _ in retrieved) or "(no sources found)"
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def answer(question: str, index: BM25, model: str, k: int = 5,
           mock_min_score: float | None = None) -> RagResult:
    retrieved = index.search(question, k=k)
    if model == "mock":
        return RagResult(_mock_answer(retrieved, mock_min_score or MOCK_MIN_SCORE), retrieved)

    import litellm  # imported lazily so the offline mock needs no extra setup
    litellm.suppress_debug_info = True

    resp = litellm.completion(
        model=model, temperature=0, num_retries=3,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": build_user_prompt(question, retrieved)}],
    )
    try:
        cost = litellm.completion_cost(completion_response=resp) or 0.0
    except Exception:  # no published price for this model
        cost = 0.0
    return RagResult(resp.choices[0].message.content or "", retrieved, cost)


MOCK_MIN_SCORE = 7.0  # below this BM25 score the mock treats the question as not covered


def _mock_answer(retrieved: list[tuple[Chunk, float]], min_score: float) -> str:
    if not retrieved or retrieved[0][1] < min_score:
        return f"{NO_ANSWER} The provided sections of the Act don't cover this."
    top = retrieved[0][0]
    text = re.sub(r"^\(\d+[A-Z]*\)\s*", "", top.text.replace("\n", " "))
    sentence = re.split(r"(?<=[.;:])\s", text)[0][:300]
    return f"{sentence} [s.{top.label}]"
