# RAG Citation Eval: Irish Tenancy Law

A retrieval-augmented question-answering bot over the **Residential Tenancies Act 2004**
(revised, Ireland), plus an evaluation suite that checks whether every answer is backed by the
right section of the Act.

The bot must cite a section for every rule it states (`[s.66]`, `[s.12(1)]`), and must refuse
when the Act doesn't cover the question. The eval measures each part of that separately:

| Metric | Question it answers |
|---|---|
| **Retrieval recall** | Did the search find the section that contains the answer? |
| **Citation recall** | Did the answer cite that section? |
| **Citation precision** | Were the cited sections actually the relevant ones? |
| **Citation F1** | One score combining citation precision and recall |
| **Invalid citations** | Did it cite a section it was never shown? (a made-up source) |
| **Required facts** | Does the answer contain the key fact (e.g. "90 days")? |
| **Correct refusals** | For questions the Act doesn't cover, did it decline instead of guessing? |
| **False refusals** | Did it decline questions the Act *does* answer? |

## Results

29 questions (23 answerable from the Act, 6 that are not), written from the downloaded text.
Every required fact was checked to appear in its gold section.

| Model | Where it ran | Pass rate | Citation recall | Citation precision | Citation F1 | Invalid citations | Correct refusals | False refusals |
|---|---|---|---|---|---|---|---|---|
| `gpt-oss-120b` | Groq | **90%** (26/29) | 87% | 85% | 86% | 0 | 6/6 | 3 |
| `gpt-oss-20b` | Groq | **90%** (26/29) | 87% | 85% | 86% | 0 | 6/6 | 3 |
| `qwen3.8-27b` | Groq | **90%** (26/29) | 87% | 85% | 86% | 0 | 6/6 | 2 |
| `llama3.2` (3B) | Local, Ollama | 79% (23/29) | 74% | 72% | 72% | **1** | 6/6 | 0 |
| `mock` (quotes top search result) | Offline | 21% (6/29) | 52% | 52% | 52% | 0 | 2/6 | 1 |

Retrieval recall is 87% for every model (same search), which caps the pass rate at 26/29 (90%).
The three stronger models all reached that ceiling.

### Findings

- **Retrieval is the bottleneck, not the model.** BM25 keyword search misses the right section
  for 3 of 23 answerable questions ("inspect" doesn't match "inspecting"; a question about the
  deposit *limit* in s.19B is crowded out by s.12, which mentions deposits more often). Simple
  stemming made recall *worse* (19/23), so it was not kept. Hybrid search fixed part of this
  (see below).
- **What a model does when retrieval fails is the real test.** On those 3 questions, gpt-oss and
  Qwen replied that the provided sections don't cover it, which is correct behaviour. llama3.2
  answered the deposit question from memory and attached a citation to s.12, which doesn't say
  that. A citation that looks right but doesn't support the claim is the failure this eval
  exists to catch.
- **Small models misread tables.** llama3.2 gave the tenant's notice period (112 days) when asked
  for the landlord's, read the wrong row of the notice table, and cited "s.2", a section it was
  never shown.
- **All four models refused all 6 out-of-scope questions** (pets, HAP, average rents, etc.).
  Keyword scores can't make that call ("minimum bedroom size" scores higher than several real
  questions), so refusing has to come from the model reading the sources.

### Bugs found in the eval itself

1. **Citation format too strict.** `[TABLE 1, s.66(1)]` and "under section 19B(1)(a)" are real
   citations but didn't match `[s.66]`. Now accepted, with format compliance reported separately
   ("Format OK"): gpt-oss-20b used the requested format in only 90% of answers.
2. **Too lenient, the other way.** Counting every written-out "section N" also counted the Act's
   own cross-references that models quote ("…referred to in section 3(4)…"), inventing 6 invalid
   citations for the mock. Written-out references now only count when nothing is bracketed.
3. **Typography and wording.** "7\u2011day" (non-breaking hyphen), "six months" and answers that
   explain deposit return without the word "promptly" were failing correct answers.

`scripts/rescore.py` re-scores saved answers with the current metrics, so these fixes didn't
require re-running the models. Before the fixes, gpt-oss-20b scored 72%; after, 90%.

## Judge comparison: DeepEval vs RAGAS vs the citation check

LLM-as-judge faithfulness metrics are the usual way to grade RAG answers. I checked them against
the deterministic citation eval above, using `scripts/judge_compare.py` on llama3.2's answers:
all 6 failures plus 6 passes, with Gemini 3.5 Flash Lite as the judge model.

| Question | Citation eval | DeepEval (default) | DeepEval (strict) | RAGAS |
|---|---|---|---|---|
| landlord notice, 9 years (gave tenant's 112 days) | FAIL | 1.00 | 0.00 | 0.00 |
| tenant notice, 3 years (cited "s.2", never shown) | FAIL | 1.00 | – | 0.33 |
| tenant notice, under 6 months (said 35 days) | FAIL | 1.00 | 0.00 | 0.00 |
| rent arrears (invented a "must have vacated" condition) | FAIL | 1.00 | 1.00 | 0.50 |
| max deposit (answered from memory, cited s.12) | FAIL | 1.00 | 0.00 | 0.00 |
| inspection access (quoted an unrelated offence clause) | FAIL | 1.00 | 0.00 | 0.67 |
| landlord notice, under 6 months | pass | 1.00 | 0.00 | 0.50 |
| anti-social behaviour notice | pass | 1.00 | 1.00 | 0.50 |
| tenant leaves, landlord danger | pass | 1.00 | 1.00 | 0.67 |
| valid notice requirements | pass | 1.00 | 0.00 | 1.00 |
| copy of notice to the RTB | pass | 1.00 | 1.00 | 1.00 |
| Part 4 after 6 months | pass | 1.00 | 0.00 | 1.00 |
| **Agreement with citation eval** (score ≥ 0.7 = pass) | | **50%** | **64%** | **75%** |

"Strict" is DeepEval's `FaithfulnessMetric` with `penalize_ambiguous_claims=True`; "–" is a
score lost to provider errors.

- **DeepEval's default faithfulness passed every answer, including all 6 wrong ones.** By default
  it only penalises claims that *contradict* the context, and a wrong answer from memory usually
  doesn't contradict anything; it's just unsupported. Its reason for the made-up deposit answer:
  "completely faithful ... no contradictions detected".
- **Strict mode overcorrects.** It caught 4 of the 5 failures it scored, but also failed 3 of 6
  correct answers, e.g. "Part 4 after 6 months" because the citation tag `[s.28(1)]` isn't
  word-for-word in the context. It still passed the invented rent-arrears condition.
- **RAGAS agreed best (75%)** but scored correct, cited answers 0.5–0.67, so a single threshold
  doesn't separate good from bad cleanly.
- **The judge model matters as much as the framework.** In an earlier run with Groq judges,
  DeepEval gave the wrong "112 days" answer 0.0 with gpt-oss-120b and 1.0 with gpt-oss-20b.

Takeaway: none of the LLM judges was reliable enough on its own here. The deterministic checks
(required facts + citations to the gold section) flagged all 6 bad answers, each confirmed wrong
by reading the Act, so the LLM judge is best
used as a second signal, with its own agreement rate measured, not as the main pass/fail gate.

## Retrieval upgrade: embeddings and hybrid search

`rag/embed.py` adds two retrievers next to BM25:
- **dense**: cosine similarity on embeddings from `nomic-embed-text`, run locally in Ollama
  (with the model's `search_query:` / `search_document:` prefixes; chunk embeddings are cached);
- **hybrid**: BM25 and dense results combined with Reciprocal Rank Fusion (score = Σ 1/(60+rank)),
  which merges rankings without having to put BM25 scores and cosine similarities on one scale.

Retrieval alone, on the 23 answerable questions (`scripts/retrieval_eval.py`, no LLM calls):

| Retriever | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| BM25 | 87% | 87% | 91% | 0.71 |
| Dense (embeddings) | 78% | 91% | 96% | 0.71 |
| **Hybrid** | **91%** | **91%** | **100%** | **0.88** |

- **Neither method wins alone; combining them does.** Embeddings found the deposit-limit
  section (s.19B) that BM25 missed, but ranked worse at the top (78% Recall@3) and missed a
  different s.19B question. Hybrid kept the strengths of both and put the right section first
  far more often (MRR 0.71 → 0.88). With 10 chunks, every gold section is retrieved.
- **It fixed the worst failure in the original results.** With BM25, llama3.2 answered the
  deposit question from memory and cited the wrong section. With hybrid retrieval, both
  llama3.2 and gpt-oss-20b answered it correctly and cited s.19B(1)(b).

End to end (k=5):

| Model | Retrieval | Pass rate | Retrieval recall | Citation F1 | Correct refusals |
|---|---|---|---|---|---|
| `gpt-oss-20b` | BM25 | 90% | 87% | 86% | 6/6 |
| `gpt-oss-20b` | Hybrid | 90% | 91% | 84% | 6/6 |
| `llama3.2` | BM25 | 79% | 87% | 72% | 6/6 |
| `llama3.2` | Hybrid | 72% | 91% | 74% | 5/6 |

- **Better retrieval did not raise the pass rate.** gpt-oss-20b gained the deposit question but
  returned an empty answer on another (a model-side failure, not retrieval). llama3.2 gained the
  deposit question but lost three unrelated ones: a reply that was only a citation tag, an
  answer without the citation format, and an out-of-scope question it now answered instead of
  refusing, because the semantically similar chunks looked relevant. Retrieval recall is a
  necessary condition, not the whole story, which is why the eval scores the answers too.

```bash
ollama pull nomic-embed-text
python scripts/retrieval_eval.py --retrievers bm25 dense hybrid
python scripts/run_evals.py --models ollama_chat/llama3.2 --retriever hybrid
```

## Serving and monitoring

`service/` runs the bot as a FastAPI service and applies the offline eval's ideas to live traffic.
There are no gold answers in production, so each answer is checked with the parts of the eval
that don't need them.

![Live monitoring dashboard: 29 requests, 0 errors, p50 1.0 s, 14% flagged](docs/dashboard.png)

| Endpoint | What it does |
|---|---|
| `POST /ask` | Answers a question; returns the answer, cited sections, flags and a `trace_id` |
| `POST /feedback` | Thumbs up/down for a `trace_id` |
| `GET /traces` | Recent requests (`?flagged=true` for problems only) |
| `GET /stats` | p50/p95 latency, refusal rate, flagged rate, tokens, cost, feedback (`?model=`) |
| `GET /metrics` | The same in Prometheus text format, for Prometheus/Grafana |
| `GET /dashboard` | Live page that refreshes every 5 s |

Every request is stored as a trace in SQLite: retrieval time, LLM time, tokens, cost, sections
retrieved and cited, rate-limit waits, and these live checks:

| Flag | Meaning |
|---|---|
| `invalid_citation` | cites a section that was not among the retrieved sources |
| `uncited_answer` | answers (doesn't refuse) but cites nothing, including blank replies |
| `bad_format` | cites in plain text ("section 12(1)") instead of `[s.12(1)]` |
| `low_retrieval` | the best BM25 match is weak, so the answer may be unsupported |
| `error` | the model call failed (rate limits are retried first, then returned as 429) |

If `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` are set, every LLM call is also sent to Langfuse
through LiteLLM's callback.

**Results from replaying the 29 eval questions** (`scripts/load_test.py`):

| Model | Requests | Errors | p50 / p95 latency | Flagged | Tokens | Rate-limit waits |
|---|---|---|---|---|---|---|
| `gpt-oss-20b` (Groq), first run, no retry | 29 | **12** | – | 15 (12 errors) | – | – |
| `gpt-oss-20b` (Groq), with retry | 29 | **0** | 1.0 s / 2.7 s | 4 (14%) | 55,768 | 204 s total |
| `llama3.2` (local CPU), first 4 questions | 4 | 0 | 94–231 s | 2 of 4 | – | – |

- **Monitoring found a bug the offline eval couldn't.** The first live run failed 12 of 29
  requests: Groq's free tier allows 8,000 tokens a minute and each question uses ~3,500.
  The eval runner already waited out rate limits; the service didn't. It now retries with the
  wait the provider asks for (capped at 30 s), returns 429 rather than 502 when it gives up,
  and reports model latency without the waiting time.
- **The live checks caught the same failures the offline eval did,** without gold answers:
  llama3.2's citation of s.2 (a section it was never shown) was flagged `invalid_citation`, and
  its uncited wrong "35 days" was flagged `uncited_answer`. gpt-oss-20b's blank reply to the
  3-year notice question, which the offline eval also hit, was flagged `uncited_answer`.
- **Not every flag is a wrong answer.** gpt-oss-20b's 3 `bad_format` flags were correct answers
  citing "section 19B(1)(a)" in plain text, and the `low_retrieval` flag was on a correct answer
  about selling the property. Flags are a cheap first filter that a person or an LLM judge
  reviews next, the same role the judge comparison above suggests for LLM judges.

**Mobile app.** `mobile/` is a React Native (Expo, TypeScript) client for the service: chat-style
questions, tappable citations that open the cited section's text, warnings for flagged answers,
and 👍/👎 feedback that feeds the dashboard. See [mobile/README.md](mobile/README.md).

<p>
  <img src="docs/app_answer.jpg" width="320" alt="App answering the deposit question with a tappable [s.19B(1)(b)] citation">
  <img src="docs/app_refusal.jpg" width="320" alt="App labelling an out-of-scope question as not covered by the Act">
</p>

Running on a phone with hybrid retrieval: the deposit limit is answered from s.19B with a citation
that opens the section's text. With BM25 retrieval the same question was refused, because s.19B
wasn't retrieved (the retrieval gap measured above). Out-of-scope questions are labelled as such.

```bash
pip install -r requirements-service.txt
set RAG_MODEL=groq/openai/gpt-oss-20b        # or ollama_chat/llama3.2, default mock
python -m uvicorn service.app:create_app --factory --port 8000
python scripts/load_test.py --feedback       # in a second terminal
```

## How it works

```
question ─▶ BM25 search over 388 chunks of the Act ─▶ top 5 chunks, labelled [s.12(1)] etc.
        ─▶ LLM answers using only those chunks, citing each rule, or replies [NO_ANSWER]
        ─▶ eval: compare cited sections with the gold section(s) for that question
```

- **Corpus** (`scripts/fetch_rta.py`): downloads each section from the Law Reform Commission's
  Revised Acts site and parses the page structure, dropping navigation, amendment markers
  (`F40[ … ]`) and the amendment history. 214 sections in force; repealed ones are skipped.
- **Chunking** (`rag/corpus.py`): splits sections at subsection boundaries, so every chunk
  maps to a citable section.
- **Retrieval** (`rag/retrieve.py`): BM25 written from scratch (no search library). Optional
  dense and hybrid retrieval in `rag/embed.py` (`--retriever dense|hybrid`).
- **Answering** (`rag/answer.py`): any [LiteLLM](https://docs.litellm.ai) model, plus an offline
  `mock` baseline.
- **Scoring** (`evals/metrics.py`): deterministic, no LLM judge needed.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                          # unit tests (use a tiny invented corpus)
python scripts/run_evals.py --models mock          # offline baseline

ollama pull llama3.2
python scripts/run_evals.py --models ollama_chat/llama3.2
python scripts/run_evals.py --models groq/openai/gpt-oss-20b --delay 3   # needs GROQ_API_KEY
python scripts/rescore.py "results/*.json"         # re-score saved answers after a metric change
```

LLM-judge comparison (optional, needs `GEMINI_API_KEY` or `GROQ_API_KEY`):

```bash
pip install -r requirements-judge.txt
python scripts/judge_compare.py results/ollama_chat__llama3.2.json --sample 6 --delay 10 \
    --judge gemini/gemini-3.5-flash-lite --frameworks deepeval deepeval_strict ragas
```

To refresh the Act from the source: `python scripts/fetch_rta.py`.

## Layout

```
data/sections.jsonl   the Act, one section per line (see licence below)
rag/                  chunking, BM25 retrieval, cited answer generation
evals/                dataset.json (29 questions), metrics.py
service/              FastAPI app, request tracing, live checks, dashboard
mobile/               React Native (Expo, TypeScript) app for the service
scripts/              fetch_rta.py, run_evals.py, rescore.py, compare_baseline.py, load_test.py,
                      judge_compare.py (DeepEval / RAGAS faithfulness vs the citation eval)
tests/                unit tests on an invented 3-section corpus
.github/workflows/    runs tests + eval on every pull request, fails on regression
```

## Legislation text, licence and disclaimer

`data/sections.jsonl` contains text of the Residential Tenancies Act 2004 as revised by the
Law Reform Commission (https://revisedacts.lawreform.ie), re-used under the Law Reform
Commission's Open Data Licence, which incorporates the Creative Commons Attribution 4.0
International licence.

**This is not the official text of the Act.** It is an unofficial, machine-processed copy made
for a software evaluation project and may contain errors introduced in processing. For the
official text, see the Irish Statute Book (https://www.irishstatutebook.ie).

Nothing in this project is legal advice. For help with a tenancy, contact the Residential
Tenancies Board (https://www.rtb.ie) or Threshold (https://www.threshold.ie).
