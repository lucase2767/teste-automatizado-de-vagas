# Teste automatizado de vagas

Matches a CV against a job posting and explains the result with evidence: which requirements
are met, which are only partly met, which are missing, and what to change in the CV.

It is built around two ideas that most "chat with your PDF" projects skip:

1. **Nothing reaches the user unverified.** A generator model writes the assessment and must
   quote the CV verbatim. A critic checks every quote against the retrieved text, sends
   rejected items back for revision, and whatever is still unverified after the allowed rounds
   is downgraded, not shown.
2. **Retrieval quality is measured, not assumed.** A labeled PT/EN evaluation set compares
   chunking strategies and retrievers, with a random baseline and confidence intervals next to
   every number.

Works in Portuguese and English, including a posting in one language and a CV in the other.

## Why this project exists

I built this to speed up my job search. Most postings look relevant at first glance, and
checking each one against my own skills by hand takes time I would rather spend applying.
This tool compares a posting's requirements with my CV and shows, with quotes from the CV,
which requirements I already meet, which I meet only partly, and which I do not. The goal is
to find the roles that really fit my skills faster, and to see what to improve in the CV for
the roles I am targeting.

> Status: working core (v0.1). The pipeline, API, CLI, tests and retrieval evaluation run
> offline. The LLM path is covered by tests against a scripted OpenAI-compatible server and
> has not yet been benchmarked with a real model. See [Roadmap](#roadmap).

## How it works

```mermaid
flowchart LR
    J[Job posting] --> X[Extract requirements]
    C[CV: pdf, md, txt] --> K[Chunk with offsets]
    K --> I[(Index)]
    X --> R[Retrieve top-k per requirement]
    I --> R
    R --> G[Generator: status + verbatim quotes]
    G --> V{Critic}
    V -- "quote not in CV / weak support" --> G
    V -- ok --> E[Enforce: fail closed]
    V -- "rounds exhausted" --> E
    E --> O[Report: score, gaps, suggestions]
```

| Step | Module | What it does |
|---|---|---|
| Extract | `extract.py` | Posting to atomic requirements, tagged `must` or `nice` |
| Chunk | `chunking.py` | Four strategies; every chunk keeps its character offsets in the CV |
| Retrieve | `retrieval.py` | BM25, dense, or hybrid (reciprocal rank fusion) |
| Generate | `assess.py` | Status per requirement, each claim backed by a verbatim quote |
| Critic | `critic.py` | Deterministic citation check, then an LLM review (optionally a different model) that drops unrelated quotes and rejects weak support |
| Enforce | `critic.py` | Drops unverifiable quotes and downgrades the status |
| Trace | `observability.py` | Latency, tokens and cost per LLM call and per request |

Structured output is validated with Pydantic on every LLM call. An invalid reply goes back to
the model once, together with the validation error, before the call fails.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Offline, no model needed (keyword baseline)
automate_job analyze --job data/samples/job_ai_engineer_pt.md --cv data/eval/cvs/cv_pt_suporte.md

# API
uvicorn automate_job.api:app --reload     # docs at http://localhost:8000/docs
```

### With a model

Any OpenAI-compatible endpoint works. For a local model with [Ollama](https://ollama.com):

Create a `.env` file in the project root (it is read automatically):

```ini
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=<a model from `ollama list`>
EMBED_BASE_URL=http://localhost:11434/v1
EMBED_MODEL=bge-m3
```

```bash
ollama pull bge-m3                     # multilingual, which matters for PT/EN matching
automate_job analyze --job job.md --cv cv.pdf
curl -s localhost:8000/health          # with the API running: shows the active mode and models
```

Real environment variables override the file. All settings are in
[`.env.example`](.env.example).

**External critic.** By default the generator's model also reviews its own work, and a small
model tends to approve its own weak evidence. Set `CRITIC_MODEL` to have another model do the
review: a larger model on the same Ollama server, or a hosted model through any
OpenAI-compatible endpoint (`CRITIC_BASE_URL`, `CRITIC_API_KEY`). The critic only sees the
requirement and the quotes, so its prompts are short and cheap. With a hosted critic, CV
excerpts leave your machine: use it on the synthetic data or with consent for real CVs. If the
critic fails, the run continues with the deterministic citation check only, and says so in
`warnings`.

Gemini through Google AI Studio, for example:

```ini
CRITIC_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
CRITIC_API_KEY=<AI Studio key>
CRITIC_MODEL=<model id from AI Studio>
CRITIC_TEMPERATURE=1.0     # Google recommends 1.0 for Gemini 3; lower values can loop
CRITIC_REASONING_EFFORT=low
```

The client handles the usual differences between providers: it backs off on rate limits
(HTTP 429), drops JSON mode if the provider rejects it, and reports an empty reply (a reasoning
model that ran out of tokens) as an error instead of failing to parse it.

**Small local models.** The default sampling is greedy (temperature 0), which is reproducible
but can make small models loop until the server aborts the reply. Qwen3's model card advises
against greedy decoding; for it, add to `.env`:

```ini
LLM_TEMPERATURE=0.7
LLM_TOP_P=0.8
LLM_PRESENCE_PENALTY=1.5
LLM_PROMPT_SUFFIX=/no_think
ASSESS_BATCH_SIZE=1
``` With no `LLM_BASE_URL` the pipeline runs in
`heuristic` mode: a lexical keyword-coverage baseline that keeps the project runnable anywhere
and gives the LLM pipeline something to beat. It cannot see synonyms or match across languages.

### API

```bash
curl -s localhost:8000/analyze -H 'content-type: application/json' \
  -d '{"job_text": "Requisitos:\n- Experiência com Python\n- Conhecimento em Kubernetes",
       "cv_text": "Escrevi scripts em Python e PowerShell para automatizar contas de usuário."}'

curl -s localhost:8000/analyze/upload -F job_text="$(cat job.md)" -F cv_file=@cv.pdf
curl -s localhost:8000/stats        # requests, latency, tokens and cost since startup
```

### Docker

```bash
docker compose up --build
```

## Evaluation

```bash
python -m automate_job.evals.run          # writes reports/retrieval_eval.{md,json}
```

**Dataset.** 48 cases over 6 CVs (3 PT, 3 EN), 12 per language pair (query language to CV
language). A case is a job requirement, a CV, and the gold evidence: every snippet of that CV a
recruiter would accept as evidence, stored as text and resolved to character spans, so labels
do not depend on the chunking strategy. A chunk is relevant when it covers at least half of a
gold span.

**Metrics.**

- `hit@600c`: accepted evidence is within the first 600 characters of retrieved text. This is
  the metric for choosing a configuration, because it compares chunkers at an equal context
  budget. `hit@k` does not: three 370-character chunks are most of a CV.
- `MRR` with a bootstrap 95% interval, next to the **expected MRR of a random ranking**. CVs
  are short, so random scores high; an MRR means nothing without that column.
- **Paired comparisons.** Systems rank the same cases, so differences are bootstrapped per
  case. The report answers three questions this way: does the embedding model beat the lexical
  baseline, does the section heading help, does cleaning the query help.

**Offline baselines** (`hashing` is a hashed word and character n-gram vector, no semantics;
hybrid rows are in the full report):

| chunker | retriever | chunks/CV | hit@600c | hit@3 | MRR [95% CI] | random MRR |
|---|---|---:|---:|---:|---|---:|
| section (no heading) | dense (hashing) | 9.2 | 0.792 | 0.833 | 0.706 [0.61, 0.81] | 0.418 |
| bullet (no heading) | dense (hashing) | 14.5 | 0.771 | 0.729 | 0.656 [0.55, 0.77] | 0.312 |
| section | dense (hashing) | 9.2 | 0.750 | 0.792 | 0.737 [0.64, 0.84] | 0.418 |
| bullet | dense (hashing) | 14.5 | 0.750 | 0.667 | 0.611 [0.50, 0.72] | 0.312 |
| sentence | dense (hashing) | 5.0 | 0.646 | 0.917 | 0.770 [0.68, 0.85] | 0.584 |
| bullet | bm25 | 14.5 | 0.604 | 0.396 | 0.348 [0.27, 0.44] | 0.312 |
| fixed | dense (hashing) | 5.3 | 0.521 | 0.896 | 0.709 [0.62, 0.80] | 0.605 |
| section | bm25 | 9.2 | 0.479 | 0.583 | 0.461 [0.38, 0.55] | 0.418 |
| sentence | bm25 | 5.0 | 0.354 | 0.729 | 0.585 [0.50, 0.68] | 0.584 |
| fixed | bm25 | 5.3 | 0.292 | 0.750 | 0.547 [0.46, 0.64] | 0.605 |

Full grid, language-pair breakdown and ablations: [`reports/retrieval_eval.md`](reports/retrieval_eval.md).

**With bge-m3** (multilingual embeddings via Ollama, best rows; full grid in the report):

| chunker | retriever | chunks/CV | hit@600c | hit@3 | MRR [95% CI] | random MRR |
|---|---|---:|---:|---:|---|---:|
| bullet | dense | 14.5 | 0.979 | 0.917 | 0.818 [0.73, 0.90] | 0.312 |
| bullet (no heading) | dense | 14.5 | 0.938 | 0.896 | 0.811 [0.72, 0.90] | 0.312 |
| section | dense | 9.2 | 0.896 | 0.938 | 0.793 [0.70, 0.88] | 0.418 |
| sentence | dense | 5.0 | 0.667 | 0.958 | 0.795 [0.71, 0.87] | 0.584 |
| fixed | dense | 5.3 | 0.646 | 0.958 | 0.771 [0.69, 0.84] | 0.605 |
| bullet | hybrid | 14.5 | 0.854 | 0.667 | 0.577 [0.48, 0.68] | 0.312 |

Paired comparisons (per-case bootstrap, 95% CI):

| question | setup | difference in MRR | difference in hit@600c |
|---|---|---|---|
| bge-m3 vs hashing | bullet | +0.207 [+0.10, +0.32] | +0.229 [+0.12, +0.35] |
| bge-m3 vs hashing | section | +0.056 [-0.06, +0.17] | +0.146 [+0.04, +0.27] |
| heading vs none (bge-m3) | bullet | +0.007 [-0.05, +0.07] | +0.042 [+0.00, +0.10] |
| clean vs raw query (bge-m3) | bullet | +0.032 [-0.03, +0.10] | +0.000 [+0.00, +0.00] |
| clean vs raw query (bge-m3) | sentence | +0.078 [+0.03, +0.13] | +0.104 [+0.02, +0.21] |

**What the numbers say**

- **Default: bullet chunks, dense search with bge-m3, 6 chunks.** Evidence is inside the first
  600 characters in 47 of 48 cases, and the gain over the lexical baseline is the largest and
  clearly significant (+0.207 MRR).
- **The embedding model matters most with small chunks.** With big chunks, any method finds
  the evidence by returning most of the CV, so models stop being distinguishable.
- **Hybrid search hurts in every configuration.** BM25 is at the random level on short
  requirement-style queries, and rank fusion drags the dense ranking down with it.
- **Heading context makes no measurable difference** to retrieval. It stays on, because the
  generator sees each excerpt's section ("Projects > ..."), which matters for judging it.
- **Query cleaning only helps sentence chunks**, so it stays off by default (`CLEAN_QUERY`).

**What the offline numbers say**

- **Chunk size decides the budget metric.** Big chunks (fixed, sentence) look best on hit@3
  and worst on hit@600c: they find the evidence by returning most of the CV.
- **BM25 is at the random level** on fixed and sentence chunks. Short requirement-style
  queries share few exact words with a CV bullet.
- **Heading context and query cleaning show no significant effect** with the hashing
  embedder (all paired intervals include zero).

**Limitations, stated plainly**

- The CVs are synthetic and the queries were written by the same author as the labels, so they
  are easier than real postings. PT and EN tech vocabulary shares many cognates, which inflates
  character n-gram matching on `pt->en`.
- Labels were revised once after error analysis (v2: all acceptable evidence instead of one
  snippet per case). There is no held-out split yet, so configuration choices made on this set
  are optimistic until confirmed on new cases.
- 48 cases give wide intervals; per-pair numbers (12 cases) are indicative only.
- Only retrieval is evaluated. The end-to-end verdict (met / partial / missing) is not yet.

A regression gate in `tests/test_eval.py` fails CI if the lower bound of the default
configuration's MRR interval is not at least 0.15 above the random baseline (offline
embedder).

### End-to-end evaluation

```bash
python -m automate_job.evals.e2e --cv path/to/cv.pdf --reps 3   # writes reports/e2e/
```

Runs the whole pipeline (requirement extraction, retrieval, generation, critic, enforcement) on
labeled job postings, for four configurations: `heuristic` (no LLM), `mimo-no-critic` (the
generator, with the LLM critic off; the deterministic citation check still runs),
`mimo-self-critic` (the generator reviews itself) and `mimo-gemini-critic` (a hosted critic from
`CRITIC_*`). The models come from `.env`; the CV is passed on the command line and is not stored
in the repository.

- **Gold set:** [`data/eval/e2e/gold.jsonl`](data/eval/e2e/gold.jsonl). 61 requirements over 7
  job postings the author applied to, each with a verdict (met / partial / missing) and the CV
  passages that count as acceptable evidence. Every acceptable quote is checked to appear
  verbatim in the CV. Postings are in [`data/eval/e2e/jobs/`](data/eval/e2e/jobs). The labels
  were written before any model was run and are the author's own, not independently reviewed.
- **Matching:** each gold requirement is paired with the extracted requirement of highest
  embedding similarity (one to one, threshold 0.6). A gold requirement with no match counts as a
  wrong verdict, so extraction errors reach the accuracy number.
- **Verdict accuracy:** share of gold requirements whose final status equals the gold verdict.
- **Citation precision:** share of quotes in the final output that are relevant. A quote is
  relevant when it contains an acceptable quote or is contained in one (after whitespace and
  case normalisation). Quotes on requirements that matched nothing count as not relevant.
- **Latency and cost:** wall time of `Matcher.analyze`, and cost from `CRITIC_PRICE_*` and
  `PRICE_*`. Local models cost nothing here.
- **Repetitions:** each configuration runs `--reps` times. Every metric is one value per
  repetition, reported as the mean with a 95% t-interval (df = reps - 1). With three repetitions
  the interval is wide; the heuristic is deterministic, so its interval has no width.

Raw per-run output (including quotes from the CV) goes to `reports/e2e/runs.jsonl`, which is
git-ignored. `reports/e2e/e2e_eval.md` holds the summary.

## Design decisions

- **Verbatim quotes, checked in code.** Asking a model whether its own answer is grounded is
  unreliable. Requiring an exact quote turns grounding into a string comparison that cannot be
  talked around. The LLM critic is only used for what code cannot check: whether a real quote
  actually supports the claim.
- **Fail closed.** After `MAX_CRITIC_ROUNDS`, unverified evidence is removed and the status
  downgraded. A lower score is better than a confident fabrication.
- **Offsets in every chunk.** They make the evaluation chunker-independent and the evidence
  traceable to the source.
- **No agent framework.** The loop is about 30 lines in `pipeline.py`. A framework would add
  dependencies without removing any real complexity at this size.
- **In-memory index.** One CV is a few dozen chunks. `Retriever` is the interface where
  pgvector or Qdrant plugs in once the corpus is many CVs.
- **One HTTP client for every provider.** Ollama, vLLM and hosted providers all speak the
  OpenAI chat format, so there is no SDK lock-in.

## Roadmap

- [ ] Held-out evaluation split, so choices made on the dev cases can be confirmed
- [ ] Replace or extend the synthetic set with real, anonymized postings and CVs
- [ ] End-to-end evaluation: labeled verdicts per requirement, LLM-as-judge for rationales,
      comparison of 2 or 3 models on accuracy, latency and cost
- [ ] Measure the critic: fabricated-quote rate before and after the loop
- [ ] Query translation as a measured experiment (boilerplate stripping is already in the grid)
- [ ] Heading detection for PDF text, where markdown headings do not exist
- [ ] Export traces to Langfuse or OpenTelemetry
- [ ] Small web UI and public deployment
- [ ] Batch mode: rank many postings for one CV, backed by a vector database

## Development

```bash
ruff check . && ruff format --check .
pytest -q
```

```
src/automate_job/   pipeline, API, CLI
  evals/         dataset loader, metrics, evaluation grid
data/eval/       synthetic CVs and labeled retrieval cases
data/samples/    example job postings
reports/         generated evaluation reports
tests/           unit and integration tests
```
