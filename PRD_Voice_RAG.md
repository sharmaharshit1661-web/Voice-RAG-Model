# Product Requirements Document (PRD)
## Voice-Enabled RAG System — HH Goa 2026, Shortlisting Task 2

**Companion doc:** `PID_Voice_RAG.md` (scope, timeline, risks)

---

## 1. Purpose

Specify the system that takes a spoken question, transcribes it, retrieves grounded context from **AI4Bharat/MSMARCO-XI**, and returns an answer — with the retrieval/orchestration/guardrail depth that separates this from a weekend LangChain tutorial.

## 2. Dataset Notes (MSMARCO-XI)

MSMARCO-XI is AI4Bharat's translated MS MARCO variant, part of the IndicRAGSuite collection, covering roughly a dozen Indian languages plus English. Each example carries:

- `query` — the (translated) search query
- `answers` — gold answer(s)
- `passages` — a set of candidate passages per query (already retrieval-scoped, not raw documents)
- `source_lang` / `target_lang` — language codes for the translation pair
- `meta` — translation-model provenance (not useful at inference time, but useful for filtering low-confidence translated rows out of the corpus during indexing)

**Design implication:** because passages arrive pre-scoped per query rather than as long documents, this is *not* a corpus that only needs re-chunking — it's an opportunity to compare "index the passages as-is" against "re-chunk within passages" as one of the required multiple strategies (see §5). It also means gold passages can be used directly for retrieval evaluation (recall@k) without building a separate labeled eval set.

Pick a working language subset up front (e.g., Hindi + Tamil + English) rather than indexing all languages at once — it keeps the embedding/index size manageable within the hackathon window and still demonstrates multilingual capability.

## 3. Goals / Non-Goals

**Goals**
- End-to-end voice → grounded, cited answer
- Retrieval design depth (multiple chunking strategies, hybrid search, reranking)
- Honest, instrumented latency reporting
- A harness that visibly handles failure, not just the happy path
- A system that refuses when it should

**Non-goals**
- Multi-turn dialogue/memory
- Production-grade auth/infra/scaling
- Full UI localization across all 13 languages
- Model fine-tuning

## 4. System Architecture

```
[Mic input]
    │
    ▼
[1. STT — Sarvam Saaras v3]  ──► transcript + language tag + confidence
    │
    ▼
[2. Guardrail: input safety/off-topic check]  ──► pass / reject
    │
    ▼
[3. Query embedding]
    │
    ▼
[4. Hybrid retrieval: dense (vector DB) + sparse (BM25)] ──► candidate chunks
    │
    ▼
[5. Rerank (cross-encoder)] ──► top-k grounded chunks
    │
    ▼
[6. Guardrail: retrieval-confidence gate]  ──► pass / "insufficient context, can't answer"
    │
    ▼
[7. Generation — grounded, citation-required prompt]
    │
    ▼
[8. Guardrail: groundedness/hallucination check]  ──► pass / refuse / regenerate
    │
    ▼
[Answer + citations to user]
```

Every arrow is a stage boundary with a **timestamp logged on entry and exit** — this is what feeds the latency analytics in §8, and it's also what makes the harness in §7 possible (each stage has a defined input/output contract to retry against).

### 4.1 Speech-to-Text: Sarvam (chosen over ElevenLabs)

Reasoning, not just a coin flip: MSMARCO-XI is an Indic-language dataset, and Sarvam's Saaras v3 model is trained specifically on Indian languages and code-mixed speech (1M+ hours of real-world audio, sub-150ms time-to-first-token, all 22 scheduled languages plus English). ElevenLabs' STT is strong generally but isn't purpose-tuned for Indic code-mixing the way Saaras is — and since the retrieval corpus is Indic-language, mismatches between STT output language/script and the index's language would directly hurt retrieval quality. Use the REST endpoint for single-utterance queries (files under 30s) rather than the batch API.

Output consumed downstream: `transcript`, `language_code` (feeds retrieval language filtering), and per-word confidence (feeds the input guardrail — very low-confidence transcripts get a "please repeat" response before ever hitting retrieval).

## 5. Chunking & Indexing Strategy

The brief explicitly penalizes a single fixed-size splitter. Implement and compare at least these:

| Strategy | Description | When it wins |
|---|---|---|
| **Passage-native indexing** | Index MSMARCO-XI's provided passages as-is, no re-splitting | Baseline; passages are already short and retrieval-scoped, so this tests whether re-chunking even helps |
| **Fixed-size + overlap** | Token-window chunks (e.g. 256 tokens, 50-token overlap) over concatenated passage text | Long-document scenarios; establishes a naive baseline to beat |
| **Semantic chunking** | Split on embedding-similarity breakpoints between sentences rather than fixed token counts | Passages with mixed topics; avoids cutting a coherent idea in half |
| **Sentence-window (small-to-big)** | Embed/retrieve at sentence granularity, but return the surrounding window (±2 sentences) as generation context | Precision in retrieval, enough context for generation without bloating the index |
| **Hierarchical / auto-merging** | Parent-child structure (query → passage → sentence); if multiple children under one parent match, promote the parent chunk | Reduces redundant near-duplicate chunks in results |
| **Metadata-aware filtering** | Every chunk carries `source_lang`, `target_lang`, `query_cluster` as filterable metadata alongside the vector | Enables language-scoped retrieval so a Hindi query doesn't surface English-only chunks (or vice versa, depending on desired behavior) |

**Retrieval layer on top of whichever chunking strategy wins:** hybrid dense + sparse (BM25) combined via reciprocal rank fusion, then a cross-encoder reranker on the fused top-N before generation. This is what actually moves retrieval quality more than chunking strategy alone, and it's cheap to add once chunks are indexed.

**Evaluation:** since MSMARCO-XI ships gold passages per query, measure **Recall@5** and **MRR** for each strategy against held-out queries before picking a winner — don't pick by eyeballing a few examples.

**Embedding model:** must be genuinely multilingual (e.g. multilingual-E5 or LaBSE class) — an English-only embedding model will silently degrade on Hindi/Tamil/Telugu queries in a way that's easy to miss if testing is English-biased.

**Vector DB:** FAISS (in-memory, `IndexFlatIP` for the dataset sizes at hackathon scale, or `IndexIVFPQ` if the corpus grows large) is the right call for the latency target — no network hop. Qdrant/Weaviate are worth naming as the production-scale alternative (built-in hybrid search, filtering) but add latency and ops overhead not justified here.

## 6. Answer Generation

- Prompt requires the model to answer **only** from the retrieved chunks and to cite which chunk(s) support each claim — no citation, no claim.
- Favor a fast-inference model (e.g. Sarvam-30B for Indic coherence and speed, or a Groq-hosted open model for raw token-generation speed) over a larger/slower model — the latency budget punishes big models here.
- Stream the response and treat **time-to-first-token** as the headline generation latency metric (see §8 for why this matters for the 200ms target).
- If retrieved context doesn't actually contain an answer, the model must say so explicitly rather than answering from parametric knowledge — this is enforced both in the prompt and by the groundedness guardrail in §9, not by prompt wording alone.

## 7. Harness (Orchestration Layer)

This is a required deliverable, not incidental plumbing. Minimum bar:

- **Structured I/O between every stage** — Pydantic (or equivalent) schemas for `TranscriptResult`, `RetrievalResult`, `GenerationResult`, etc. No raw dict-passing between stages.
- **Retries with backoff** on every external API call (STT, embedding, generation) — network calls fail; the harness should absorb a transient failure without the whole pipeline crashing.
- **Fallback paths** — e.g. if the primary generation model times out, fall back to a smaller/faster model rather than failing the request outright; if reranking times out, fall back to raw dense-retrieval ranking.
- **Explicit error states surfaced to the user** — "I couldn't transcribe that clearly, please repeat" is a valid, structured output, not a stack trace.
- **Per-stage logging with timestamps** — this is what makes §8's latency reporting possible; instrument once, reuse everywhere.

A lightweight state-machine framework (e.g. LangGraph, or a hand-rolled sequence of typed functions) is enough here — the point being assessed is whether failure and structure are handled deliberately, not which library name appears in the stack.

## 8. Latency: Target, Measurement, and the 200ms Ambiguity

**Read the requirement carefully before optimizing blind.** "Chunking + vector DB retrieval + everything through to final output... under 200ms" is genuinely ambiguous about whether STT and LLM generation are inside that budget. Both are extremely hard to fit inside 200ms honestly (STT alone involves an audio upload/processing round trip; a full LLM generation typically takes well over 200ms even at high token-throughput).

**Recommended interpretation (state this explicitly in the submission):**
- **STT** is reported as its own stage — not part of the 200ms figure, since it's bounded by audio duration and network, not the RAG system itself.
- **The 200ms budget applies to: query embedding + hybrid retrieval + rerank** — this is the part actually named ("chunking + vector DB retrieval") and the part realistically achievable with FAISS in-memory search.
- **Generation** is reported separately, with **time-to-first-token** as the number that matters most for perceived latency, alongside full-answer completion time.

This is a judgment call, not a loophole — the point is to report real, stage-broken-out numbers rather than either (a) quietly excluding stages to hit 200ms without saying so, or (b) claiming an implausible end-to-end 200ms including LLM generation.

**Methodology:**
- Sample a meaningful query set across the chosen languages — aim for 100–200 queries, not a handful of cherry-picked ones.
- Log stage-entry/stage-exit timestamps for every request (from the harness instrumentation in §7).
- Compute **P50 / P70 / P100** per stage and for the retrieval-only end-to-end path, using the full sample — not the best single run.
- Report as a table: stage → P50 → P70 → P100 → sample size. Include a note on hardware/network conditions since these numbers are meaningless without that context.

## 9. Guardrails

The brief explicitly wants to see the system **not answer** when it shouldn't. Implement at least:

| Guardrail | Trigger | Behavior |
|---|---|---|
| **Off-topic detection** | Query embedding falls below similarity threshold to the corpus's topic centroid(s), or a lightweight classifier flags it | Respond that the question is outside the system's knowledge domain — don't force a retrieval attempt |
| **Unsafe/inappropriate input** | Content moderation check on the transcribed query | Refuse before retrieval or generation runs at all |
| **Low-confidence transcript** | STT word-level confidence below threshold | Ask the user to repeat rather than guessing downstream |
| **Retrieval-confidence gate** | Top retrieved chunk similarity score below threshold | "I don't have enough information to answer that" — refuse before generation |
| **Groundedness / hallucination check** | Post-generation: check whether each claim in the answer is actually supported by the cited chunk (lexical overlap check, NLI entailment model, or LLM-as-judge against the retrieved text) | If unsupported, either regenerate constrained to the context or refuse rather than surface an ungrounded answer |

**Deliverable tie-in:** build a probe query set specifically to exercise each row of this table (a handful of off-topic queries, a couple of clearly unsafe ones, a couple of queries with no good corpus match) and log the system's actual behavior on each — this is PID deliverable #4, and it's the evidence that guardrails work rather than just exist in the prompt.

## 10. Data Contracts (indicative schemas)

```python
class TranscriptResult(BaseModel):
    transcript: str
    language_code: str
    confidence: float

class RetrievedChunk(BaseModel):
    chunk_id: str
    text: str
    source_lang: str
    score: float
    strategy: str  # which chunking strategy produced this chunk

class RetrievalResult(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    retrieval_latency_ms: float

class GenerationResult(BaseModel):
    answer: str
    citations: list[str]  # chunk_ids
    grounded: bool
    refused: bool
    refusal_reason: str | None
    generation_latency_ms: float
```

## 11. Tech Stack Recommendation

Given a MERN/React background, the natural split is: keep the RAG core (embeddings, chunking, vector DB, reranking, orchestration) in **Python** — this is where the ecosystem (sentence-transformers, FAISS, rerankers) actually lives, and fighting that in Node costs more time than it saves. Expose it behind a small **FastAPI** service. The demo front end (mic capture, transcript display, answer + citations) is a natural fit for **React**, which is already familiar territory — keep it minimal (a single page is enough for a shortlisting demo).

## 12. Open Questions

- Exact submission deadline / team size — not specified in the task brief (PID §6 assumes a short, small-team window; adjust if this is wrong)
- Whether evaluators expect all ~13 MSMARCO-XI languages indexed, or a representative subset is acceptable (this PRD recommends a subset for scope reasons — worth confirming if possible)
- Whether "P100" means the true max latency observed, or the 100th-percentile-as-in-max convention (assumed: max observed value in the sample)

## 13. Success Metrics (for self-evaluation before submitting)

- Recall@5 improvement of the winning chunking strategy over the passage-native baseline (quantified, not asserted)
- Retrieval-stage P50/P70/P100 reported against the 200ms budget, with the interpretation stated
- Guardrail probe set: 100% correct refuse/answer behavior on the constructed test cases
- Zero ungrounded answers slipping through in a spot-check of the demo run
