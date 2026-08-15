# System Design Document (SDD)
## Voice-Enabled RAG System — HH Goa 2026, Shortlisting Task 2

**Companion docs:** `PID_Voice_RAG.md` (scope/timeline), `PRD_Voice_RAG.md` (requirements/architecture overview)
**This doc answers:** how the system is actually built internally — components, sequence flows, data design, error handling, design patterns.

---

## 1. Purpose & Scope

The PRD defines *what* the pipeline must do and why. This SDD defines *how*: component boundaries, interfaces between them, what happens on each request (including failure paths), and the data structures that flow through the system. Anyone implementing from this doc should be able to build each component independently against a stable interface.

## 2. Design Goals & Constraints

- **Latency-sensitive by construction** — every component boundary is a place work could be parallelized or cut; design decisions below favor in-process calls over network hops wherever the retrieval-stage 200ms budget is at stake (per PRD §8).
- **Swappable providers** — STT and generation are both external APIs chosen partly on judgment calls (Sarvam over ElevenLabs, a fast-inference LLM). The design isolates both behind adapter interfaces so a provider swap doesn't ripple through the system.
- **Guardrails as pipeline stages, not a bolted-on filter** — refusal is a first-class outcome of the pipeline, not an exception path.
- **Every stage individually testable** — chunking strategies, retrieval, and generation must be evaluable in isolation (recall@k for retrieval; groundedness rate for generation) without running the full voice pipeline each time.

## 3. High-Level Component Diagram

```
                        ┌─────────────────────────────────────────┐
                        │              Orchestrator                │
                        │   (state machine, retries, logging)       │
                        └───────────────┬───────────────────────────┘
                                        │
      ┌─────────────┬───────────────────┼───────────────────┬─────────────┐
      ▼             ▼                   ▼                   ▼             ▼
 ┌─────────┐  ┌────────────┐  ┌───────────────────┐  ┌────────────┐  ┌────────────┐
 │  STT     │  │  Input     │  │ Retrieval Subsystem │  │ Generation │  │  Output    │
 │  Adapter │  │  Guardrail │  │ (chunker + index +  │  │  Service   │  │  Guardrail │
 │ (Sarvam) │  │            │  │  hybrid + rerank)    │  │            │  │(groundedness)│
 └─────────┘  └────────────┘  └───────────────────┘  └────────────┘  └────────────┘
                                        │
                              ┌───────────────────┐
                              │ Offline: Corpus    │
                              │ Preprocessing +     │
                              │ Index Build          │
                              │ (MSMARCO-XI → chunks │
                              │  → embeddings → FAISS)│
                              └───────────────────┘

              Cross-cutting: Logging/Latency Instrumentation Service (every component reports in/out timestamps here)
```

The **Corpus Preprocessing + Index Build** path is offline/batch — it runs once (or on corpus update), not per-request. Everything else is the online/per-request path.

## 4. Component Design

### 4.1 STT Adapter

**Responsibility:** wrap the Sarvam Saaras v3 REST endpoint behind a stable interface so the rest of the system never touches provider-specific request/response shapes.

```python
class STTAdapter(Protocol):
    def transcribe(self, audio_bytes: bytes) -> TranscriptResult: ...

class SarvamSTTAdapter:
    def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        # POST to Sarvam /speech-to-text, mode="transcribe"
        # maps response -> TranscriptResult(transcript, language_code, confidence)
        ...
```

Designed as a `Protocol`/interface specifically so an `ElevenLabsSTTAdapter` (or a mock, for testing) can be substituted without touching the orchestrator.

### 4.2 Input Guardrail

**Responsibility:** first checkpoint after transcription. Two checks, run in sequence, short-circuiting on the first failure:

1. **Confidence check** — reject if STT word-level confidence is below threshold → returns `refused=True, reason="low_confidence"`, orchestrator responds "please repeat."
2. **Safety/off-topic check** — a lightweight classifier (or moderation API call) over the transcript text. Off-topic detection specifically compares the query embedding against a precomputed corpus-topic centroid (or small set of cluster centroids) computed once at index-build time — this reuses the same embedding call needed for retrieval, so it's not a second latency hit if ordered correctly (see §5.2).

### 4.3 Chunking & Indexing Subsystem

This is the component the PRD's "vast chunking" requirement lives in. Designed around a **Strategy pattern**: each chunking approach implements a common interface, so strategies can be built, evaluated, and swapped independently.

```python
class ChunkingStrategy(Protocol):
    def chunk(self, passage: Passage) -> list[Chunk]: ...

class PassageNativeStrategy: ...      # no-op splitter
class FixedWindowStrategy: ...        # token window + overlap
class SemanticBreakpointStrategy: ... # embedding-similarity breakpoints
class SentenceWindowStrategy: ...     # small-to-big
class HierarchicalStrategy: ...       # parent-child promotion
```

An `IndexBuilder` takes a chosen `ChunkingStrategy`, runs it over the loaded MSMARCO-XI passages, attaches metadata (`source_lang`, `target_lang`, `strategy` tag), embeds each chunk, and writes to the vector index. Because the strategy is injected, **the same `IndexBuilder` produces a separate index per strategy** — this is what makes the recall@k comparison in the PRD possible: build N indices, run the same eval query set against each, compare.

At retrieval time, the `RetrievalService` wraps:
- **Dense search** against the chosen FAISS index
- **Sparse search** (BM25 over the same chunk set)
- **Fusion** (reciprocal rank fusion of the two ranked lists)
- **Rerank** (cross-encoder over the fused top-N, e.g. top-20 → top-5)

```python
class RetrievalService:
    def retrieve(self, query_embedding, query_text, language_filter=None) -> RetrievalResult:
        dense_hits = self.vector_index.search(query_embedding, k=20, filter=language_filter)
        sparse_hits = self.bm25_index.search(query_text, k=20)
        fused = reciprocal_rank_fusion(dense_hits, sparse_hits)
        reranked = self.reranker.rerank(query_text, fused[:20], top_k=5)
        return RetrievalResult(chunks=reranked, ...)
```

### 4.4 Generation Service

**Responsibility:** given the query and the top-k reranked chunks, produce a citation-grounded answer.

```python
class GenerationService:
    def generate(self, query: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        prompt = build_grounded_prompt(query, chunks)  # forces citation, forbids uncited claims
        stream = self.llm_client.stream(prompt)
        # time-to-first-token captured here for latency reporting
        ...
```

Provider is also behind an adapter (`LLMAdapter`) for the same swap-without-ripple reason as STT — matters if the primary model times out and a fallback (smaller/faster) model needs to take over mid-project.

### 4.5 Output Guardrail (Groundedness Check)

**Responsibility:** verify the generated answer is actually supported by the cited chunks before it reaches the user.

```python
class GroundednessChecker:
    def check(self, answer: str, cited_chunks: list[RetrievedChunk]) -> GroundednessResult:
        # per claim/sentence in answer: NLI entailment check against cited chunk text
        # OR: lexical/semantic overlap threshold as a cheaper proxy
        ...
```

On failure: either **regenerate once** with an explicit "stick strictly to the provided context" instruction, or **refuse** if a second attempt also fails. This cap (max 1 regeneration attempt) exists specifically so a stubborn hallucination doesn't blow the latency budget by looping.

### 4.6 Orchestrator (Harness)

**Responsibility:** owns the sequence in §3, enforces retries/fallbacks, and is the single place that logs stage timestamps.

Designed as an explicit sequence of typed steps rather than a single monolithic function — each step takes a typed input, returns a typed output or a `Refusal`, and the orchestrator checks for `Refusal` after every step to short-circuit early (no point running retrieval if the input guardrail already rejected the query).

```python
class Orchestrator:
    def handle_voice_query(self, audio_bytes: bytes) -> PipelineResult:
        with self.timed("stt"):
            transcript = self.stt.transcribe(audio_bytes)
        if refusal := self.input_guardrail.check(transcript):
            return refusal

        with self.timed("embed"):
            query_emb = self.embedder.embed(transcript.transcript)

        with self.timed("retrieval"):
            retrieval = self.retry(lambda: self.retrieval.retrieve(query_emb, transcript.transcript))
        if refusal := self.retrieval_confidence_gate(retrieval):
            return refusal

        with self.timed("generation"):
            generation = self.retry(lambda: self.generation.generate(transcript.transcript, retrieval.chunks),
                                     fallback=self.fallback_generation)

        with self.timed("groundedness_check"):
            grounded = self.output_guardrail.check(generation.answer, retrieval.chunks)
        if not grounded.passed:
            generation = self.regenerate_or_refuse(...)

        return PipelineResult(answer=generation, latencies=self.collected_timings)
```

`self.retry(...)` wraps a call with exponential backoff (e.g. 2 attempts, 100ms/300ms backoff) and an optional `fallback` callable invoked if all retries are exhausted.

### 4.7 Logging & Latency Instrumentation

Every `self.timed(stage_name)` context manager in the orchestrator writes a structured log line: `{request_id, stage, start_ts, end_ts, duration_ms}`. This is the raw data the PRD's P50/P70/P100 report is computed from — no separate instrumentation needed, it falls out of the orchestrator design directly.

## 5. Sequence Diagrams

### 5.1 Happy Path

```
User          Orchestrator      STT        InputGuard   Retrieval    Generation   OutputGuard
 │  voice query    │              │             │            │             │             │
 │────────────────►│              │             │            │             │             │
 │                 │─transcribe──►│             │            │             │             │
 │                 │◄─transcript──│             │            │             │             │
 │                 │──check───────────────────►│            │             │             │
 │                 │◄─pass─────────────────────│            │             │             │
 │                 │──retrieve─────────────────────────────►│             │             │
 │                 │◄─chunks────────────────────────────────│             │             │
 │                 │──generate(query, chunks)────────────────────────────►│             │
 │                 │◄─answer, citations──────────────────────────────────│             │
 │                 │──check groundedness──────────────────────────────────────────────►│
 │                 │◄─grounded=True────────────────────────────────────────────────────│
 │◄─answer─────────│              │             │            │             │             │
```

### 5.2 Off-Topic Refusal Path

Input guardrail's off-topic check reuses the query embedding rather than triggering a second embedding call — the embedding step is moved *before* the guardrail check specifically to enable this reuse:

```
User → Orchestrator → STT → [embed once] → InputGuardrail (off-topic check using embedding)
                                                   │
                                          fails similarity threshold
                                                   │
                                                   ▼
                                    Orchestrator ──► User: "outside my knowledge domain"
                                    (Retrieval, Generation never invoked)
```

### 5.3 Retry / Fallback Path

```
Orchestrator ──generate──► Generation (primary LLM)
                               │  timeout / error
                               ▼
                    retry #1 (100ms backoff) ──► timeout again
                               ▼
                    retry #2 (300ms backoff) ──► timeout again
                               ▼
                    fallback: smaller/faster model invoked
                               ▼
                    Orchestrator ──► answer (flagged internally as fallback-generated, for latency analysis)
```

## 6. Data Design

### 6.1 Vector Index Chunk Schema

| Field | Type | Notes |
|---|---|---|
| `chunk_id` | string | stable ID, `{passage_id}_{strategy}_{index}` |
| `text` | string | the chunk content |
| `embedding` | float[] | dense vector, dimension per chosen embedding model |
| `source_lang` | string | for language-filtered retrieval |
| `target_lang` | string | translation provenance |
| `strategy` | string | which chunking strategy produced this chunk — enables per-strategy index comparison |
| `parent_id` | string \| null | set for hierarchical/sentence-window strategies |

### 6.2 Inter-Stage Message Schemas

Defined in the PRD (§10) — `TranscriptResult`, `RetrievedChunk`, `RetrievalResult`, `GenerationResult`. This SDD adds the guardrail-specific types:

```python
class Refusal(BaseModel):
    reason: Literal["low_confidence", "off_topic", "unsafe", "insufficient_context", "ungrounded"]
    message: str  # user-facing refusal text

class GroundednessResult(BaseModel):
    passed: bool
    unsupported_claims: list[str]  # for debugging/logging, not shown to user
```

### 6.3 Corpus Preprocessing Pipeline (offline)

```
Load MSMARCO-XI (chosen language subset)
    → filter rows by translation-meta confidence (drop low-confidence translated rows)
    → for each ChunkingStrategy in [strategies to compare]:
          build chunks → embed → write to strategy-specific FAISS index + BM25 index
    → run eval query set against each index → record recall@5 / MRR
    → select winning strategy → this becomes the index the online path queries
```

## 7. Error Handling & Recovery Design

| Failure mode | Detection | Recovery |
|---|---|---|
| STT API timeout/error | HTTP error/timeout from adapter | Retry (2x, backoff); if exhausted, refuse with "couldn't process audio" |
| STT low confidence | confidence field below threshold | Refuse, ask user to repeat — no retry (repeating the same bad audio won't help) |
| Embedding call failure | exception from embedder | Retry once; if exhausted, refuse — nothing downstream can proceed without it |
| Vector DB search failure | exception from FAISS/BM25 call | Retry once (transient); persistent failure is a hard fail — log and refuse |
| Reranker timeout | latency budget exceeded mid-call | Fall back to fused dense+sparse ranking without reranking, flagged in logs |
| Generation timeout/error | no response within budget | Retry with backoff; exhausted → fallback smaller model; both fail → refuse |
| Groundedness check fails | unsupported claims detected | Regenerate once with stricter prompt; still fails → refuse rather than surface |

## 8. Design Patterns Used

- **Strategy** — chunking strategies (§4.3), interchangeable without touching the `IndexBuilder`.
- **Adapter** — STT and LLM providers (§4.1, §4.4), isolates provider-specific API shapes.
- **Chain of Responsibility** — input guardrail checks run in sequence, each able to short-circuit (§4.2).
- **Circuit breaker / fallback** — generation and reranking degrade gracefully rather than hard-failing (§7).

## 9. Testability & Evaluation Hooks

- Retrieval is testable standalone: given a query and a chosen index, assert against MSMARCO-XI's gold passages for recall@k — no orchestrator or STT needed.
- Guardrails are testable standalone: the probe query set from PID deliverable #4 can be run directly against `InputGuardrail`/`OutputGuardrail` without invoking STT or generation.
- Latency data requires no separate test harness — it's a byproduct of the orchestrator's `self.timed(...)` instrumentation on every real or test run.

## 10. Design Trade-offs

- **In-process FAISS over a networked vector DB** — faster, but means the index must fit in memory and doesn't scale past a single process. Acceptable for hackathon scope; flagged as the first thing to change if this went to production (see TAD §12).
- **Max one regeneration attempt on groundedness failure** — protects the latency budget at the cost of occasionally refusing an answerable query that just needed a second, better-grounded attempt. Chosen deliberately over unbounded retry loops.
- **Guardrail checks are threshold-based, not ML-classifier-heavy** — faster and simpler to reason about within the timeline, at the cost of being less nuanced than a trained classifier would be. Acceptable given PID's non-goal of production-grade infra.

---
*See `TAD_Voice_RAG.md` for deployment architecture, technology stack specifics, and infrastructure/observability details.*
