# Technical Architecture Document (TAD)
## Voice-Enabled RAG System — HH Goa 2026, Shortlisting Task 2

**Companion docs:** `PID_Voice_RAG.md` (scope/timeline), `PRD_Voice_RAG.md` (requirements), `SDD_Voice_RAG.md` (component/data design)
**This doc answers:** what it's built on, how it's deployed, and how it's operated.

---

## 1. Purpose & Scope

Where the SDD specifies component-level design, this TAD specifies the concrete technology choices, deployment shape, third-party integration details, and operational concerns (config, security, observability) needed to actually stand the system up.

## 2. Architecture Style

**Modular monolith, single process, in-process components.** Not microservices.

This is a deliberate call, not a default: the retrieval-stage latency budget (PRD §8) is tight enough that inter-service network hops between, say, a chunking service and a retrieval service would eat the budget for no benefit at this scale. Every component in the SDD's diagram (§3) runs as an in-process module inside one FastAPI application; only genuinely external dependencies (STT provider, generation provider) cross a network boundary. §12 covers what changes if this needs to scale past a single process later.

## 3. Deployment View

```
┌───────────────────────────────────────────────────────────┐
│                     Single App Process                     │
│                      (FastAPI, Python)                      │
│                                                               │
│   ┌─────────────┐  ┌───────────────┐  ┌──────────────────┐ │
│   │ Orchestrator │  │ FAISS index    │  │ BM25 index        │ │
│   │              │  │ (in-memory)    │  │ (in-memory)        │ │
│   └─────────────┘  └───────────────┘  └──────────────────┘ │
│                                                               │
└───────────────┬───────────────────────────────┬─────────────┘
                │                               │
                ▼                               ▼
      ┌──────────────────┐            ┌──────────────────────┐
      │ Sarvam STT API     │            │ Generation Provider    │
      │ (external, HTTPS)  │            │ (external, HTTPS,      │
      │                    │            │  streaming)              │
      └──────────────────┘            └──────────────────────┘

                ▲
                │  audio (mic capture)
      ┌──────────────────┐
      │ React demo front   │
      │ end (Vite)          │
      └──────────────────┘
```

For the hackathon demo, this runs as a single local process (or one container) — no load balancer, no multi-node deployment. The FAISS/BM25 indices are built offline (SDD §6.3) and loaded into memory at process startup.

## 4. Technology Stack

| Layer | Choice | Rationale |
|---|---|---|
| Core language | Python 3.11+ | Ecosystem fit for embeddings/vector search/rerankers (SDD §4.3) |
| API framework | FastAPI | Async support (matters for I/O-bound STT/LLM calls), Pydantic-native |
| Schema validation | Pydantic v2 | Backs every inter-stage contract in SDD §6.2 |
| Vector index | FAISS (`faiss-cpu`) | In-memory, no network hop, fits the latency budget |
| Sparse index | `rank_bm25` (or Elasticsearch if already available) | Cheap to stand up in-process for hackathon scale |
| Embedding model | Multilingual E5 (or LaBSE-class) via `sentence-transformers` | Genuinely multilingual — required given MSMARCO-XI's language spread (PRD §5) |
| Reranker | Cross-encoder (e.g. `bge-reranker-base` or multilingual equivalent) | Reranks fused top-N before generation |
| STT | Sarvam Saaras v3 (REST) | Rationale in PRD §4.1 |
| Generation | Sarvam-30B or a Groq-hosted fast open model | Speed-prioritized per PRD §6 |
| Orchestration | Hand-rolled typed pipeline (or LangGraph if preferred) | SDD §4.6 — the design is framework-agnostic |
| Frontend | React + Vite | Matches existing familiarity; minimal single-page demo |
| Packaging | Docker (optional) | Reproducible submission environment |

## 5. Repository Structure

```
voice-rag/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── orchestrator.py          # SDD §4.6
│   ├── adapters/
│   │   ├── stt_sarvam.py        # SDD §4.1
│   │   └── llm_client.py        # SDD §4.4
│   ├── guardrails/
│   │   ├── input_guardrail.py   # SDD §4.2
│   │   └── output_guardrail.py  # SDD §4.5
│   ├── retrieval/
│   │   ├── chunking/            # Strategy implementations, SDD §4.3
│   │   │   ├── base.py
│   │   │   ├── passage_native.py
│   │   │   ├── fixed_window.py
│   │   │   ├── semantic.py
│   │   │   ├── sentence_window.py
│   │   │   └── hierarchical.py
│   │   ├── index_builder.py
│   │   ├── retrieval_service.py
│   │   └── reranker.py
│   ├── generation/
│   │   └── generation_service.py
│   └── schemas/                 # Pydantic models, SDD §6.2
├── scripts/
│   ├── build_index.py           # offline corpus preprocessing, SDD §6.3
│   └── evaluate_retrieval.py    # recall@k / MRR per strategy
├── eval/
│   ├── probe_queries.json       # guardrail test set, PID deliverable #4
│   └── latency_report.py        # P50/P70/P100 computation, PRD §8
├── frontend/                    # React + Vite demo
├── tests/
├── .env.example
├── requirements.txt / pyproject.toml
└── README.md
```

## 6. Third-Party Integration Details

### 6.1 Sarvam Speech-to-Text

- **Endpoint:** REST `/speech-to-text` (synchronous, for files under 30s — matches single-utterance voice queries; use the Realtime API instead if streaming mic input rather than discrete recordings)
- **Model:** `saaras:v3`, `mode="transcribe"`
- **Auth:** API subscription key in request header (`api-subscription-key`), obtained from Sarvam's dashboard
- **Response fields consumed:** transcript text, detected `language_code`, word-level timestamps/confidence
- **Rate limits:** tier-dependent — check current plan limits before load-testing the latency eval query set to avoid throttling skewing the numbers

### 6.2 Generation Provider

- **Auth:** API key, loaded from environment, never committed
- **Mode:** streaming enabled — required to capture time-to-first-token (PRD §8, SDD §4.4)
- **Timeout:** set explicitly (e.g. 3–5s) so the orchestrator's retry/fallback logic (SDD §7) actually triggers rather than hanging

### 6.3 Embedding Model

- Run **locally** via `sentence-transformers`, not as an API call — this avoids a network round trip on every query and keeps the retrieval-stage latency budget achievable, per the in-process design rationale in §2.

## 7. Environment & Configuration Management

- All API keys (Sarvam, generation provider) loaded from environment variables via `.env` (local dev) — `.env.example` committed, `.env` gitignored.
- Config surface: embedding model name, chosen chunking strategy (once selected), retrieval `top_k`, rerank `top_k`, latency timeout thresholds, guardrail similarity thresholds — all externalized so tuning doesn't require code changes.

## 8. Performance & Scalability Architecture

- **In-memory indices** (§3) eliminate the vector-DB network hop — the single biggest lever for hitting the retrieval-stage 200ms budget.
- **Async I/O** in FastAPI for the STT and generation calls (both external, both I/O-bound) — lets the process handle concurrent demo requests without blocking on a single slow external call.
- **Embedding cache** (simple in-memory LRU keyed on normalized query text) — cheap win if the latency eval query set has any repeated queries, and harmless otherwise.
- **No horizontal scaling for this scope** — a single process comfortably serves a hackathon demo and the latency eval run; see §12 for what changes if this needs to serve real concurrent traffic.

## 9. Observability

- **Structured logs**, one line per stage per request: `{request_id, stage, start_ts, end_ts, duration_ms}` — as designed in SDD §4.7, written to a local JSONL file (or stdout, captured by whatever runs the eval script).
- `request_id` (a UUID generated at the top of `handle_voice_query`) ties all stage logs for one request together — needed to reconstruct per-request timelines, not just per-stage aggregates.
- `eval/latency_report.py` reads the JSONL log, groups by stage and request, computes P50/P70/P100 — this is the script that produces the PRD §8 deliverable table. Keep it simple (pandas `.quantile()` is enough); no need for a dashboarding tool at this scope.
- Guardrail refusals are logged with their `reason` field (SDD §6.2) specifically so the probe-query evaluation (PID deliverable #4) can be reconstructed from logs rather than manually re-run each time.

## 10. Security Considerations

- API keys never hardcoded or committed — environment variables only (§7).
- Transcribed queries pass through the input guardrail's safety check (SDD §4.2) before touching retrieval or generation — untrusted voice input is not assumed safe just because it came from a mic rather than a text box.
- No persistence of raw audio or transcripts beyond what's needed for the current request/logging — this is a demo system, not a data-collection pipeline, and MSMARCO-XI's own content is the only corpus, not user data.
- If deployed anywhere reachable outside localhost for the demo, put basic rate limiting on the API endpoint — a public voice endpoint without limits is an easy way to burn through STT/generation API credits.

## 11. Local Dev / Build Setup

```bash
# offline: build the index once
python scripts/build_index.py --languages hi,ta,en --strategy sentence_window

# evaluate chunking strategies against gold passages
python scripts/evaluate_retrieval.py --strategies passage_native,fixed_window,semantic,sentence_window

# run the API
uvicorn app.main:app --reload

# run the latency eval sweep
python eval/latency_report.py --queries eval/latency_queries.json

# frontend
cd frontend && npm install && npm run dev
```

Optional `docker-compose.yml` bundling the API and frontend is worth adding only if the submission format benefits from a one-command reviewer setup — not essential for the deliverables themselves.

## 12. Known Trade-offs & Future Scaling Path

Documented here so it's clear these are scoped decisions, not oversights:

| Current (hackathon scope) | Production alternative | Why deferred |
|---|---|---|
| In-memory FAISS, single process | Qdrant/Weaviate, networked, horizontally scalable | Adds latency + ops overhead not justified at this scale (PRD §5) |
| Local embedding model | Managed embedding API with autoscaling | Local avoids per-query network latency, which matters more here than throughput at scale |
| Threshold-based guardrails | Trained classifier for off-topic/safety detection | Faster to build and reason about within the timeline (SDD §10) |
| Single-process deployment | Multi-instance behind a load balancer, async job queue for STT | No concurrent-user requirement at this stage |
| Local JSONL logging | Centralized observability stack (e.g. structured logging → a metrics backend) | Overkill for a single eval run and a demo |

This table doubles as a reasonable answer if asked "how would this scale" during evaluation — the constraints were scoped deliberately against the task's actual requirements, not accidentally missed.
