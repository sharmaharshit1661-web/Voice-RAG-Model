# Project Initiation Document (PID)
## HH Goa 2026 — Shortlisting Task 2: Voice-Enabled RAG System

**Document owner:** Harshit Sharma
**Status:** Draft for build
**Companion doc:** `PRD_Voice_RAG.md` (system-level requirements and architecture)

---

## 1. Project Overview

Build and submit a voice-enabled Retrieval-Augmented Generation (RAG) pipeline: a spoken query is transcribed, matched against a chunked/indexed corpus drawn from the AI4Bharat **MSMARCO-XI** dataset, and answered by a generation model grounded in the retrieved passages — with latency measurement and guardrails as first-class deliverables, not afterthoughts.

This is a **shortlisting task**, which changes what "done" means relative to a production project: the evaluators are looking for engineering judgment (chunking strategy depth, honest latency reporting, real guardrails) more than a polished product. The PID below is scoped accordingly — lean, deadline-aware, and biased toward a working end-to-end demo over any single component being gold-plated.

## 2. Objectives

1. Ship a working voice-in → answer-out pipeline, not a text-only RAG with a voice widget bolted on.
2. Demonstrate genuine chunking/retrieval design thinking — multiple strategies compared, not one fixed-size splitter.
3. Hit (or transparently report against) the 200ms latency target, with real P50/P70/P100 numbers across a meaningful query set.
4. Wrap the model in an actual harness: structured I/O, retries, error recovery — visible in the code, not just claimed in the writeup.
5. Show the system refusing to answer when it should — off-topic, unsafe, or ungrounded queries are handled explicitly.

## 3. Scope

**In scope**
- STT integration (Sarvam — see PRD §4.1 for rationale)
- Multi-strategy chunking/indexing pipeline over MSMARCO-XI
- Vector DB retrieval (+ hybrid/rerank layer)
- Grounded answer generation
- Guardrail layer (off-topic, unsafe input, hallucination/groundedness)
- Orchestration harness with retries and structured I/O
- Latency instrumentation and P50/P70/P100 reporting
- Demo interface (minimal — CLI or a thin React front end) to actually exercise voice input end to end

**Out of scope (for this shortlisting round)**
- Multi-turn conversation / memory across queries
- Production auth, billing, multi-tenant infra
- Full 13-language UI polish (functional multilingual retrieval is required; localized UI copy is not)
- Fine-tuning any model — use off-the-shelf APIs/models

## 4. Deliverables

| # | Deliverable | Notes |
|---|---|---|
| 1 | Working pipeline (code repo) | Voice → STT → retrieval → generation → guardrails, runnable end to end |
| 2 | Chunking/indexing writeup | Strategies tried, comparison rationale, what was chosen and why |
| 3 | Latency report | P50/P70/P100 across a sampled query set, per-stage breakdown |
| 4 | Guardrail test log | Set of off-topic/unsafe/ungrounded probe queries + system behavior on each |
| 5 | Architecture note | Harness design — retries, structured schemas, failure handling |
| 6 | Short demo (video or live) | Voice query in, grounded answer out |

## 5. Success Criteria

- [ ] Pipeline runs end to end on a fresh clone with documented setup steps
- [ ] At least 3 distinct chunking/retrieval strategies implemented and compared (not just described)
- [ ] Latency numbers are measured, not estimated — real logs, real percentiles, sample size stated
- [ ] Harness has visible retry/error-handling logic and structured (schema-validated) I/O between stages
- [ ] Guardrails demonstrably refuse at least: an off-topic query, an unsafe/inappropriate query, and a query where retrieval confidence is too low to answer
- [ ] Every generated answer is traceable to specific retrieved passages (citations, not just prose)

## 6. Assumptions & Constraints

- **Team size / timeline unspecified** in the task brief — this PID assumes a solo or 2–3 person team working against a short (few-day) hackathon-shortlisting window. Adjust the milestone dates in §8 to your actual deadline; the phase *order* shouldn't need to change.
- **The 200ms target is aggressive and ambiguous** about what it includes. Read literally ("chunking + vector DB retrieval + everything through to final output"), it plausibly covers generation too, which is very hard to hit end-to-end with an LLM call in the loop. This PID's working assumption (detailed in the PRD's latency section) is: **retrieval-side (chunking + embedding + vector search + rerank) is the hard 200ms budget**; generation is reported separately with time-to-first-token as the headline number, and both are shown transparently rather than fudged. This is a defensible reading, but it's worth flagging in the submission writeup so evaluators know it was a deliberate interpretation, not an oversight.
- STT round-trip time (network + audio duration) is inherently outside the retrieval/generation loop and will be reported as its own stage, not hidden inside the 200ms figure.
- Dataset access assumes standard `datasets` library usage against the public Hugging Face repo; no special licensing steps expected (MIT-licensed sibling dataset IndicMSMARCO confirms this lineage).

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| 200ms target genuinely unreachable end-to-end with LLM generation in the loop | High | Medium | Split and report latency by stage (see assumption above); use a fast/streamed generation model; be transparent in the writeup rather than silently excluding stages |
| Multilingual retrieval quality is weak if embedding model isn't actually multilingual-capable | Medium | High | Use a proven multilingual embedding model (e.g. multilingual-E5 or LaBSE class); validate recall against MSMARCO-XI's provided gold passages before building on top |
| Guardrails are too aggressive and refuse valid answerable queries, or too weak and hallucinate confidently | Medium | High | Build the guardrail test log (deliverable #4) early and iterate against it, not as a final pass |
| STT accuracy on code-mixed/accented Indic speech degrades retrieval upstream | Medium | Medium | Sarvam is explicitly trained for code-mixed Indic speech (1M+ hrs); still worth testing a few code-mixed probe queries specifically |
| Time runs out before the harness/guardrail layer is built, leaving only a bare retrieval demo | Medium | High | Build in the phased order in §8 — harness and guardrails are phase 2/3, not a stretch goal bolted on last |

## 8. Milestones (adjust dates to your actual deadline)

| Phase | Focus | Exit condition |
|---|---|---|
| **Phase 0 — Setup** | Load MSMARCO-XI, pick languages to target, get Sarvam API key, stand up vector DB locally | Can embed and query a small sample end to end |
| **Phase 1 — Retrieval core** | Implement 3+ chunking strategies, index, compare retrieval quality against gold passages | Retrieval numbers (recall@k) recorded for each strategy; one chosen |
| **Phase 2 — Voice + generation** | Wire STT in, add generation with citation-grounded prompting | Spoken query → cited answer works on happy-path inputs |
| **Phase 3 — Harness + guardrails** | Add structured schemas, retries/fallback, off-topic/unsafe/groundedness checks | System refuses correctly on the probe query set |
| **Phase 4 — Latency + writeup** | Instrument every stage, run the sampled query set, compute P50/P70/P100, write up assumptions | Latency report + all deliverables in §4 complete |

## 9. Roles (if working with a team)

| Role | Responsibility |
|---|---|
| Retrieval owner | Chunking strategies, vector DB, embedding model choice, recall evaluation |
| Pipeline/harness owner | Orchestration, structured I/O, retries, error recovery, latency instrumentation |
| Guardrails owner | Off-topic/unsafe classification, groundedness checks, refusal logic, probe test set |
| Integration/demo owner | STT wiring, minimal front end, end-to-end demo assembly |

If solo, phases in §8 double as a personal task order rather than parallel workstreams.

---
*See `PRD_Voice_RAG.md` for the detailed system architecture, chunking strategy matrix, schema definitions, and latency measurement methodology.*
