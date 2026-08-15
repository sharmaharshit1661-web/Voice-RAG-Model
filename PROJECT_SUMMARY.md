# 🎙️ Voice-Enabled Multilingual RAG System — Complete Project Architecture & Status

> **Target Audience / Purpose:** Comprehensive technical handover document for AI review (Claude / GPT), engineering teams, and project stakeholders detailing everything built, configured, and running in this repository.

---

## 1. Executive Summary

This repository contains an end-to-end, production-grade **Voice-Enabled Multilingual Retrieval-Augmented Generation (RAG) System**.

It allows users to ask questions via **Microphone Voice Recording** or **Text Input** in **15 Indic languages and English**, performs sub-millisecond local vector retrieval over an embedded knowledge base (10,700 chunks from the MSMARCO-XI dataset), applies multi-layered guardrails to prevent hallucination, and generates citation-grounded answers powered by Groq's high-speed Llama-3.3-70b model.

---

## 2. Core Technology Stack

| Layer | Technology | Role / Details |
|---|---|---|
| **Speech-to-Text (STT)** | **Sarvam AI (Saaras v3 / Saarika)** | Multilingual Indic speech transcription with automatic language identification. |
| **Embeddings** | **FastEmbed (ONNX Runtime)** | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (sub-5ms CPU vector encoding). |
| **Vector Store** | **LanceDB** | Columnar vector database storing 10,700 parent & child chunks with cosine similarity search. |
| **Sparse Retrieval (Modular)** | **BM25Okapi (`rank-bm25`)** | Lexical keyword retrieval for hybrid search with Reciprocal Rank Fusion (RRF). |
| **LLM Generation** | **Groq API (`llama-3.3-70b-versatile`)** | High-throughput sub-second JSON-structured generation with citation enforcement. |
| **Guardrails & Grounding** | **Custom Multi-Layer Guardrails** | Input policy sanitization, vector distance gate, and sentence-level lexical groundedness verification. |
| **Backend Framework** | **FastAPI + Uvicorn + Pydantic v2** | Async REST API with CORS, structured validation, and health/stats telemetry. |
| **Frontend UI** | **React 19 + Vite 8 (Vanilla CSS)** | Glassmorphism dark mode UI, live mic visualizer, stage loader, latency breakdown bar charts, and sample queries. |
| **Containerization** | **Docker & Docker Compose** | Multi-container setup for containerized deployment. |

---

## 3. End-to-End Request Lifecycle

```mermaid
flowchart TD
    A[User Voice Input in Browser] -->|WebM Audio base64| B[FastAPI /query/voice]
    B --> C[Sarvam AI STT API]
    C -->|Transcript + Language Code| D[Input Guardrail: Safety & Injection Check]
    
    E[User Text Input in Browser] -->|JSON Query| F[FastAPI /query/text]
    F --> D
    
    D -->|Passed| G[FastEmbed ONNX: Dense Embedding]
    G --> H[LanceDB Vector Search Top-K]
    H --> I[Distance Gate Guardrail Cosine Distance Check]
    
    I -->|Passed| J[Groq Llama-3.3-70b JSON Generation]
    J --> K[Output Guardrail: Sentence Groundedness & Citation Check]
    
    K -->|Passed| L[Return JSON: Answer + Citations + Latency Breakdown]
    
    D -->|Failed| M[Return Refusal Reason]
    I -->|Failed: Out-of-Domain| M
    K -->|Failed: Hallucination| M
```

---

## 4. Repository Structure & File-by-File Breakdown

```
Voice-Enabled RAG Model/
├── app/                          # Modular Backend Architecture
│   ├── __init__.py
│   ├── config.py                 # Pydantic BaseSettings loading .env configuration
│   ├── main.py                   # FastAPI server entry point (Routes: /health, /config, /query/*, /stats)
│   ├── orchestrator.py           # Pipeline harness with typed steps, latency context managers, retries
│   ├── adapters/
│   │   ├── __init__.py
│   │   ├── llm_client.py         # Groq Async client with streaming & TTFT tracking
│   │   └── stt_sarvam.py         # Sarvam Saaras STT client adapter + mock fallback
│   ├── generation/
│   │   ├── __init__.py
│   │   └── generation_service.py # Prompt builder enforcing strict [chunk_id] citations
│   ├── guardrails/
│   │   ├── __init__.py
│   │   ├── input_guardrail.py    # STT confidence, unsafe regex patterns, off-topic centroid gate
│   │   └── output_guardrail.py   # Post-generation sentence-level claim groundedness validator
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── index_builder.py      # FAISS + BM25 index generator with hierarchical auto-merging
│   │   ├── reranker.py           # Cross-encoder reranker interface (BGE-reranker-base)
│   │   ├── retrieval_service.py  # Hybrid Dense (FAISS) + Sparse (BM25) + RRF fusion service
│   │   └── chunking/             # 5 distinct chunking strategies (sentence-window, fixed, semantic, hierarchical, native)
│   └── schemas/
│       └── __init__.py           # Pydantic v2 data models for all stages (PipelineResult, RetrievedChunk, etc.)
│
├── frontend/                     # Modern React + Vite Frontend
│   ├── src/
│   │   ├── App.jsx               # Main React Application (Voice/Text toggle, latency bars, config panel, sample query chips)
│   │   ├── index.css             # Glassmorphism dark-theme CSS design system with micro-animations
│   │   └── main.jsx              # React 19 root mount
│   ├── public/                   # SVG icons and favicons
│   ├── index.html                # HTML5 entry with meta descriptions
│   ├── vite.config.js            # Vite build configuration with development API proxy (/query, /health, /config)
│   └── package.json              # Frontend dependencies (@vitejs/plugin-react, oxlint, etc.)
│
├── data/                         # Local Data Store (Git-ignored large binaries)
│   ├── corpus/msmarco_xi/        # 13 Indic language translated MS-MARCO Parquet datasets (~40 GB total)
│   ├── lancedb/                  # Live LanceDB columnar store with 10,700 indexed chunks
│   ├── indices/passage_native/   # FAISS index, BM25 pickle, centroid numpy array
│   ├── logs/                     # JSONL request latency logs (P50/P70/P100 telemetry)
│   └── output/                   # Audio output samples from TTS tests
│
├── scripts/                      # Utility & Data Pipeline Scripts
│   ├── download_dataset.py       # Downloads MSMARCO-XI Indic parquets from HuggingFace
│   ├── build_index.py            # Builds FAISS/BM25/LanceDB indices from corpus
│   ├── evaluate_retrieval.py     # Evaluates MRR@10, Recall@K across chunking strategies
│   ├── test_sarvam_tts.py        # Sarvam Bulbul v3 Text-to-Speech test utility
│   └── load_dataset.py           # PyArrow batch loader
│
├── training/                     # Advanced Voice Training Pipelines (TTS & Speech-to-Speech)
│   ├── s2s/                      # SeamlessM4T Speech-to-Speech fine-tuning configs & scripts
│   ├── tts/                      # F5-TTS and Matcha-TTS multilingual training scripts
│   ├── datasets/                 # Audio cleaners and Indic text normalizers
│   └── evaluation/               # S2S BLEU and TTS WER evaluators
│
├── rag_pipeline.py               # Complete standalone production pipeline with FastEmbed ONNX + LanceDB + Groq + STT
├── requirements.txt              # Complete Python dependency manifest
├── .env                          # Environment secrets (SARVAM_API_KEY, GROQ_API_KEY, model configs)
├── .env.example                  # Sanitized template for environment configuration
├── .gitignore                    # Robust gitignore excluding vector tables, logs, parquets, node_modules
├── Dockerfile                    # Container definition for Python API
├── docker-compose.yml            # Multi-service orchestrator for local deployment
└── benchmark.py                  # End-to-end benchmark measuring throughput & percentile latencies
```

---

## 5. API Endpoints Specification

| Endpoint | Method | Input Schema | Output Schema | Description |
|---|---|---|---|---|
| `/health` | `GET` | None | `{ status, index_ready, index_loaded, indexed_chunks, embedding_model, generation_model }` | Service health status and vector store row count. |
| `/config` | `GET` | None | `{ embedding_model, generation_model, reranker_model, active_chunking_strategy, retrieval_top_k, rerank_top_k, ... }` | Non-secret system parameters for the frontend sidebar. |
| `/query/text` | `POST` | `{ query: str, language: str, top_k: int }` | `PipelineResult` | Text query execution through embedding $\rightarrow$ vector search $\rightarrow$ Groq generation $\rightarrow$ groundedness check. |
| `/query/voice` | `POST` | `{ audio_base64: str, language_hint: str }` | `PipelineResult` | Full voice-to-answer pipeline: base64 audio $\rightarrow$ Sarvam STT transcription $\rightarrow$ RAG query. |
| `/stats` | `GET` | None | `{ [stage]: { percentiles: { P50, P70, P100 }, sample_count } }` | Live percentile latency analytics across all pipeline stages. |

---

## 6. Active Knowledge Base & Ingestion Details

- **Corpus**: `MSMARCO-XI` (HuggingFace Indic Multilingual dataset).
- **Ingested Table**: `rag_chunks` in `./data/lancedb`.
- **Chunk Count**: **10,700 rows** (5,025 Parent Context Chunks + 5,675 Child Retrieval Units).
- **Current Active Language in DB**: Hindi (`hi`).
- **Embedding Format**: 384-dimensional dense vectors generated via FastEmbed ONNX.
- **Available Raw Parquets in `data/corpus/msmarco_xi/train/`**:
  - `hintrain.parquet` (Hindi)
  - `tamtrain.parquet` (Tamil)
  - `bentrain.parquet` (Bengali)
  - `martrain.parquet` (Marathi)
  - `gujtrain.parquet` (Gujarati)
  - `kantrain.parquet` (Kannada)
  - `maltrain.parquet` (Malayalam)
  - `teletrain.parquet` / `urdtrain.parquet` (Telugu / Urdu)
  - `pantrain.parquet` (Punjabi)
  - `santrain.parquet` (Sanskrit)
  - `neptrain.parquet` (Nepali)
  - `oritrain.parquet` (Odia)
  - `asmtrain.parquet` (Assamese)

---

## 7. Guardrails & Safety Architecture

The system implements 3 distinct guardrail stages:

1. **Input Guardrail (`InputGuardrail`)**:
   - Rejects empty or sub-3-character inputs.
   - Regex scan for prompt injection attempts (`ignore previous instructions`, `jailbreak`, `<script>`).
   - Keyword filtering for unsafe/harmful topics.
   - PII pattern detection (emails, phone numbers, SSNs).

2. **Distance Gate Guardrail**:
   - Compares query embedding against retrieved chunk cosine distances.
   - If the best match distance exceeds `VECTOR_DISTANCE_THRESHOLD` (e.g. `0.65`), the system short-circuits with refusal `No relevant information found in the provided context` instead of passing off-topic context to the LLM.

3. **Output Groundedness Guardrail (`OutputGuardrail`)**:
   - Parses generated sentences from Groq.
   - Computes token overlap and named entity verification against cited passage text.
   - Refuses ungrounded responses where hallucinated claims lack supporting citations.

---

## 8. Current Working Status & Verification

1. **Backend Server**: Operational on port `8000` via `uvicorn app.main:app`.
2. **Frontend UI**: Operational on port `5173` with Vite proxy forwarding `/query`, `/health`, and `/config`.
3. **Voice Queries Tested**: Working end-to-end (Audio $\rightarrow$ Sarvam Saaras v3 STT $\rightarrow$ LanceDB $\rightarrow$ Groq Llama-3.3-70b).
4. **Git Repository**: Initialized, cleanly committed, and synchronized with remote:
   `https://github.com/sharmaharshit1661-web/Voice-Enabled-RAG-Model`

---

## 9. How to Run Locally

```bash
# 1. Start Backend API
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Start Frontend Dev Server (in a new terminal)
cd frontend
npm install
npm run dev

# 3. Access Web Interface
# Open http://localhost:5173 in browser (with microphone permissions enabled)
```
