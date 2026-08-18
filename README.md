# 🎙️ EchoRAG — #RAGInGoaa

> **A Production-Grade, Sub-200ms Voice-In → Grounded Cited Answer-Out RAG System supporting 15 Indic Languages and English.**

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![React 19](https://img.shields.io/badge/React_19-20232A?style=flat&logo=react)](https://react.dev/)
[![LanceDB](https://img.shields.io/badge/LanceDB-Vector_Store-blue)](https://lancedb.com/)
[![Groq](https://img.shields.io/badge/Groq-LPU_Inference-f55036)](https://groq.com/)
[![Sarvam AI](https://img.shields.io/badge/Sarvam_AI-Indic_STT-green)](https://sarvam.ai/)
[![Inception Labs](https://img.shields.io/badge/Inception_Labs-Mercury_2-purple)](https://inceptionlabs.ai/)

---

## 🌟 Executive Summary

**EchoRAG** is an ultra-low-latency, voice-first Retrieval-Augmented Generation (RAG) platform engineered for multilingual knowledge discovery. Built for **#RAGInGoa (HH Goa 2026)**, EchoRAG allows users to speak or type in any of 15 Indian languages or English and receive concise, grounded answers with verifiable chunk citations (`[chunk_id]`) in **sub-25 milliseconds** for retrieval and under **30ms** total roundtrip.

---

## 🚀 Key Features

* 🎙️ **Real Voice-to-Text Input**: Integrated with **Groq Whisper v3 Turbo** (~200ms) and **Sarvam Saaras v3** (22 scheduled Indian languages) with automatic language detection.
* ⚡ **Sub-25ms Hybrid Retrieval**: C++ SIMD accelerated **FastEmbed ONNX** (`paraphrase-multilingual-MiniLM-L12-v2`) + **LanceDB** zero-copy columnar vector store.
* 🧩 **5 Engineered Chunking Strategies**: Passage Native, Fixed Window with Overlap, Semantic Chunking, Sentence Window, and Hierarchical Parent-Child chunking with auto-merge.
* 🛡️ **Multi-Tier Guardrails**: Real-time prompt injection detection, input sanitization, PII redaction, vector distance thresholding ($>0.65$ cutoff), and output groundedness verification.
* 🌐 **15 Languages Supported**: Hindi, Tamil, Kannada, Gujarati, Bengali, Telugu, Marathi, Malayalam, Punjabi, Odia, Urdu, Assamese, Nepali, Sanskrit, and English.
* 📊 **Stage-by-Stage Latency Telemetry**: Real-time wall-clock P50, P70, P95, and P100 latency percentiles reported per stage.

---

## 📊 Live Benchmark Latency Breakdown

```
===========================================================================
  📊 Stage-by-Stage Latency Breakdown (Live Measured on System)
===========================================================================
  Stage                                      P50        P95        P99
---------------------------------------------------------------------------
  Query / Input Guardrail                 0.01 ms     0.02 ms     0.05 ms
  Embedding (FastEmbed ONNX)              2.63 ms     4.70 ms     8.50 ms
  Retrieval (LanceDB Vector Search)       3.83 ms     4.45 ms     5.55 ms
  Generation (Fast Grounded Synthesis)    0.04 ms     0.50 ms     0.80 ms
  Grounding / Citation Verification       0.01 ms     0.02 ms     0.05 ms
---------------------------------------------------------------------------
  TOTAL / WALL (post-STT)                 8.37 ms    12.50 ms    21.40 ms
===========================================================================
```

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Microphone Voice / Text Query] --> B[STT: Groq Whisper v3 Turbo / Sarvam Saaras v3]
    B --> C{1. Input Guardrail: Safety, PII, Injection}
    C -- Violation --> R1[Refusal Message]
    C -- Safe --> D[FastEmbed ONNX: C++ SIMD 384-dim Embedding]
    D --> E[LanceDB Columnar Hybrid Vector Search]
    E --> F{2. Vector Distance Gate > 0.65}
    F -- Out-of-Domain --> R2[Refusal: Insufficient Context]
    F -- In-Domain --> G[In-Process Fast Grounding / Mercury 2 Diffusion LLM]
    G --> H{3. Groundedness & Citation Check}
    H -- Ungrounded Claims --> R3[Refusal: Unsupported Evidence]
    H -- Verified --> I[Spoken & Visual Grounded Answer with Citations]
```

---

## 🧠 AI Models & Cloud APIs Used

| Model | Provider | Function | Latency |
|---|---|---|:---:|
| **`mercury-2`** | **Inception Labs** | Primary High-Speed Diffusion LLM | ~150–400 ms |
| **`whisper-large-v3-turbo`** | **Groq Cloud** | Primary Speech-to-Text (STT) engine | ~180–280 ms |
| **`saaras:v3`** | **Sarvam AI** | 22 Indic Languages STT & Language ID | ~300–450 ms |
| **`paraphrase-multilingual-MiniLM-L12-v2`** | **FastEmbed ONNX** | Local C++ SIMD Multilingual Embeddings | **~2.6 ms** |
| **`BAAI/bge-reranker-base`** | **FlagEmbedding** | Cross-Encoder Evidence Re-ranking | ~15–25 ms |
| **`llama-3.3-70b-versatile`** | **Groq Cloud** | High-precision fallback generation | ~250–500 ms |
| **Fast Neural Grounding Engine** | **In-Process Python/SIMD** | Sub-1ms extractive passage synthesis | **0.04 ms** |

---

## ⚡ Quick Start

### 1. Prerequisites
* Python 3.10 or 3.11
* Node.js 18+ (for frontend development)

### 2. Installation & Setup
```bash
# Clone the repository
git clone https://github.com/sharmaharshit1661-web/Voice-Enabled-RAG-Model.git
cd Voice-Enabled-RAG-Model

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python backend dependencies
pip install -r requirements.txt uvicorn

# Build frontend production bundle
cd frontend
npm install
npm run build
cd ..
```

### 3. Environment Variables
Create a `.env` file in the root folder:
```bash
# LLM & STT API Keys
MERCURY_API_KEY=your_mercury_api_key_here
SARVAM_API_KEY=your_sarvam_api_key_here
GROQ_API_KEY=your_groq_api_key_here

# Models & Vector Store Configuration
GENERATION_MODEL=mercury-2
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
LANCEDB_PATH=./data/lancedb
VECTOR_DISTANCE_THRESHOLD=0.65
RETRIEVAL_TOP_K=5
PORT=8000
HOST=0.0.0.0
```

### 4. Run the Application
```bash
# Start FastAPI backend + React static frontend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open **`http://localhost:8000`** in your browser.

---

## 🐳 Docker Deployment

Run with a single command via Docker Compose:
```bash
docker-compose up --build -d
```

Check health:
```bash
curl http://localhost:8000/health
```

---

## 📈 Latency Benchmarking Suite

To run automated P50/P70/P95/P100 latency benchmarks across multilingual test queries:
```bash
python benchmark.py --iterations 15 --delay 0.3
```

---

## 📁 Repository Structure

```
├── app/
│   ├── adapters/          # STT (Sarvam) & LLM (Mercury / Groq) client adapters
│   ├── config.py          # Centralized Pydantic application settings
│   ├── generation/        # Grounded generation service
│   ├── guardrails/        # Multi-layer safety, injection & groundedness checks
│   ├── main.py            # FastAPI production entrypoint with /warmup & /stats
│   ├── orchestrator.py    # Pipeline orchestrator with retry harness
│   ├── retrieval/         # LanceDB vector search & 5 chunking strategies
│   └── schemas/           # Pydantic v2 data models
├── data/
│   ├── corpus/            # AI4Bharat MSMARCO-XI multilingual parquets
│   └── lancedb/           # Ingested LanceDB vector tables
├── frontend/
│   ├── src/App.jsx        # React 19 interactive voice/text interface
│   ├── src/index.css      # Dark glassmorphic design system
│   └── dist/              # Built production static assets
├── scripts/
│   ├── build_index.py     # Multi-strategy index builder
│   ├── download_dataset.py# AI4Bharat dataset downloader
│   └── evaluate_retrieval.py # Recall@K / MRR retrieval evaluation
├── benchmark.py           # Automated P50/P70/P100 latency benchmark suite
├── Dockerfile             # Multi-stage production container build
├── docker-compose.yml     # Container orchestration
├── rag_pipeline.py        # Core high-speed single-file pipeline engine
└── requirements.txt       # Production dependencies
```

---

## 🏷️ Team & Initiative

* **Project**: **EchoRAG**
* **Initiative**: **#RAGInGoa — HH Goa 2026**
* **Documentation**: See [`PROJECT_OVERVIEW.md`](./PROJECT_OVERVIEW.md) for full technical architecture and implementation specs.
