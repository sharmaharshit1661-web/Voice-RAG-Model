
# Voice-Enabled RAG System

**HH Goa 2026 — Shortlisting Task 2**

A voice-enabled Retrieval-Augmented Generation pipeline: spoken queries are transcribed, matched against a chunked/indexed corpus drawn from the AI4Bharat **MSMARCO-XI** dataset, and answered by a generation model grounded in the retrieved passages — with latency measurement and guardrails as first-class deliverables.

## Architecture

```
[Mic Input] → [STT (Sarvam)] → [Input Guardrail] → [Query Embedding]
     → [Hybrid Retrieval: Dense + BM25 + RRF] → [Cross-Encoder Rerank]
     → [Retrieval Confidence Gate] → [Grounded Generation (Groq)]
     → [Groundedness Check] → [Cited Answer]
```

## Quick Start

### 1. Setup

```bash
# Clone and create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys (SARVAM_API_KEY, GROQ_API_KEY)
```

### 2. Download Dataset & Build Index

To download the AI4Bharat MSMARCO-XI dataset locally:

```bash
# Download specific languages (e.g. Hindi, Tamil, Telugu)
python scripts/download_dataset.py --languages hi,ta

# Download all 14 language splits
python scripts/download_dataset.py --languages all
```

To load and use the dataset in Python:

```python
from datasets import load_dataset

# Load directly from HuggingFace
ds = load_dataset("ai4bharat/MSMARCO-XI")

# Or load from local downloaded parquets
ds_local = load_dataset("parquet", data_files="data/corpus/msmarco_xi/**/*.parquet")
```

Or inspect dataset splits using the dataset CLI script:

```bash
python scripts/load_dataset.py --lang hi --max-samples 5
```

Build FAISS + BM25 indices from the dataset:

```bash
# Build with sample data (for quick testing)
python scripts/build_index.py --languages en --strategy sentence_window --max-passages 100

# Build with all strategies for comparison
python scripts/build_index.py --languages hi,ta,en --all-strategies --max-passages 1000
```

### 3. Run the API

```bash
uvicorn app.main:app --reload
```

### 4. Run the Frontend

```bash
cd frontend && npm install && npm run dev
```

### 5. Evaluate

```bash
# Compare chunking strategies
python scripts/evaluate_retrieval.py --strategies passage_native,fixed_window,semantic,sentence_window

# Generate latency report (after running queries)
python eval/latency_report.py
```

## Chunking Strategies

| Strategy | Description |
|---|---|
| **passage_native** | Index MSMARCO-XI passages as-is (baseline) |
| **fixed_window** | Token-window chunks (256 tokens, 50-token overlap) |
| **semantic** | Split on embedding-similarity breakpoints between sentences |
| **sentence_window** | Sentence-level retrieval with ±2 sentence context window |
| **hierarchical** | Parent-child chunks with auto-merge on multi-child hits |

## Guardrails

| Guardrail | Trigger | Behavior |
|---|---|---|
| Low confidence | STT confidence below threshold | "Please repeat" |
| Unsafe content | Content moderation keywords | Refuse before retrieval |
| Off-topic | Query embedding vs corpus centroid | "Outside my knowledge domain" |
| Insufficient context | Top retrieval score below threshold | "Not enough information" |
| Ungrounded | Post-generation groundedness check | Regenerate once or refuse |

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic v2
- **Vector Search:** FAISS (in-memory), BM25 (rank_bm25)
- **Embeddings:** Multilingual E5 (sentence-transformers)
- **Reranker:** BGE-reranker-base (cross-encoder)
- **STT:** Sarvam Saaras v3
- **Generation:** Groq (Llama 3.1 70B)
- **Frontend:** React + Vite

## Project Structure

```
voice-rag/
├── app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── orchestrator.py          # Pipeline harness
│   ├── config.py                # Settings from .env
│   ├── schemas/                 # Pydantic data contracts
│   ├── adapters/                # STT + LLM adapters
│   ├── guardrails/              # Input + output guardrails
│   ├── retrieval/               # Chunking, indexing, retrieval, reranking
│   └── generation/              # Grounded answer generation
├── scripts/
│   ├── build_index.py           # Offline index builder
│   └── evaluate_retrieval.py    # Recall@K / MRR evaluation
├── eval/
│   ├── probe_queries.json       # Guardrail test set
│   └── latency_report.py        # P50/P70/P100 computation
├── frontend/                    # React + Vite demo
├── requirements.txt
└── .env.example
```
