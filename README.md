# EchoRAG — Voice-First Multilingual RAG

EchoRAG is a voice-first Retrieval-Augmented Generation system designed to turn spoken questions into grounded, cited answers across Indian languages and English.

## Why it stands out

- Voice and text input in one workflow
- Multilingual speech and retrieval pipeline
- LanceDB vector search with multiple chunking strategies
- Grounded answers with source chunk citations
- Guardrails for prompt injection and answer groundedness
- Retrieval evaluation and latency benchmarking

## Architecture

- Frontend: React interface
- API: FastAPI
- Speech: Whisper/Sarvam-compatible adapters
- Retrieval: multilingual embeddings + LanceDB
- Generation: configurable LLM adapters
- Operations: Docker Compose, health checks, benchmarks

## Run locally

Configure variables in .env.example, install dependencies, then run: python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

Containerized option: docker-compose up --build -d

## Evaluate retrieval

Run: python benchmark.py --iterations 15 --delay 0.3

## Project context

Built for the #RAGInGoa initiative, this project explores multilingual voice interfaces that make knowledge systems more accessible while keeping answers verifiable.

## Author

Harshit Sharma — https://github.com/sharmaharshit1661-web