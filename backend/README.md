# 🚀 EchoRAG — Standalone Backend

FastAPI + LanceDB + FastEmbed ONNX Multilingual Voice RAG backend service.

## 📦 What's Inside:
* `app/` — FastAPI application, adapters, schemas, and guardrails
* `rag_pipeline.py` — Core RAG engine with sub-25ms retrieval
* `data/lancedb/` — Pre-indexed multilingual vector table (4,162 chunks)
* `Dockerfile` — Lightweight (<480 MB) standalone production container
* `requirements.txt` — Slim production dependencies (no heavy PyTorch)

## 🐳 Quick Start (Local Docker):
```bash
docker build -t echorag-backend .
docker run -p 8000:8000 --env-file ../.env echorag-backend
```

## ☁️ Deploy to Render:
1. In Render Dashboard, click **New +** → **Web Service**
2. Connect your Git repository
3. Set **Root Directory** to: `backend`
4. Set **Runtime** to: `Docker`
5. Add Environment Variables:
   * `MERCURY_API_KEY`
   * `SARVAM_API_KEY`
   * `GROQ_API_KEY`
   * `VECTOR_DISTANCE_THRESHOLD`: `0.65`

## 🚂 Deploy to Railway:
1. In Railway, click **New Project** → **Deploy from GitHub repo**
2. In Settings, set **Root Directory** to `/backend`
3. Add your environment variables (`MERCURY_API_KEY`, `SARVAM_API_KEY`, `GROQ_API_KEY`)

## 🔍 Health Check:
```bash
curl http://localhost:8000/health
```
