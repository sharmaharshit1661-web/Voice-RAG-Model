# =============================================================================
# Stage 1: Build React 19 / Vite Frontend
# =============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci --prefer-offline --no-audit

COPY frontend/ ./
RUN npm run build

# =============================================================================
# Stage 2: Production Python Backend + Static UI
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (audio libs, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install SLIM production Python requirements (no PyTorch, no faiss, no datasets)
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Configure model caching paths
ENV FASTEMBED_CACHE_PATH=/app/models/fastembed_cache
ENV HF_HOME=/app/models/hf_home

# Pre-download FastEmbed ONNX model into cache during image build
RUN mkdir -p /app/models/fastembed_cache /app/models/hf_home && \
    python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/app/models/fastembed_cache')"

# Set offline mode AFTER model is downloaded and cached
ENV HF_HUB_OFFLINE=1

# Copy backend source code & LanceDB vector store data
COPY . .

# Copy built frontend assets from Stage 1
COPY --from=frontend-builder /frontend/dist ./frontend/dist

# Default port
EXPOSE 8000
ENV PORT=8000
ENV HOST=0.0.0.0

# Memory optimization for 512MB RAM deployments (Render free tier)
ENV ONNX_THREADS=1
ENV ORT_GLOBAL_THREAD_POOL_SIZE=1
ENV MALLOC_TRIM_THRESHOLD_=0
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Start FastAPI server — single worker to minimize memory
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-max-requests 1000"]
