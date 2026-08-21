# =============================================================================
# Standalone Production Python Backend (FastAPI + LanceDB + FastEmbed ONNX)
# =============================================================================
FROM python:3.11-slim

WORKDIR /app

# Install runtime dependencies (libsndfile for audio processing, curl for health check)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install slim production requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Configure model caching paths
ENV FASTEMBED_CACHE_PATH=/app/models/fastembed_cache
ENV HF_HOME=/app/models/hf_home

# Pre-download FastEmbed ONNX model directly into cache during image build
RUN mkdir -p /app/models/fastembed_cache /app/models/hf_home && \
    python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/app/models/fastembed_cache')"

# Set offline mode now that model is cached
ENV HF_HUB_OFFLINE=1

# Copy backend source code and pre-indexed LanceDB vector store
COPY . .

# Default configuration
EXPOSE 8000
ENV PORT=8000
ENV HOST=0.0.0.0
ENV LANCEDB_PATH=./data/lancedb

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
