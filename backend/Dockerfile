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

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
  CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Start FastAPI server
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
