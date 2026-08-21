"""
FastAPI entrypoint — serves the Voice-Enabled RAG pipeline.

Endpoints:
- POST /query/voice   — audio input (base64-encoded)
- POST /query/text    — text input (bypasses STT)
- GET  /health        — health check
- GET  /config        — current system configuration
- GET  /stats         — latency percentiles analytics
"""

from __future__ import annotations

import base64
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from rag_pipeline import RAGPipeline, transcribe_audio, PipelineResult

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rag_api")

# Global pipeline instance
pipeline: RAGPipeline | None = None


class VoiceQueryRequest(BaseModel):
    audio_base64: str
    language_hint: Optional[str] = "auto"
    response_language: Optional[str] = None


class TextQueryRequest(BaseModel):
    query: str
    language: Optional[str] = "hi"
    top_k: Optional[int] = 5


router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialize vector store and warm up FastEmbed ONNX model."""
    global pipeline

    logger.info("=" * 60)
    logger.info("Voice-Enabled RAG System — Starting up API Server")
    logger.info("=" * 60)

    db_path = os.getenv("LANCEDB_PATH", "./data/lancedb")
    distance_threshold = float(os.getenv("VECTOR_DISTANCE_THRESHOLD", "0.80"))

    pipeline = RAGPipeline(db_path=db_path, distance_threshold=distance_threshold)
    pipeline.init_store()

    if pipeline.store and pipeline.store.is_ready:
        logger.info(f"LanceDB vector store ready with {pipeline.store._table.count_rows()} chunks")
    else:
        logger.warning("LanceDB vector store has no data. Run 'python rag_pipeline.py --ingest' first.")

    logger.info("API Startup complete.")
    yield
    logger.info("Shutting down API Server.")


app = FastAPI(
    title="EchoRAG — #RAGInGoa Production Voice-Enabled RAG API",
    description="EchoRAG — Sub-200ms Voice-in → Grounded Cited Answer-out pipeline with FastEmbed ONNX, LanceDB, Groq, Sarvam AI STT, and multi-layered guardrails #RAGInGoa.",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    import traceback
    logger.error(f"Global unhandled exception on {request.url.path}: {exc}\n{traceback.format_exc()}")
    from fastapi.responses import JSONResponse
    resp = JSONResponse(
        status_code=500,
        content={"error": str(exc), "detail": "Internal pipeline error"},
    )
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp


@router.post("/query/text", response_model=PipelineResult)
async def text_query(request: TextQueryRequest):
    """Process a text query through the hybrid RAG pipeline."""
    if pipeline is None or not pipeline.store or not pipeline.store.is_ready:
        raise HTTPException(status_code=503, detail="Vector index not loaded. Ingest data first.")

    target_lang = request.language or "auto"
    try:
        result = await asyncio.to_thread(
            pipeline.query,
            request.query,
            request.top_k or 5,
            target_lang,
        )
        result.transcript = request.query
        result.language_code = target_lang
        return result
    except Exception as e:
        logger.error(f"Error executing text query '{request.query}': {e}")
        import traceback
        logger.error(traceback.format_exc())
        return PipelineResult(
            query=request.query,
            transcript=request.query,
            language_code=target_lang,
            answer=f"An error occurred while generating the answer: {str(e)}",
            refused=True,
            refusal_reason="execution_error",
            refusal_message=str(e),
            citations=[],
            confidence=0.0,
            latencies={"total": 0.0},
        )


@router.post("/query/voice", response_model=PipelineResult)
async def voice_query(request: VoiceQueryRequest):
    """Process a base64-encoded audio query through STT + hybrid RAG pipeline."""
    if pipeline is None or not pipeline.store or not pipeline.store.is_ready:
        raise HTTPException(status_code=503, detail="Vector index not loaded. Ingest data first.")

    try:
        audio_bytes = base64.b64decode(request.audio_base64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 audio data")

    t_stt = time.perf_counter()
    try:
        stt_result = await asyncio.to_thread(
            transcribe_audio,
            audio_bytes,
            language=request.language_hint or "auto",
        )
    except Exception as e:
        logger.error(f"STT transcription failed: {e}")
        return PipelineResult(
            refused=True,
            refusal_reason=f"Speech transcription failed: {str(e)}",
            refusal_message=f"Speech transcription failed: {str(e)}",
        )
    stt_latency_ms = (time.perf_counter() - t_stt) * 1000

    transcript = stt_result.get("transcript", "").strip()
    if not transcript:
        return PipelineResult(
            refused=True,
            refusal_reason="no_speech",
            refusal_message="No speech detected in audio. Please try speaking clearly.",
            transcript="",
            latencies={"stt": stt_latency_ms, "total": stt_latency_ms},
        )

    detected_lang = stt_result.get("language_code", request.language_hint or "auto")
    target_resp_lang = request.response_language or request.language_hint or detected_lang or "auto"
    result = await asyncio.to_thread(pipeline.query, transcript, language=target_resp_lang)
    result.transcript = transcript
    result.language_code = detected_lang
    result.latencies["stt"] = stt_latency_ms
    result.latencies["total"] = sum(v for k, v in result.latencies.items() if k != "total")
    return result


@router.api_route("/", methods=["GET", "HEAD"])
async def root():
    """Root endpoint providing service discovery and status."""
    return {
        "service": "EchoRAG Multilingual Voice RAG API",
        "status": "online",
        "version": "2.0.0",
        "endpoints": {
            "health": "/health",
            "config": "/config",
            "docs": "/docs",
            "query_text": "/query/text",
            "query_voice": "/query/voice",
            "stats": "/stats",
        },
    }


@router.api_route("/health", methods=["GET", "HEAD"])
async def health():
    """Health check endpoint for Docker / Kubernetes / Cloud monitoring."""
    index_ready = pipeline is not None and pipeline.store is not None and pipeline.store.is_ready
    row_count = pipeline.store._table.count_rows() if index_ready else 0

    return {
        "status": "healthy" if index_ready else "degraded",
        "index_ready": index_ready,
        "index_loaded": index_ready,
        "indexed_chunks": row_count,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "generation_model": os.getenv("GENERATION_MODEL", "groq/compound-mini"),
    }


@router.get("/warmup")
async def warmup():
    """Explicit warmup endpoint called when frontend mounts in browser."""
    if pipeline and pipeline.store and pipeline.store.is_ready:
        try:
            await asyncio.to_thread(pipeline.store.embed_query, "warmup")
            return {"status": "warmed", "cached_queries": len(pipeline.cache._cache)}
        except Exception as e:
            logger.warning(f"Warmup pre-warming encountered: {e}")
            return {"status": "warming", "detail": str(e)}
    return {"status": "not_ready"}


@router.get("/config")
async def config():
    """Return non-secret system configuration."""
    return {
        "embedding_model": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "generation_model": os.getenv("GENERATION_MODEL", "groq/compound-mini"),
        "reranker_model": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
        "active_chunking_strategy": os.getenv("ACTIVE_CHUNKING_STRATEGY", "sentence_window"),
        "retrieval_top_k": int(os.getenv("RETRIEVAL_TOP_K", "20")),
        "rerank_top_k": int(os.getenv("RERANK_TOP_K", "5")),
        "vector_distance_threshold": float(os.getenv("VECTOR_DISTANCE_THRESHOLD", "0.80")),
        "stt_model": os.getenv("SARVAM_STT_MODEL", "saaras:v3"),
        "target_languages": ["hi", "ta", "bn", "mr", "gu", "kn", "ml", "ne", "or", "pa", "sa", "te", "ur", "as"],
    }


@router.get("/stats")
async def stats():
    """Return live P50, P70, P100 latency analytics."""
    if pipeline is None:
        return {}

    summary = {}
    for stage in pipeline.tracker.records:
        summary[stage] = {
            "percentiles": pipeline.tracker.get_percentiles(stage),
            "sample_count": len(pipeline.tracker.records[stage]),
        }
    return summary


# Register endpoints for both direct root access and /api prefix
app.include_router(router)
app.include_router(router, prefix="/api")


# Mount built frontend static files (for unified production deployment)
frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
if frontend_dist.exists() and (frontend_dist / "index.html").exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
    logger.info(f"Mounted frontend from {frontend_dist}")
