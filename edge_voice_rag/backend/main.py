"""
FastAPI Server for Edge Voice RAG with Server-Sent Events (SSE) Streaming.
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from edge_voice_rag.backend.config import get_settings
from edge_voice_rag.backend.pipeline import VoiceRAGPipeline
from edge_voice_rag.backend.schemas import (
    QueryResponse,
    TextQueryRequest,
    VoiceQueryRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("edge_voice_rag.main")

pipeline: VoiceRAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    settings = get_settings()
    logger.info(f"Initializing Edge Voice RAG backend (Model: {settings.generation_model})...")
    pipeline = VoiceRAGPipeline(settings=settings)
    yield
    logger.info("Shutting down Edge Voice RAG backend...")


app = FastAPI(
    title="Edge Voice RAG API",
    description="Sub-second Voice RAG pipeline with FastEmbed ONNX, LanceDB, Groq LPU token streaming, and In-Browser WebGPU TTS.",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health():
    settings = get_settings()
    table = pipeline._get_table() if pipeline else None
    row_count = len(table) if table is not None else 0
    return {
        "status": "healthy",
        "version": settings.app_version,
        "database": {
            "connected": table is not None,
            "table": settings.lancedb_table,
            "indexed_chunks": row_count,
        },
        "models": {
            "embedding": settings.embedding_model,
            "generation": settings.generation_model,
            "stt": settings.sarvam_stt_model,
        },
    }


@app.post("/api/query/stream")
async def query_stream(req: TextQueryRequest):
    """
    Stream text query through the RAG pipeline using Server-Sent Events (SSE).
    Emits token, sentence, and citation events for in-browser TTS synchronization.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is initializing")

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for event in pipeline.stream_rag(
                query=req.query,
                language=req.language,
                top_k=req.top_k,
            ):
                payload = json.dumps(event)
                yield f"data: {payload}\n\n"
        except Exception as e:
            logger.exception("Error during streaming RAG:")
            err_payload = json.dumps({"event": "error", "message": str(e)})
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/query/voice")
async def query_voice(req: VoiceQueryRequest):
    """
    Voice query endpoint: Transcribes base64 audio via Sarvam Saaras v3,
    then streams RAG response over SSE.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline is initializing")

    # 1. Transcribe
    try:
        transcript, detected_lang, stt_ms = await pipeline.transcribe_audio(
            audio_base64=req.audio_base64,
            language_code=req.language_hint,
        )
    except Exception as e:
        logger.error(f"STT error: {e}")
        raise HTTPException(status_code=400, detail=f"Audio transcription failed: {str(e)}")

    if not transcript:
        raise HTTPException(status_code=400, detail="No speech recognized in audio.")

    # 2. Return SSE Stream starting with the transcribed text
    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            # Emit transcript event first
            yield f"data: {json.dumps({'event': 'transcript', 'transcript': transcript, 'detected_lang': detected_lang, 'stt_ms': stt_ms})}\n\n"

            async for event in pipeline.stream_rag(
                query=transcript,
                language=detected_lang,
                top_k=req.top_k,
                stt_latency_ms=stt_ms,
            ):
                payload = json.dumps(event)
                yield f"data: {payload}\n\n"
        except Exception as e:
            logger.exception("Error during voice streaming RAG:")
            err_payload = json.dumps({"event": "error", "message": str(e)})
            yield f"data: {err_payload}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn
    settings = get_settings()
    uvicorn.run("edge_voice_rag.backend.main:app", host=settings.host, port=settings.port, reload=True)
