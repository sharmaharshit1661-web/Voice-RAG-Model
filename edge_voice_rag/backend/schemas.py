"""
Pydantic schemas for Edge Voice RAG streaming API.
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Chunk textual content")
    parent_id: Optional[str] = Field(None, description="Parent passage identifier")
    distance: float = Field(default=0.0, description="Cosine distance metric")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Metadata dictionary")


class TextQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User query text")
    language: str = Field(default="auto", description="ISO language code or 'auto'")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")


class VoiceQueryRequest(BaseModel):
    audio_base64: str = Field(..., description="Base64 encoded audio bytes (WAV/WebM/MP3)")
    language_hint: str = Field(default="hi-IN", description="Language hint for STT")
    top_k: int = Field(default=5, ge=1, le=20)


class LatencyBreakdown(BaseModel):
    stt_ms: float = 0.0
    cache_lookup_ms: float = 0.0
    embedding_ms: float = 0.0
    retrieval_ms: float = 0.0
    ttft_ms: float = 0.0  # Time to first token
    generation_ms: float = 0.0
    total_pipeline_ms: float = 0.0


class StreamEvent(BaseModel):
    event: str = Field(..., description="Event type: 'stage', 'chunk', 'sentence', 'citation', 'done', 'error'")
    data: dict[str, Any] = Field(default_factory=dict, description="Payload payload")


class QueryResponse(BaseModel):
    query: str
    answer: str
    language: str
    confidence: float
    is_refusal: bool
    refusal_reason: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    latencies: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
