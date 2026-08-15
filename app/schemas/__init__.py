"""
Pydantic v2 data contracts for every inter-stage message in the pipeline.

Covers:
- STT output (TranscriptResult)
- Retrieval output (RetrievedChunk, RetrievalResult)
- Generation output (GenerationResult)
- Guardrail outputs (Refusal, GroundednessResult)
- Pipeline envelope (PipelineResult)
- Instrumentation (LatencyRecord)
- Chunking primitives (Passage, Chunk)
"""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field
import uuid


# =============================================================================
# STT
# =============================================================================

class TranscriptResult(BaseModel):
    """Output of the STT adapter."""
    transcript: str
    language_code: str
    confidence: float = Field(ge=0.0, le=1.0)


# =============================================================================
# Chunking primitives
# =============================================================================

class Passage(BaseModel):
    """A single passage from MSMARCO-XI before chunking."""
    passage_id: str
    text: str
    source_lang: str
    target_lang: str


class Chunk(BaseModel):
    """A single chunk produced by a chunking strategy."""
    chunk_id: str
    text: str
    source_lang: str
    target_lang: str
    strategy: str
    parent_id: Optional[str] = None
    metadata: dict = Field(default_factory=dict)


# =============================================================================
# Retrieval
# =============================================================================

class RetrievedChunk(BaseModel):
    """A chunk returned from retrieval with its relevance score."""
    chunk_id: str
    text: str
    source_lang: str
    score: float
    strategy: str


class RetrievalResult(BaseModel):
    """Full retrieval output: query, ranked chunks, and timing."""
    query: str
    chunks: list[RetrievedChunk]
    retrieval_latency_ms: float = 0.0


# =============================================================================
# Generation
# =============================================================================

class GenerationResult(BaseModel):
    """LLM generation output with citation tracking."""
    answer: str
    citations: list[str] = Field(default_factory=list, description="chunk_ids supporting the answer")
    grounded: bool = True
    refused: bool = False
    refusal_reason: Optional[str] = None
    generation_latency_ms: float = 0.0
    time_to_first_token_ms: float = 0.0
    is_fallback: bool = False


# =============================================================================
# Guardrails
# =============================================================================

class Refusal(BaseModel):
    """Returned by any guardrail when the pipeline should short-circuit."""
    reason: Literal[
        "low_confidence",
        "off_topic",
        "unsafe",
        "insufficient_context",
        "ungrounded",
        "error",
    ]
    message: str  # user-facing refusal text


class GroundednessResult(BaseModel):
    """Output of the post-generation groundedness check."""
    passed: bool
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims in the answer not supported by cited chunks (debug/logging only)",
    )


# =============================================================================
# Instrumentation
# =============================================================================

class LatencyRecord(BaseModel):
    """One timing entry per pipeline stage per request."""
    request_id: str
    stage: str
    start_ts: float
    end_ts: float
    duration_ms: float


# =============================================================================
# Pipeline envelope
# =============================================================================

class PipelineResult(BaseModel):
    """Top-level response returned to the API caller."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    answer: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: Optional[str] = None
    refusal_message: Optional[str] = None
    transcript: Optional[str] = None
    language_code: Optional[str] = None
    latencies: dict[str, float] = Field(
        default_factory=dict,
        description="stage_name → duration_ms",
    )
    is_fallback: bool = False


# =============================================================================
# API request/response models
# =============================================================================

class VoiceQueryRequest(BaseModel):
    """Request body for the /query endpoint when sending base64-encoded audio."""
    audio_base64: str
    language_hint: Optional[str] = None


class TextQueryRequest(BaseModel):
    """Request body for a text-only query (bypasses STT)."""
    query: str
    language: str = "en"
