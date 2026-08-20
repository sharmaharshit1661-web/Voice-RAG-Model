"""
Orchestrator — the pipeline harness that owns the full request sequence.

Per SDD §4.6: explicit typed steps, short-circuit on Refusal, timed context
managers for latency instrumentation, retry with exponential backoff, and
fallback generation on timeout.

This is a required deliverable, not incidental plumbing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Callable, Awaitable

import numpy as np

from app.schemas import (
    TranscriptResult,
    RetrievedChunk,
    RetrievalResult,
    GenerationResult,
    Refusal,
    PipelineResult,
    LatencyRecord,
)
from app.adapters.stt_sarvam import STTAdapter, create_stt_adapter
from app.adapters.llm_client import LLMAdapter, create_llm_adapter
from app.retrieval.retrieval_service import RetrievalService
from app.retrieval.reranker import Reranker
from app.generation.generation_service import GenerationService
from app.guardrails.input_guardrail import InputGuardrail
from app.guardrails.output_guardrail import OutputGuardrail
from app.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class _RequestContext:
    """Request-local instrumentation; safe when one orchestrator serves many requests."""

    request_id: str
    timings: dict[str, float] = field(default_factory=dict)
    timing_records: list[LatencyRecord] = field(default_factory=list)


class Orchestrator:
    """
    Full pipeline orchestrator: voice → STT → guardrail → embed → retrieve →
    rerank → guardrail → generate → groundedness check → answer.

    Every stage is timed, retry-protected, and produces structured output.
    """

    def __init__(
        self,
        stt: Optional[STTAdapter] = None,
        retrieval: Optional[RetrievalService] = None,
        reranker: Optional[Reranker] = None,
        llm: Optional[LLMAdapter] = None,
        fallback_llm: Optional[LLMAdapter] = None,
        input_guardrail: Optional[InputGuardrail] = None,
        output_guardrail: Optional[OutputGuardrail] = None,
    ):
        settings = get_settings()

        # Components (all injectable for testing)
        self._stt = stt or create_stt_adapter()
        self._retrieval = retrieval
        self._reranker = reranker
        self._llm = llm or create_llm_adapter()
        self._fallback_llm = fallback_llm or create_llm_adapter(fallback=True)
        self._input_guardrail = input_guardrail or InputGuardrail()
        self._output_guardrail = output_guardrail or OutputGuardrail()
        self._generation = GenerationService(self._llm)
        self._fallback_generation = GenerationService(self._fallback_llm)

        self._settings = settings
        self._max_retries = settings.max_retries
        self._backoff_base_ms = settings.retry_backoff_base_ms

        # Ensure log directory exists
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = log_dir / "pipeline_latency.jsonl"

    def set_retrieval(self, retrieval: RetrievalService):
        """Set the retrieval service (called after index is loaded)."""
        self._retrieval = retrieval
        # Also set corpus centroid for the input guardrail
        if retrieval.corpus_centroid is not None:
            self._input_guardrail.set_corpus_centroid(retrieval.corpus_centroid)

    def set_reranker(self, reranker: Reranker):
        """Set the reranker (called after model is loaded)."""
        self._reranker = reranker

    # =========================================================================
    # Main pipeline
    # =========================================================================

    async def handle_voice_query(self, audio_bytes: bytes) -> PipelineResult:
        """
        Full voice-to-answer pipeline.
        """
        context = _RequestContext(request_id=str(uuid.uuid4()))

        # --- Stage 1: STT ---
        with self._timed(context, "stt"):
            try:
                transcript = await self._retry_async(
                    lambda: self._stt.transcribe(audio_bytes),
                    stage="stt",
                )
            except Exception as e:
                logger.error(f"STT failed after retries: {e}")
                return self._build_refusal(context, "error", "I couldn't process that audio. Please try again.")

        # Run the rest of the pipeline with the transcript
        return await self._handle_text_query_internal(
            transcript.transcript,
            transcript.language_code,
            transcript_result=transcript,
            context=context,
        )

    async def handle_text_query(self, query: str, language: str = "en") -> PipelineResult:
        """
        Text-only pipeline (bypasses STT). Used for testing and the text input mode.
        """
        context = _RequestContext(request_id=str(uuid.uuid4()))

        transcript = TranscriptResult(
            transcript=query,
            language_code=language,
            confidence=1.0,  # text input has perfect "confidence"
        )
        return await self._handle_text_query_internal(query, language, transcript, context)

    async def _handle_text_query_internal(
        self,
        query: str,
        language: str,
        transcript_result: TranscriptResult,
        context: _RequestContext,
    ) -> PipelineResult:
        """Core pipeline logic shared between voice and text entry points."""

        if not self._retrieval or not self._retrieval.is_ready:
            return self._build_refusal(context,
                "error",
                "The retrieval index is not loaded. Please build the index first.",
            )

        # --- Stage 2: Embed query ---
        with self._timed(context, "embed"):
            query_embedding = await asyncio.to_thread(self._retrieval.embed_query, query)

        # --- Stage 3: Input guardrail ---
        with self._timed(context, "input_guardrail"):
            refusal = self._input_guardrail.check(transcript_result, query_embedding)
            if refusal:
                return self._build_refusal(context, refusal.reason, refusal.message)

        # --- Stage 4: Hybrid retrieval ---
        with self._timed(context, "retrieval"):
            # STT providers return BCP-47 values (for example ``hi-IN``),
            # whereas the corpus metadata uses ISO-639-1 values (``hi``).
            # Normalize before filtering so every Indic language can retrieve.
            corpus_language = language.split("-", 1)[0].lower()
            try:
                retrieval_result = await self._retry_async(
                    lambda: asyncio.to_thread(
                        self._retrieval.retrieve,
                        query_embedding,
                        query,
                        language_filter=corpus_language if corpus_language != "en" else None,
                    ),
                    stage="retrieval",
                )
            except Exception as exc:
                logger.exception("Retrieval failed after retries: %s", exc)
                return self._build_refusal(context, "error", "I couldn't retrieve relevant information. Please try again.")

        # --- Stage 5: Retrieval confidence gate ---
        with self._timed(context, "retrieval_gate"):
            if not retrieval_result.chunks:
                return self._build_refusal(context,
                    "insufficient_context",
                    "I don't have enough information to answer that question.",
                )

            top_score = max(c.score for c in retrieval_result.chunks)
            if top_score < self._settings.retrieval_confidence_threshold:
                logger.info(f"Retrieval gate: top score {top_score:.4f} below threshold")
                return self._build_refusal(context,
                    "insufficient_context",
                    "I don't have enough information in my knowledge base to "
                    "confidently answer that question.",
                )

        # --- Stage 6: Rerank ---
        with self._timed(context, "rerank"):
            if self._reranker:
                reranked = await asyncio.to_thread(
                    self._reranker.rerank, query, retrieval_result.chunks, self._settings.rerank_top_k
                )
            else:
                # No reranker loaded — use retrieval order
                reranked = retrieval_result.chunks[: self._settings.rerank_top_k]

        # --- Stage 7: Generation ---
        generation: GenerationResult | None = None
        with self._timed(context, "generation"):
            try:
                generation = await self._retry_async(
                    lambda: self._generation.generate(query, reranked),
                    stage="generation",
                )
            except Exception as e:
                logger.warning(f"Primary generation failed: {e}. Trying fallback...")
                try:
                    generation = await self._fallback_generation.generate(query, reranked)
                    generation.is_fallback = True
                except Exception as e2:
                    logger.error(f"Fallback generation also failed: {e2}")
                    return self._build_refusal(context,
                        "error",
                        "I encountered an error generating a response. Please try again.",
                    )

        if generation.refused:
            return self._build_result(context, generation, transcript_result)

        # --- Stage 8: Groundedness check ---
        with self._timed(context, "groundedness_check"):
            grounded = self._output_guardrail.check(generation.answer, reranked)

            if not grounded.passed:
                logger.info(
                    f"Groundedness check failed. Unsupported claims: {grounded.unsupported_claims}"
                )
                # One regeneration attempt with stricter prompt
                try:
                    generation = await self._generation.generate(
                        query, reranked, strict_grounding=True
                    )
                    grounded = self._output_guardrail.check(generation.answer, reranked)

                    if not grounded.passed:
                        # Still fails — refuse rather than surface ungrounded answer
                        return self._build_refusal(context,
                            "ungrounded",
                            "I wasn't able to generate a well-grounded answer for this "
                            "question from the available context. Please try rephrasing.",
                        )
                except Exception:
                    return self._build_refusal(context,
                        "error",
                        "An error occurred while verifying the answer. Please try again.",
                    )

        # --- Success ---
        result = self._build_result(context, generation, transcript_result)

        # Log latencies
        self._write_latency_log(context)

        return result

    # =========================================================================
    # Helpers
    # =========================================================================

    @contextmanager
    def _timed(self, context: "_RequestContext", stage: str):
        """Context manager that records stage duration."""
        start = time.perf_counter()
        try:
            yield
        finally:
            end = time.perf_counter()
            duration_ms = (end - start) * 1000
            context.timings[stage] = duration_ms
            context.timing_records.append(
                LatencyRecord(
                    request_id=context.request_id,
                    stage=stage,
                    start_ts=start,
                    end_ts=end,
                    duration_ms=duration_ms,
                )
            )
            logger.info(f"[{context.request_id[:8]}] {stage}: {duration_ms:.1f}ms")

    async def _retry_async(
        self,
        fn: Callable[[], Awaitable],
        stage: str = "unknown",
        max_retries: int | None = None,
    ):
        """Retry an async operation with exponential backoff."""
        retries = max_retries or self._max_retries
        last_error = None

        for attempt in range(retries + 1):
            try:
                result = fn()
                if asyncio.iscoroutine(result) or asyncio.isfuture(result):
                    return await result
                return result
            except Exception as e:
                last_error = e
                if attempt < retries:
                    backoff = self._backoff_base_ms * (2 ** attempt) / 1000.0
                    logger.warning(
                        f"Retry {attempt + 1}/{retries} for {stage} "
                        f"after {backoff:.1f}s: {e}"
                    )
                    await asyncio.sleep(backoff)

        raise last_error

    def _build_refusal(self, context: "_RequestContext", reason: str, message: str) -> PipelineResult:
        """Build a PipelineResult for a refusal."""
        self._write_latency_log(context)
        return PipelineResult(
            request_id=context.request_id,
            refused=True,
            refusal_reason=reason,
            refusal_message=message,
            latencies=context.timings.copy(),
        )

    def _build_result(
        self,
        context: "_RequestContext",
        generation: GenerationResult,
        transcript: TranscriptResult,
    ) -> PipelineResult:
        """Build a successful PipelineResult."""
        return PipelineResult(
            request_id=context.request_id,
            answer=generation.answer,
            citations=generation.citations,
            refused=generation.refused,
            refusal_reason=generation.refusal_reason,
            transcript=transcript.transcript,
            language_code=transcript.language_code,
            latencies=context.timings.copy(),
            is_fallback=generation.is_fallback,
        )

    def _write_latency_log(self, context: "_RequestContext"):
        """Append structured latency records to JSONL log."""
        try:
            with open(self._log_path, "a") as f:
                for record in context.timing_records:
                    f.write(record.model_dump_json() + "\n")
        except Exception as e:
            logger.error(f"Failed to write latency log: {e}")
