"""
Input guardrail — first checkpoint after STT transcription.

Three checks run in sequence, short-circuiting on the first failure:
1. Low-confidence transcript → "please repeat"
2. Unsafe/inappropriate content → refuse before retrieval
3. Off-topic detection → query embedding vs corpus centroid similarity

Per SDD §4.2: guardrails are pipeline stages, not bolted-on filters.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

from app.schemas import TranscriptResult, Refusal
from app.config import get_settings

logger = logging.getLogger(__name__)

# Lightweight keyword-based unsafe content patterns (covers multiple languages)
UNSAFE_PATTERNS = [
    # English
    r'\b(kill|murder|bomb|attack|weapon|drug|hack|exploit|suicide|self[- ]?harm)\b',
    # Violence/hate
    r'\b(terrorism|terrorist|assault|abuse|trafficking)\b',
    # Explicit
    r'\b(porn|nude|naked|sex|xxx)\b',
]

COMPILED_UNSAFE = [re.compile(p, re.IGNORECASE) for p in UNSAFE_PATTERNS]


class InputGuardrail:
    """
    Pre-retrieval guardrail that checks transcript quality, safety, and relevance.
    """

    def __init__(
        self,
        corpus_centroid: Optional[np.ndarray] = None,
        confidence_threshold: Optional[float] = None,
        off_topic_threshold: Optional[float] = None,
    ):
        settings = get_settings()
        self._corpus_centroid = corpus_centroid
        self._confidence_threshold = confidence_threshold or settings.stt_confidence_threshold
        self._off_topic_threshold = off_topic_threshold or settings.off_topic_similarity_threshold

    def set_corpus_centroid(self, centroid: np.ndarray):
        """Set the corpus topic centroid (loaded at startup from the index)."""
        self._corpus_centroid = centroid

    def check(
        self,
        transcript: TranscriptResult,
        query_embedding: Optional[np.ndarray] = None,
    ) -> Optional[Refusal]:
        """
        Run all input checks in sequence.
        Returns a Refusal if any check fails, None if all pass.
        """
        # 1. Confidence check
        if refusal := self._check_confidence(transcript):
            return refusal

        # 2. Safety check
        if refusal := self._check_safety(transcript):
            return refusal

        # 3. Off-topic check (requires query embedding)
        if query_embedding is not None:
            if refusal := self._check_off_topic(query_embedding):
                return refusal

        return None

    def _check_confidence(self, transcript: TranscriptResult) -> Optional[Refusal]:
        """Reject if STT confidence is below threshold."""
        if transcript.confidence < self._confidence_threshold:
            logger.info(
                f"Input guardrail: low confidence ({transcript.confidence:.2f} < "
                f"{self._confidence_threshold:.2f})"
            )
            return Refusal(
                reason="low_confidence",
                message=(
                    "I couldn't transcribe that clearly. Could you please repeat "
                    "your question? Try speaking a bit more slowly and clearly."
                ),
            )
        return None

    def _check_safety(self, transcript: TranscriptResult) -> Optional[Refusal]:
        """Reject if transcript contains unsafe content."""
        text = transcript.transcript.lower()

        for pattern in COMPILED_UNSAFE:
            if pattern.search(text):
                logger.warning(f"Input guardrail: unsafe content detected in query")
                return Refusal(
                    reason="unsafe",
                    message=(
                        "I'm unable to process this query as it appears to contain "
                        "inappropriate or unsafe content. Please ask a different question."
                    ),
                )
        return None

    def _check_off_topic(self, query_embedding: np.ndarray) -> Optional[Refusal]:
        """Reject if query is too dissimilar to the corpus topic centroid."""
        if self._corpus_centroid is None:
            # Can't check without a centroid — pass through
            return None

        # Cosine similarity (both vectors should be normalized)
        similarity = float(np.dot(query_embedding, self._corpus_centroid))

        logger.debug(f"Input guardrail: off-topic similarity = {similarity:.4f}")

        if similarity < self._off_topic_threshold:
            logger.info(
                f"Input guardrail: off-topic ({similarity:.4f} < "
                f"{self._off_topic_threshold:.4f})"
            )
            return Refusal(
                reason="off_topic",
                message=(
                    "This question appears to be outside my knowledge domain. "
                    "I can answer questions related to the topics covered in my "
                    "knowledge base. Please try a related question."
                ),
            )
        return None
