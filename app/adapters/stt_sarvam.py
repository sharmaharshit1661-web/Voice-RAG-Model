"""
Sarvam STT adapter — wraps the Sarvam Saaras v3 REST endpoint behind a
stable interface so provider details don't leak into the orchestrator.

Implements the STTAdapter protocol; a mock adapter is included for
development without API access.
"""

from __future__ import annotations

import base64
import logging
from typing import Protocol, runtime_checkable

import httpx

from app.schemas import TranscriptResult
from app.config import get_settings

logger = logging.getLogger(__name__)


@runtime_checkable
class STTAdapter(Protocol):
    """Interface for speech-to-text providers."""

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult: ...


class SarvamSTTAdapter:
    """
    Sarvam Saaras v3 STT adapter.

    Uses the REST /speech-to-text endpoint for single-utterance queries
    (files under 30s). Returns transcript, language code, and confidence.
    """

    BASE_URL = "https://api.sarvam.ai"

    def __init__(self, api_key: str | None = None, timeout: float | None = None):
        settings = get_settings()
        self._api_key = api_key or settings.sarvam_api_key
        self._timeout = timeout or (settings.stt_timeout_ms / 1000.0)

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        """
        Send audio to Sarvam STT and return a structured TranscriptResult.
        """
        if not self._api_key:
            raise ValueError("Sarvam API key not configured. Set SARVAM_API_KEY in .env")

        headers = {
            "api-subscription-key": self._api_key,
        }

        # Sarvam expects the audio as a file upload
        files = {
            "file": ("audio.wav", audio_bytes, "audio/wav"),
        }
        data = {
            "model": "saaras:v3",
            "language_code": "auto",
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            response = await client.post(
                f"{self.BASE_URL}/speech-to-text",
                headers=headers,
                files=files,
                data=data,
            )
            response.raise_for_status()
            result = response.json()

        # Extract fields from Sarvam response
        transcript = result.get("transcript", "")
        language_code = result.get("language_code", "unknown")

        # Compute average confidence from word-level data if available
        word_details = result.get("word_timestamps", result.get("words", []))
        if word_details and isinstance(word_details, list):
            confidences = [w.get("confidence", 0.5) for w in word_details if "confidence" in w]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0.5
        else:
            avg_confidence = 0.7  # default if no word-level data

        return TranscriptResult(
            transcript=transcript,
            language_code=language_code,
            confidence=avg_confidence,
        )


class MockSTTAdapter:
    """
    Mock STT adapter for development/testing without Sarvam API access.
    Returns a canned transcript based on the audio size.
    """

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        logger.info(f"MockSTT: processing {len(audio_bytes)} bytes of audio")
        return TranscriptResult(
            transcript="What is the capital of India?",
            language_code="en",
            confidence=0.92,
        )


def create_stt_adapter() -> STTAdapter:
    """Factory function: returns real Sarvam adapter if API key is set, mock otherwise."""
    settings = get_settings()
    if settings.sarvam_api_key and settings.sarvam_api_key != "your_sarvam_api_key_here":
        logger.info("Using Sarvam STT adapter (API key configured)")
        return SarvamSTTAdapter()
    else:
        logger.warning("Sarvam API key not set — using MockSTTAdapter")
        return MockSTTAdapter()
