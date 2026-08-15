"""
LLM client adapter — wraps generation providers (Groq, OpenAI-compatible)
behind a stable interface with streaming support for TTFT measurement.

Supports provider swap without rippling through the orchestrator or
generation service.
"""

from __future__ import annotations

import logging
import time
from typing import AsyncIterator, Protocol, runtime_checkable, Optional

from groq import AsyncGroq

from app.config import get_settings

logger = logging.getLogger(__name__)


@runtime_checkable
class LLMAdapter(Protocol):
    """Interface for LLM generation providers."""

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[str, float, float]:
        """
        Generate a response with streaming.

        Returns:
            (full_response, time_to_first_token_ms, total_generation_ms)
        """
        ...


class GroqLLMAdapter:
    """
    Groq-hosted LLM adapter with streaming for TTFT measurement.
    Uses the Groq Python SDK (OpenAI-compatible API).
    """

    def __init__(self, api_key: str | None = None, model: str | None = None):
        settings = get_settings()
        self._api_key = api_key or settings.groq_api_key
        self._model = model or settings.generation_model
        self._timeout = settings.generation_timeout_ms / 1000.0

        if not self._api_key or self._api_key == "your_groq_api_key_here":
            logger.warning("Groq API key not configured — generation will fail at runtime")

        self._client = AsyncGroq(api_key=self._api_key) if self._api_key else None

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[str, float, float]:
        """
        Stream response from Groq, measuring TTFT and total generation time.
        """
        if self._client is None:
            raise ValueError("Groq API key not configured. Set GROQ_API_KEY in .env")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        gen_start = time.perf_counter()
        ttft = 0.0
        full_response = ""
        first_token_received = False

        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                if not first_token_received:
                    ttft = (time.perf_counter() - gen_start) * 1000
                    first_token_received = True
                full_response += chunk.choices[0].delta.content

        total_ms = (time.perf_counter() - gen_start) * 1000
        return full_response, ttft, total_ms


class MockLLMAdapter:
    """Mock LLM adapter for testing without API access."""

    async def generate_stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> tuple[str, float, float]:
        logger.info("MockLLM: generating response")
        mock_response = (
            "Based on the retrieved passages, the answer is: "
            "New Delhi is the capital of India. [Source: chunk_001]\n\n"
            "This information is supported by passage chunk_001 which states "
            "that New Delhi serves as the capital city of India."
        )
        return mock_response, 50.0, 200.0


def create_llm_adapter(fallback: bool = False) -> LLMAdapter:
    """
    Factory function: returns real Groq adapter if API key is set, mock otherwise.

    Args:
        fallback: If True, use a smaller/faster model for fallback generation.
    """
    settings = get_settings()
    if settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here":
        model = settings.generation_model
        if fallback:
            # Use a smaller, faster model as fallback
            model = "llama-3.1-8b-instant"
        logger.info(f"Using Groq LLM adapter (model: {model})")
        return GroqLLMAdapter(model=model)
    else:
        logger.warning("Groq API key not set — using MockLLMAdapter")
        return MockLLMAdapter()
