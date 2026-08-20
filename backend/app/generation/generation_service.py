"""
Generation service — builds grounded, citation-required prompts and calls
the LLM adapter with streaming for TTFT measurement.

The prompt design forces the model to:
1. Answer ONLY from provided chunks
2. Cite chunk_ids for every claim
3. Refuse if context doesn't contain an answer
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from app.schemas import RetrievedChunk, GenerationResult
from app.adapters.llm_client import LLMAdapter

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """You are a precise, citation-grounded question-answering assistant.

RULES — follow these exactly:
1. Answer ONLY based on the provided context passages below. Do NOT use any prior knowledge.
2. For every factual claim in your answer, cite the supporting passage using its chunk_id in square brackets, e.g. [chunk_id_here].
3. If the provided passages do not contain enough information to answer the question, respond EXACTLY with: "I don't have enough information in the provided context to answer this question."
4. Do NOT make up information or hallucinate facts not present in the passages.
5. Keep your answer concise, direct, and well-structured.
6. If answering in a language other than English, maintain citations in their original format."""


def build_grounded_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
    """
    Build a prompt that grounds the model in retrieved context and requires citations.
    """
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(
            f"--- Passage [{chunk.chunk_id}] (lang: {chunk.source_lang}, relevance: {chunk.score:.3f}) ---\n"
            f"{chunk.text}\n"
        )

    context_block = "\n".join(context_parts)

    prompt = f"""CONTEXT PASSAGES:
{context_block}

QUESTION: {query}

Provide a grounded answer citing the relevant passage chunk_ids. If the passages don't contain the answer, say so explicitly."""

    return prompt


class GenerationService:
    """
    Takes a query + top-k reranked chunks and produces a citation-grounded answer.
    Captures time-to-first-token for latency reporting.
    """

    def __init__(self, llm: LLMAdapter):
        self._llm = llm

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        strict_grounding: bool = False,
    ) -> GenerationResult:
        """
        Generate a grounded answer from the query and retrieved chunks.

        Args:
            query: The user's question.
            chunks: Retrieved and reranked context passages.
            strict_grounding: If True, use even stricter prompt (for regeneration after
                            groundedness failure).

        Returns:
            GenerationResult with answer, citations, and timing.
        """
        if not chunks:
            return GenerationResult(
                answer="",
                refused=True,
                refusal_reason="insufficient_context",
                grounded=False,
            )

        prompt = build_grounded_prompt(query, chunks)

        system = SYSTEM_PROMPT
        if strict_grounding:
            system += (
                "\n\nCRITICAL: A previous answer attempt was rejected for containing "
                "unsupported claims. This time, cite ONLY facts that are EXPLICITLY "
                "stated in the passages. If unsure, say you cannot answer rather than "
                "making any unsupported claim."
            )

        try:
            full_response, ttft_ms, total_ms = await self._llm.generate_stream(
                prompt=prompt,
                system_prompt=system,
                temperature=0.1,
                max_tokens=1024,
            )
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

        # Extract cited chunk_ids from the response
        cited_ids = self._extract_citations(full_response, chunks)

        # Check if the model self-refused
        is_refusal = self._detect_self_refusal(full_response)

        return GenerationResult(
            answer=full_response,
            citations=cited_ids,
            grounded=len(cited_ids) > 0 or is_refusal,
            refused=is_refusal,
            refusal_reason="insufficient_context" if is_refusal else None,
            generation_latency_ms=total_ms,
            time_to_first_token_ms=ttft_ms,
        )

    def _extract_citations(
        self, response: str, chunks: list[RetrievedChunk]
    ) -> list[str]:
        """Extract cited chunk_ids from bracketed references in the response."""
        # Look for [chunk_id] patterns
        bracket_refs = re.findall(r'\[([^\]]+)\]', response)

        # Filter to only valid chunk_ids
        valid_ids = {chunk.chunk_id for chunk in chunks}
        cited = [ref for ref in bracket_refs if ref in valid_ids]

        return list(set(cited))  # deduplicate

    def _detect_self_refusal(self, response: str) -> bool:
        """Detect if the model refused to answer (insufficient context)."""
        refusal_patterns = [
            "i don't have enough information",
            "i cannot answer",
            "the provided context does not contain",
            "the passages do not contain",
            "insufficient context",
            "unable to find",
            "no relevant information",
        ]
        lower_response = response.lower()
        return any(pattern in lower_response for pattern in refusal_patterns)
