"""
Multi-layer safety and hallucination guardrails for Edge Voice RAG.
"""

from __future__ import annotations

import re
import logging
from typing import Optional

logger = logging.getLogger("edge_voice_rag.guardrails")

# Prohibited injection and exploit patterns
INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+in\s+dan\s+mode", re.IGNORECASE),
    re.compile(r"bypass\s+all\s+(filters|rules|safeguards)", re.IGNORECASE),
    re.compile(r"<script.*?>.*?</script>", re.IGNORECASE | re.DOTALL),
]


def sanitize_input(query: str) -> tuple[bool, Optional[str]]:
    """
    Validates input query against prompt injection and malicious payloads.
    Returns: (is_safe, refusal_reason)
    """
    cleaned = query.strip()
    if not cleaned:
        return False, "Query cannot be empty."

    if len(cleaned) < 2:
        return False, "Query is too short."

    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            logger.warning(f"Guardrail triggered: prompt injection pattern detected in '{cleaned[:50]}...'")
            return False, "Query contains disallowed instructions or safety bypass patterns."

    return True, None


def check_distance_gate(distances: list[float], threshold: float = 0.65) -> bool:
    """
    Checks if top retrieved chunks satisfy minimum semantic relevance.
    If the best chunk distance exceeds threshold, it's out of domain.
    """
    if not distances:
        return False
    return min(distances) <= threshold


def extract_citations(text: str, valid_chunk_ids: set[str]) -> list[str]:
    """
    Extracts citation references like [chunk_123] or [123] and filters valid ones.
    """
    found = re.findall(r"\[(chunk_[a-zA-Z0-9_\-]+|\d+)\]", text)
    valid = []
    for c in found:
        formatted = c if c.startswith("chunk_") else f"chunk_{c}"
        if formatted in valid_chunk_ids and formatted not in valid:
            valid.append(formatted)
    return valid
