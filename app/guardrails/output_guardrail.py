"""
Output guardrail — groundedness/hallucination check on the generated answer.

Verifies that each claim in the generated answer is supported by the cited
chunks before surfacing to the user. Uses lexical/semantic overlap as a
fast proxy for NLI entailment.

Per SDD §4.5: max 1 regeneration attempt on failure — protects the latency
budget at the cost of occasionally refusing an answerable query.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

from app.schemas import RetrievedChunk, GroundednessResult
from app.config import get_settings

logger = logging.getLogger(__name__)


class OutputGuardrail:
    """
    Post-generation groundedness checker.

    For each sentence/claim in the answer, checks whether the cited chunks
    contain supporting evidence via word-overlap scoring.
    """

    def __init__(self, threshold: Optional[float] = None):
        settings = get_settings()
        self._threshold = threshold or settings.groundedness_threshold

    def check(
        self,
        answer: str,
        cited_chunks: list[RetrievedChunk],
    ) -> GroundednessResult:
        """
        Check if the generated answer is grounded in the cited chunks.

        Returns:
            GroundednessResult with pass/fail and unsupported claims.
        """
        if not answer or not cited_chunks:
            return GroundednessResult(passed=False, unsupported_claims=["empty answer or no chunks"])

        # Split answer into claims (sentences)
        claims = self._extract_claims(answer)

        if not claims:
            return GroundednessResult(passed=True, unsupported_claims=[])

        # Build combined chunk text for matching
        all_chunk_text = " ".join(chunk.text.lower() for chunk in cited_chunks)
        chunk_words = set(all_chunk_text.split())

        unsupported: list[str] = []
        for claim in claims:
            if not self._is_supported(claim, chunk_words, all_chunk_text):
                unsupported.append(claim)

        # A claim is ok if it's a meta statement (e.g., "Based on the passages...")
        unsupported = [c for c in unsupported if not self._is_meta_statement(c)]

        # Pass if the fraction of supported claims exceeds the threshold
        if not claims:
            passed = True
        else:
            support_ratio = 1.0 - (len(unsupported) / len(claims))
            passed = support_ratio >= self._threshold
            logger.debug(
                f"Groundedness check: {len(claims)} claims, "
                f"{len(unsupported)} unsupported, ratio={support_ratio:.2f}"
            )

        return GroundednessResult(passed=passed, unsupported_claims=unsupported)

    def _extract_claims(self, answer: str) -> list[str]:
        """
        Split the answer into individual claims (sentences).
        Filters out very short fragments and citation-only lines.
        """
        # Split on sentence boundaries
        sentences = re.split(r'(?<=[.!?।॥])\s+', answer.strip())
        claims = []
        for s in sentences:
            s = s.strip()
            # Skip very short, empty, or citation-only content
            if len(s.split()) < 3:
                continue
            # Skip lines that are just references like [chunk_id]
            if re.match(r'^\[.*\]$', s):
                continue
            claims.append(s)
        return claims

    def _is_supported(
        self, claim: str, chunk_words: set[str], chunk_text: str
    ) -> bool:
        """
        Check if a claim is supported by the chunk text.
        Uses word-overlap as a fast proxy for entailment.
        """
        claim_lower = claim.lower()
        claim_words = set(claim_lower.split())

        # Remove common stopwords for more meaningful overlap
        stopwords = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'shall', 'can',
            'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
            'as', 'into', 'through', 'during', 'before', 'after', 'and',
            'but', 'or', 'not', 'no', 'if', 'this', 'that', 'it', 'its',
            'which', 'who', 'whom', 'what', 'when', 'where', 'how', 'than',
            'so', 'very', 'just', 'about', 'also', 'based', 'according',
        }

        content_words = claim_words - stopwords
        if not content_words:
            return True  # purely functional sentence, pass through

        # Compute overlap ratio
        overlap = content_words & chunk_words
        overlap_ratio = len(overlap) / len(content_words) if content_words else 1.0

        # Also check for substring containment of key phrases
        # (handles multi-word proper nouns)
        key_phrases = re.findall(r'[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*', claim)
        phrase_found = all(phrase.lower() in chunk_text for phrase in key_phrases) if key_phrases else True

        return overlap_ratio >= 0.4 and phrase_found

    def _is_meta_statement(self, claim: str) -> bool:
        """Detect meta-statements that don't need grounding (e.g., 'Based on the passages...')."""
        meta_patterns = [
            r'^based on',
            r'^according to',
            r'^the (provided|retrieved|above) (context|passages?|chunks?)',
            r'^i don\'?t have enough',
            r'^this information',
            r'^source:',
            r'^\[',
        ]
        claim_lower = claim.lower().strip()
        return any(re.match(p, claim_lower) for p in meta_patterns)
