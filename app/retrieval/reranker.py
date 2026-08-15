"""
Cross-encoder reranker — reranks fused retrieval candidates for higher precision.

Takes the top-N candidates from hybrid retrieval (dense + sparse + RRF) and
scores each (query, passage) pair through a cross-encoder model, returning
the top-K most relevant passages.
"""

from __future__ import annotations

import logging
from typing import Optional

from sentence_transformers import CrossEncoder

from app.schemas import RetrievedChunk
from app.config import get_settings

logger = logging.getLogger(__name__)


class Reranker:
    """Cross-encoder reranker for precision boosting."""

    def __init__(self, model: CrossEncoder | None = None):
        settings = get_settings()
        if model is not None:
            self._model = model
        else:
            logger.info(f"Loading reranker model: {settings.reranker_model}")
            self._model = CrossEncoder(settings.reranker_model, max_length=512)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """
        Rerank chunks using a cross-encoder score.

        Args:
            query: The user query text.
            chunks: Candidate chunks from hybrid retrieval.
            top_k: Number of results to return (default from config).

        Returns:
            Top-K chunks sorted by cross-encoder relevance score.
        """
        if not chunks:
            return []

        settings = get_settings()
        k = top_k or settings.rerank_top_k

        # Prepare (query, passage) pairs for cross-encoder scoring
        pairs = [(query, chunk.text) for chunk in chunks]
        scores = self._model.predict(pairs)

        # Pair scores with chunks and sort
        scored_chunks = sorted(
            zip(scores, chunks),
            key=lambda x: x[0],
            reverse=True,
        )

        # Return top-K with updated scores
        result: list[RetrievedChunk] = []
        for score, chunk in scored_chunks[:k]:
            result.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source_lang=chunk.source_lang,
                    score=float(score),
                    strategy=chunk.strategy,
                )
            )

        return result
