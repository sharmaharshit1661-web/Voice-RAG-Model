"""
Semantic chunking: split on embedding-similarity breakpoints between sentences.

Instead of cutting at fixed token counts, this strategy detects topic shifts by
comparing adjacent sentence embeddings and splitting where similarity drops below
a threshold. This avoids cutting a coherent idea in half.
"""

from __future__ import annotations

import numpy as np
from app.schemas import Passage, Chunk


def _split_sentences(text: str) -> list[str]:
    """
    Simple multilingual sentence splitter.
    Splits on sentence-ending punctuation followed by whitespace.
    Works across scripts (Devanagari uses '।' as sentence terminator).
    """
    import re
    # Split on common sentence terminators across Latin and Indic scripts
    sentences = re.split(r'(?<=[.!?।॥])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


class SemanticChunkingStrategy:
    """
    Embedding-similarity breakpoint chunker.

    Workflow:
    1. Split passage into sentences.
    2. Embed each sentence using the shared embedding model.
    3. Compute cosine similarity between consecutive sentence embeddings.
    4. Split where similarity drops below the threshold (topic boundary).
    5. Merge resulting groups into chunks.
    """

    def __init__(
        self,
        embedding_fn=None,
        similarity_threshold: float = 0.5,
        min_chunk_sentences: int = 2,
    ):
        self._embed = embedding_fn  # injected at runtime to avoid circular imports
        self._threshold = similarity_threshold
        self._min_sentences = min_chunk_sentences

    @property
    def name(self) -> str:
        return "semantic"

    def set_embedding_fn(self, fn):
        """Set the embedding function (called after model is loaded)."""
        self._embed = fn

    def chunk(self, passage: Passage) -> list[Chunk]:
        text = passage.text.strip()
        if not text:
            return []

        sentences = _split_sentences(text)

        # If too few sentences, return as single chunk
        if len(sentences) <= self._min_sentences:
            return [
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_0",
                    text=text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                )
            ]

        # Embed all sentences
        if self._embed is None:
            # Fallback: treat entire passage as one chunk if no embedder available
            return [
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_0",
                    text=text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                )
            ]

        embeddings = self._embed(sentences)
        if isinstance(embeddings, list):
            embeddings = np.array(embeddings)

        # Compute cosine similarities between consecutive sentences
        breakpoints: list[int] = []
        for i in range(len(embeddings) - 1):
            sim = np.dot(embeddings[i], embeddings[i + 1]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1]) + 1e-8
            )
            if sim < self._threshold:
                breakpoints.append(i + 1)

        # Build chunks from breakpoints
        groups: list[list[str]] = []
        prev = 0
        for bp in breakpoints:
            group = sentences[prev:bp]
            if group:
                groups.append(group)
            prev = bp
        # Last group
        if prev < len(sentences):
            groups.append(sentences[prev:])

        # Merge tiny groups with their neighbors
        merged: list[list[str]] = []
        for group in groups:
            if merged and len(merged[-1]) < self._min_sentences:
                merged[-1].extend(group)
            else:
                merged.append(group)

        # If last group is too small, merge back
        if len(merged) > 1 and len(merged[-1]) < self._min_sentences:
            merged[-2].extend(merged[-1])
            merged.pop()

        chunks: list[Chunk] = []
        for idx, group in enumerate(merged):
            chunks.append(
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_{idx}",
                    text=" ".join(group),
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                )
            )

        return chunks
