"""
Sentence-window (small-to-big) chunking strategy.

Embed and retrieve at sentence granularity for precision, but return the
surrounding window (±N sentences) as generation context. This gives precise
retrieval hits while providing enough context for the LLM to generate coherent,
grounded answers.
"""

from __future__ import annotations

import re
from app.schemas import Passage, Chunk


def _split_sentences(text: str) -> list[str]:
    """Simple multilingual sentence splitter."""
    sentences = re.split(r'(?<=[.!?।॥])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


class SentenceWindowStrategy:
    """
    Small-to-big chunker.

    Each sentence becomes its own retrievable chunk (for embedding precision),
    but the chunk's text includes a window of surrounding sentences so the
    generation model has enough local context.
    """

    def __init__(self, window_size: int = 2):
        """
        Args:
            window_size: Number of sentences before and after the target
                         sentence to include in the chunk text.
        """
        self._window = window_size

    @property
    def name(self) -> str:
        return "sentence_window"

    def chunk(self, passage: Passage) -> list[Chunk]:
        text = passage.text.strip()
        if not text:
            return []

        sentences = _split_sentences(text)

        if len(sentences) <= 1:
            return [
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_0",
                    text=text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                    metadata={
                        "center_sentence": text,
                        "center_idx": 0,
                        "total_sentences": 1,
                    },
                )
            ]

        chunks: list[Chunk] = []
        for i, sentence in enumerate(sentences):
            # Build the context window
            start = max(0, i - self._window)
            end = min(len(sentences), i + self._window + 1)
            window_text = " ".join(sentences[start:end])

            chunks.append(
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_{i}",
                    text=window_text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                    metadata={
                        "center_sentence": sentence,
                        "center_idx": i,
                        "window_start": start,
                        "window_end": end,
                        "total_sentences": len(sentences),
                    },
                )
            )

        return chunks
