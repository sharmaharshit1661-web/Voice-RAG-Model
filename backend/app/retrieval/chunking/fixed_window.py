"""
Fixed-size token-window chunking with overlap.

Splits passage text into windows of `chunk_size` tokens with `overlap` tokens
of overlap. Establishes a naive baseline that the smarter strategies aim to beat.
"""

from __future__ import annotations

from app.schemas import Passage, Chunk
from app.config import get_settings


class FixedWindowStrategy:
    """Token-window chunker: fixed size with configurable overlap."""

    def __init__(self, chunk_size: int | None = None, overlap: int | None = None):
        settings = get_settings()
        self._chunk_size = chunk_size or settings.chunk_size
        self._overlap = overlap or settings.chunk_overlap

    @property
    def name(self) -> str:
        return "fixed_window"

    def chunk(self, passage: Passage) -> list[Chunk]:
        text = passage.text.strip()
        if not text:
            return []

        # Tokenize by whitespace (language-agnostic, fast)
        words = text.split()

        if len(words) <= self._chunk_size:
            return [
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_0",
                    text=text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                )
            ]

        chunks: list[Chunk] = []
        step = max(1, self._chunk_size - self._overlap)
        idx = 0

        for start in range(0, len(words), step):
            window = words[start : start + self._chunk_size]
            chunk_text = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{passage.passage_id}_{self.name}_{idx}",
                    text=chunk_text,
                    source_lang=passage.source_lang,
                    target_lang=passage.target_lang,
                    strategy=self.name,
                )
            )
            idx += 1

            # Stop if this window reached the end
            if start + self._chunk_size >= len(words):
                break

        return chunks
