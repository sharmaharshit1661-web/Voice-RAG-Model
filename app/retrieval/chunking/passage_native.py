"""
Passage-native chunking: index MSMARCO-XI passages as-is (no re-splitting).

This is the baseline strategy — passages in MSMARCO-XI are already short and
retrieval-scoped, so this tests whether re-chunking even improves recall.
"""

from __future__ import annotations

from app.schemas import Passage, Chunk


class PassageNativeStrategy:
    """No-op splitter: one passage → one chunk."""

    @property
    def name(self) -> str:
        return "passage_native"

    def chunk(self, passage: Passage) -> list[Chunk]:
        return [
            Chunk(
                chunk_id=f"{passage.passage_id}_{self.name}_0",
                text=passage.text.strip(),
                source_lang=passage.source_lang,
                target_lang=passage.target_lang,
                strategy=self.name,
            )
        ]
