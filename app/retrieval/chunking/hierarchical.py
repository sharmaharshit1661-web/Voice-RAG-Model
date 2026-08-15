"""
Hierarchical / auto-merging chunking strategy.

Builds a parent-child chunk structure: passages are the parents, sentences are
the children. If multiple child chunks under the same parent match a query,
the parent is promoted as context — reducing redundant near-duplicate chunks
in the result set.
"""

from __future__ import annotations

import re
from app.schemas import Passage, Chunk


def _split_sentences(text: str) -> list[str]:
    """Simple multilingual sentence splitter."""
    sentences = re.split(r'(?<=[.!?।॥])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


class HierarchicalStrategy:
    """
    Parent-child chunker with auto-merge support.

    Creates two levels:
    - Parent chunks (full passage)
    - Child chunks (individual sentences or small sentence groups)

    During retrieval, if multiple children from the same parent score highly,
    the parent is promoted. This deduplication is handled by the retrieval
    service, not here — this strategy just builds the hierarchy.
    """

    def __init__(self, child_group_size: int = 2):
        """
        Args:
            child_group_size: Number of sentences per child chunk.
        """
        self._group_size = child_group_size

    @property
    def name(self) -> str:
        return "hierarchical"

    def chunk(self, passage: Passage) -> list[Chunk]:
        text = passage.text.strip()
        if not text:
            return []

        parent_id = f"{passage.passage_id}_{self.name}_parent"

        # Parent chunk — the full passage
        parent = Chunk(
            chunk_id=parent_id,
            text=text,
            source_lang=passage.source_lang,
            target_lang=passage.target_lang,
            strategy=self.name,
            parent_id=None,
            metadata={"is_parent": True},
        )

        sentences = _split_sentences(text)

        if len(sentences) <= self._group_size:
            # Too short to split further — return only the parent
            return [parent]

        # Child chunks — sentence groups
        children: list[Chunk] = []
        for i in range(0, len(sentences), self._group_size):
            group = sentences[i : i + self._group_size]
            child = Chunk(
                chunk_id=f"{passage.passage_id}_{self.name}_child_{i // self._group_size}",
                text=" ".join(group),
                source_lang=passage.source_lang,
                target_lang=passage.target_lang,
                strategy=self.name,
                parent_id=parent_id,
                metadata={
                    "is_parent": False,
                    "sentence_start": i,
                    "sentence_end": min(i + self._group_size, len(sentences)),
                },
            )
            children.append(child)

        # Return parent first, then children
        return [parent] + children
