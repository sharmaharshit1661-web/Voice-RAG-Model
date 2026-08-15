"""
Chunking strategy protocol and shared utilities.

Every chunking strategy implements the ChunkingStrategy protocol so the
IndexBuilder can accept any strategy via dependency injection (Strategy pattern).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable
from app.schemas import Passage, Chunk


@runtime_checkable
class ChunkingStrategy(Protocol):
    """Interface every chunking strategy must satisfy."""

    @property
    def name(self) -> str:
        """Unique identifier for this strategy (used in chunk_id and logs)."""
        ...

    def chunk(self, passage: Passage) -> list[Chunk]:
        """Split a single passage into one or more chunks."""
        ...
