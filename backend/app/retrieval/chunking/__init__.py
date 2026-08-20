"""Chunking subpackage — exposes all strategies and a factory function."""

from app.retrieval.chunking.base import ChunkingStrategy
from app.retrieval.chunking.passage_native import PassageNativeStrategy
from app.retrieval.chunking.fixed_window import FixedWindowStrategy
from app.retrieval.chunking.semantic import SemanticChunkingStrategy
from app.retrieval.chunking.sentence_window import SentenceWindowStrategy
from app.retrieval.chunking.hierarchical import HierarchicalStrategy


STRATEGY_REGISTRY: dict[str, type] = {
    "passage_native": PassageNativeStrategy,
    "fixed_window": FixedWindowStrategy,
    "semantic": SemanticChunkingStrategy,
    "sentence_window": SentenceWindowStrategy,
    "hierarchical": HierarchicalStrategy,
}


def get_strategy(name: str, **kwargs) -> ChunkingStrategy:
    """Factory: instantiate a chunking strategy by name."""
    cls = STRATEGY_REGISTRY.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown chunking strategy '{name}'. "
            f"Available: {list(STRATEGY_REGISTRY.keys())}"
        )
    return cls(**kwargs)


__all__ = [
    "ChunkingStrategy",
    "PassageNativeStrategy",
    "FixedWindowStrategy",
    "SemanticChunkingStrategy",
    "SentenceWindowStrategy",
    "HierarchicalStrategy",
    "STRATEGY_REGISTRY",
    "get_strategy",
]
