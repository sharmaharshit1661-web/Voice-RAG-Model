"""
Retrieval service — dense (FAISS) + sparse (BM25) search with reciprocal rank
fusion, language filtering, and hierarchical auto-merge support.

This is the online per-request retrieval path (SDD §4.3).
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from app.schemas import RetrievedChunk, RetrievalResult, Chunk
from app.config import get_settings

logger = logging.getLogger(__name__)


class RetrievalService:
    """
    Hybrid retrieval: dense + sparse + reciprocal rank fusion.
    Optionally applies language filtering and hierarchical parent promotion.
    """

    def __init__(
        self,
        index_dir: Path | None = None,
        strategy_name: str | None = None,
        embedding_model: SentenceTransformer | None = None,
    ):
        settings = get_settings()
        self._index_dir = Path(index_dir or settings.index_dir)
        self._strategy = strategy_name or settings.active_chunking_strategy
        self._model = embedding_model or SentenceTransformer(settings.embedding_model)
        self._settings = settings

        strategy_dir = self._index_dir / self._strategy

        # Load FAISS index
        faiss_path = strategy_dir / "faiss.index"
        if faiss_path.exists():
            self._faiss_index = faiss.read_index(str(faiss_path))
            logger.info(f"Loaded FAISS index ({self._faiss_index.ntotal} vectors)")
        else:
            self._faiss_index = None
            logger.warning(f"FAISS index not found at {faiss_path}")

        # Load BM25 index
        bm25_path = strategy_dir / "bm25.pkl"
        if bm25_path.exists():
            with open(bm25_path, "rb") as f:
                self._bm25: BM25Okapi | None = pickle.load(f)
            logger.info("Loaded BM25 index")
        else:
            self._bm25 = None
            logger.warning(f"BM25 index not found at {bm25_path}")

        # Load chunk metadata
        chunks_path = strategy_dir / "chunks.json"
        if chunks_path.exists():
            with open(chunks_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self._chunks = [Chunk(**c) for c in raw]
            logger.info(f"Loaded {len(self._chunks)} chunk metadata entries")
        else:
            self._chunks = []
            logger.warning(f"Chunk metadata not found at {chunks_path}")

        # Load corpus centroid (for off-topic detection)
        centroid_path = strategy_dir / "corpus_centroid.npy"
        if centroid_path.exists():
            self._corpus_centroid = np.load(centroid_path)
        else:
            self._corpus_centroid = None

    @property
    def corpus_centroid(self) -> np.ndarray | None:
        return self._corpus_centroid

    @property
    def is_ready(self) -> bool:
        return self._faiss_index is not None and len(self._chunks) > 0

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string using the shared embedding model."""
        # For multilingual-e5, prepend "query: " at query time
        prefixed = f"query: {query}"
        emb = self._model.encode(
            [prefixed], normalize_embeddings=True
        )
        return np.array(emb[0], dtype=np.float32)

    def retrieve(
        self,
        query_embedding: np.ndarray,
        query_text: str,
        language_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """
        Hybrid retrieval: dense + sparse + RRF fusion.

        Args:
            query_embedding: Pre-computed query embedding.
            query_text: Raw query text for BM25.
            language_filter: If set, only return chunks matching this source_lang.
            top_k: Number of candidates from each search (default from config).

        Returns:
            RetrievalResult with fused, language-filtered chunks.
        """
        k = top_k or self._settings.retrieval_top_k

        # Dense search (FAISS)
        dense_hits = self._dense_search(query_embedding, k=k)

        # Sparse search (BM25)
        sparse_hits = self._sparse_search(query_text, k=k)

        # Reciprocal Rank Fusion
        fused = self._reciprocal_rank_fusion(dense_hits, sparse_hits, k=60)

        # Language filtering
        if language_filter:
            language_hits = [
                (idx, score) for idx, score in fused
                if self._chunks[idx].source_lang == language_filter
            ]
            # A multilingual embedding can retrieve an English passage for a
            # Hindi/Tamil/etc. question.  Prefer same-language evidence, but do
            # not turn a sparse language shard into an avoidable refusal.
            fused = language_hits or fused

        # Hierarchical auto-merge: if multiple children of the same parent
        # appear in top results, promote the parent
        fused = self._auto_merge_parents(fused)

        # Build result
        result_chunks: list[RetrievedChunk] = []
        for idx, score in fused[:k]:
            chunk = self._chunks[idx]
            result_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    source_lang=chunk.source_lang,
                    score=float(score),
                    strategy=chunk.strategy,
                )
            )

        return RetrievalResult(
            query=query_text,
            chunks=result_chunks,
        )

    def _dense_search(
        self, query_embedding: np.ndarray, k: int
    ) -> list[tuple[int, float]]:
        """FAISS inner-product search → list of (chunk_index, score)."""
        if self._faiss_index is None:
            return []

        query_vec = np.array([query_embedding], dtype=np.float32)
        scores, indices = self._faiss_index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:  # FAISS returns -1 for missing results
                results.append((int(idx), float(score)))
        return results

    def _sparse_search(self, query_text: str, k: int) -> list[tuple[int, float]]:
        """BM25 search → list of (chunk_index, score)."""
        if self._bm25 is None:
            return []

        tokenized_query = query_text.lower().split()
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices by score
        top_indices = np.argsort(scores)[::-1][:k]
        results = [(int(idx), float(scores[idx])) for idx in top_indices if scores[idx] > 0]
        return results

    def _reciprocal_rank_fusion(
        self,
        *ranked_lists: list[tuple[int, float]],
        k: int = 60,
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion (RRF) to combine multiple ranked lists.

        RRF score = Σ 1 / (k + rank_i) for each list i where the doc appears.
        """
        rrf_scores: dict[int, float] = {}

        for ranked_list in ranked_lists:
            for rank, (idx, _score) in enumerate(ranked_list):
                if idx not in rrf_scores:
                    rrf_scores[idx] = 0.0
                rrf_scores[idx] += 1.0 / (k + rank + 1)

        # Sort by RRF score descending
        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def _auto_merge_parents(
        self, hits: list[tuple[int, float]]
    ) -> list[tuple[int, float]]:
        """
        Hierarchical auto-merge: if ≥2 children of the same parent appear in
        the top results, replace them with their parent chunk (higher coverage).
        """
        # Build parent_id → child indices mapping
        parent_children: dict[str, list[tuple[int, float]]] = {}
        non_child_hits: list[tuple[int, float]] = []
        parent_index_map: dict[str, int] = {}

        for idx, score in hits:
            if idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if chunk.parent_id:
                if chunk.parent_id not in parent_children:
                    parent_children[chunk.parent_id] = []
                parent_children[chunk.parent_id].append((idx, score))
            else:
                non_child_hits.append((idx, score))
                if chunk.metadata.get("is_parent"):
                    parent_index_map[chunk.chunk_id] = idx

        # Promote parents where ≥2 children matched
        promoted: list[tuple[int, float]] = []
        consumed_children: set[int] = set()

        for parent_id, children in parent_children.items():
            if len(children) >= 2 and parent_id in parent_index_map:
                # Use the max child score for the promoted parent
                max_score = max(s for _, s in children)
                promoted.append((parent_index_map[parent_id], max_score))
                consumed_children.update(idx for idx, _ in children)
            else:
                # Keep children as-is
                for child in children:
                    if child[0] not in consumed_children:
                        promoted.append(child)

        # Combine and re-sort
        merged = non_child_hits + promoted
        merged.sort(key=lambda x: x[1], reverse=True)
        return merged
