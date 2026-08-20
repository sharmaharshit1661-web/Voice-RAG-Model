"""
Index builder — offline pipeline that processes MSMARCO-XI passages through a
chosen chunking strategy, embeds them, and builds FAISS + BM25 indices.

Produces a strategy-specific index that can be loaded at serving time.
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

from app.schemas import Passage, Chunk
from app.retrieval.chunking.base import ChunkingStrategy
from app.config import get_settings

logger = logging.getLogger(__name__)


class IndexBuilder:
    """
    Builds a FAISS dense index and a BM25 sparse index from a set of passages
    using a pluggable ChunkingStrategy.
    """

    def __init__(
        self,
        strategy: ChunkingStrategy,
        embedding_model: Optional[SentenceTransformer] = None,
    ):
        self.strategy = strategy
        settings = get_settings()
        self.model = embedding_model or SentenceTransformer(settings.embedding_model)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    def build(
        self,
        passages: list[Passage],
        output_dir: Path,
        batch_size: int = 64,
    ) -> dict:
        """
        Process passages → chunks → embeddings → FAISS + BM25 indices.

        Returns metadata dict with stats about the built index.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        strategy_dir = output_dir / self.strategy.name
        strategy_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            f"Building index with strategy '{self.strategy.name}' "
            f"for {len(passages)} passages..."
        )

        # 1. Chunk all passages
        all_chunks: list[Chunk] = []
        for passage in passages:
            chunks = self.strategy.chunk(passage)
            all_chunks.extend(chunks)

        logger.info(f"Produced {len(all_chunks)} chunks from {len(passages)} passages.")

        if not all_chunks:
            raise ValueError("No chunks produced — check passages and strategy.")

        # 2. Extract texts for embedding (use "query: " prefix for E5 models)
        chunk_texts = [chunk.text for chunk in all_chunks]

        # For multilingual-e5, prepend "passage: " for indexing
        prefixed_texts = [f"passage: {t}" for t in chunk_texts]

        # 3. Embed in batches
        logger.info(f"Embedding {len(prefixed_texts)} chunks (batch_size={batch_size})...")
        embeddings = self.model.encode(
            prefixed_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # 4. Build FAISS index (IndexFlatIP for inner product on normalized vectors)
        logger.info(f"Building FAISS index (dim={self.embedding_dim})...")
        index = faiss.IndexFlatIP(self.embedding_dim)
        index.add(embeddings)

        # 5. Build BM25 index
        logger.info("Building BM25 index...")
        tokenized_corpus = [text.lower().split() for text in chunk_texts]
        bm25 = BM25Okapi(tokenized_corpus)

        # 6. Save everything
        faiss.write_index(index, str(strategy_dir / "faiss.index"))

        with open(strategy_dir / "bm25.pkl", "wb") as f:
            pickle.dump(bm25, f)

        # Save chunk metadata (needed to map FAISS IDs back to chunk content)
        chunk_metadata = [chunk.model_dump() for chunk in all_chunks]
        with open(strategy_dir / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunk_metadata, f, ensure_ascii=False, indent=2)

        # Compute and save corpus topic centroid (for off-topic detection guardrail)
        centroid = embeddings.mean(axis=0)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
        np.save(strategy_dir / "corpus_centroid.npy", centroid)

        stats = {
            "strategy": self.strategy.name,
            "num_passages": len(passages),
            "num_chunks": len(all_chunks),
            "embedding_dim": self.embedding_dim,
            "languages": list(set(c.source_lang for c in all_chunks)),
        }

        with open(strategy_dir / "index_meta.json", "w") as f:
            json.dump(stats, f, indent=2)

        logger.info(f"Index built: {stats}")
        return stats
