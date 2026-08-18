"""
Centralized configuration — loaded from environment variables (.env file).
All tuneable parameters live here so nothing is hardcoded in business logic.
"""

from __future__ import annotations

import os
from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # --- API Keys ---
    mercury_api_key: str = Field(default="", description="Inception Labs Mercury 2 API key")
    sarvam_api_key: str = Field(default="", description="Sarvam AI API subscription key")
    groq_api_key: str = Field(default="", description="Groq API key for LLM generation")

    # --- Model Configuration ---
    embedding_model: str = Field(default="intfloat/multilingual-e5-base")
    reranker_model: str = Field(default="BAAI/bge-reranker-base")
    generation_model: str = Field(default="mercury-2")

    # --- Retrieval Configuration ---
    retrieval_top_k: int = Field(default=20, description="Top-K candidates from dense/sparse search before fusion")
    rerank_top_k: int = Field(default=5, description="Top-K results after reranking")
    bm25_top_k: int = Field(default=20)

    # --- Chunking Configuration ---
    active_chunking_strategy: str = Field(default="sentence_window")
    chunk_size: int = Field(default=256, description="Token window size for fixed-window chunking")
    chunk_overlap: int = Field(default=50, description="Token overlap for fixed-window chunking")

    # --- Guardrail Thresholds ---
    stt_confidence_threshold: float = Field(default=0.4)
    off_topic_similarity_threshold: float = Field(default=0.25)
    retrieval_confidence_threshold: float = Field(default=0.3)
    groundedness_threshold: float = Field(default=0.5)

    # --- Languages ---
    target_languages: str = Field(default="hi,ta,en")

    # --- Latency Budgets (ms) ---
    retrieval_latency_budget_ms: int = Field(default=200)
    generation_timeout_ms: int = Field(default=5000)
    stt_timeout_ms: int = Field(default=10000)

    # --- Retry Configuration ---
    max_retries: int = Field(default=2)
    retry_backoff_base_ms: int = Field(default=100)

    # --- Server ---
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # --- Paths ---
    index_dir: str = Field(default="./data/indices")
    log_dir: str = Field(default="./data/logs")
    corpus_cache_dir: str = Field(default="./data/corpus")

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

    @property
    def target_language_list(self) -> list[str]:
        return [lang.strip() for lang in self.target_languages.split(",")]

    @property
    def index_path(self) -> Path:
        return Path(self.index_dir)

    @property
    def log_path(self) -> Path:
        return Path(self.log_dir)

    @property
    def corpus_cache_path(self) -> Path:
        return Path(self.corpus_cache_dir)


@lru_cache()
def get_settings() -> Settings:
    """Singleton settings instance, cached after first call."""
    return Settings()
