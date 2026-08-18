"""
Configuration settings for Edge Voice RAG backend using Pydantic Settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    # App
    app_name: str = "Edge Voice RAG API"
    app_version: str = "2.0.0"
    debug: bool = False
    port: int = 8001
    host: str = "0.0.0.0"
    cors_origins: list[str] = ["*"]

    # LLM (Groq)
    groq_api_key: str = Field(default="", env="GROQ_API_KEY")
    generation_model: str = Field(default="llama-3.1-8b-instant", env="GENERATION_MODEL")
    generation_max_tokens: int = Field(default=256, env="GENERATION_MAX_TOKENS")
    generation_temperature: float = Field(default=0.1, env="GENERATION_TEMPERATURE")

    # STT (Sarvam AI)
    sarvam_api_key: str = Field(default="", env="SARVAM_API_KEY")
    sarvam_stt_model: str = Field(default="saaras:v3", env="SARVAM_STT_MODEL")

    # Embeddings & Vector Store
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        env="EMBEDDING_MODEL",
    )
    lancedb_uri: str = Field(default=str(DATA_DIR / "lancedb"), env="LANCEDB_URI")
    lancedb_table: str = Field(default="rag_chunks", env="LANCEDB_TABLE")
    retrieval_top_k: int = Field(default=5, env="RETRIEVAL_TOP_K")
    distance_threshold: float = Field(default=0.65, env="DISTANCE_THRESHOLD")

    # Cache
    cache_max_size: int = Field(default=500, env="CACHE_MAX_SIZE")

    model_config = {
        "env_file": str(PROJECT_ROOT / ".env"),
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


def get_settings() -> Settings:
    return Settings()
