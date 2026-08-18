"""
Unified Async RAG Pipeline with FastEmbed, LanceDB, and Groq Streaming Engine.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections import OrderedDict
from typing import AsyncGenerator, Optional

import httpx
import lancedb
import numpy as np
from fastembed import TextEmbedding
from groq import AsyncGroq

from edge_voice_rag.backend.config import Settings, get_settings
from edge_voice_rag.backend.guardrails import (
    check_distance_gate,
    extract_citations,
    sanitize_input,
)
from edge_voice_rag.backend.schemas import (
    LatencyBreakdown,
    QueryResponse,
    RetrievedChunk,
)

logger = logging.getLogger("edge_voice_rag.pipeline")

# Sentence splitter regex supporting English and Indic terminators (।, ?, !, \n)
SENTENCE_SPLIT_REGEX = re.compile(r"([.!|।\n]+)")


class LRUQueryCache:
    """Thread-safe LRU cache for query responses."""

    def __init__(self, maxsize: int = 500):
        self.maxsize = maxsize
        self._cache: OrderedDict[str, QueryResponse] = OrderedDict()
        self._lock = asyncio.Lock()

    def _key(self, query: str, lang: str) -> str:
        return f"{lang.lower().strip()}:{query.lower().strip()}"

    async def get(self, query: str, lang: str) -> Optional[QueryResponse]:
        async with self._lock:
            key = self._key(query, lang)
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    async def set(self, query: str, lang: str, value: QueryResponse):
        async with self._lock:
            key = self._key(query, lang)
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self.maxsize:
                    self._cache.popitem(last=False)
            self._cache[key] = value


class VoiceRAGPipeline:
    """
    Production Next-Gen Voice RAG Pipeline with FastEmbed ONNX,
    LanceDB local vector store, and Groq LPU Token Streaming.
    """

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self.cache = LRUQueryCache(maxsize=self.settings.cache_max_size)

        # Lazy components
        self._embedder: Optional[TextEmbedding] = None
        self._db: Optional[lancedb.DBConnection] = None
        self._table = None
        self._groq_client: Optional[AsyncGroq] = None
        self._http_client: Optional[httpx.AsyncClient] = None

    def _get_embedder(self) -> TextEmbedding:
        if self._embedder is None:
            logger.info(f"Loading FastEmbed ONNX model: {self.settings.embedding_model}")
            self._embedder = TextEmbedding(model_name=self.settings.embedding_model)
        return self._embedder

    def _get_table(self):
        if self._table is None:
            db_path = self.settings.lancedb_uri
            if not os.path.exists(db_path):
                os.makedirs(db_path, exist_ok=True)
            self._db = lancedb.connect(db_path)
            if self.settings.lancedb_table in self._db.table_names():
                self._table = self._db.open_table(self.settings.lancedb_table)
                logger.info(f"Opened LanceDB table '{self.settings.lancedb_table}' with {len(self._table)} rows")
            else:
                logger.warning(f"LanceDB table '{self.settings.lancedb_table}' not found in {db_path}")
                self._table = None
        return self._table

    def _get_groq(self) -> AsyncGroq:
        if self._groq_client is None:
            key = self.settings.groq_api_key
            if not key or key == "your_groq_api_key_here":
                raise ValueError("GROQ_API_KEY is not configured.")
            self._groq_client = AsyncGroq(api_key=key)
        return self._groq_client

    def _get_http(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=15.0)
        return self._http_client

    async def transcribe_audio(self, audio_base64: str, language_code: str = "hi-IN") -> tuple[str, str, float]:
        """
        Transcribe voice via Sarvam AI STT (Saaras v3).
        Returns: (transcript, detected_lang, latency_ms)
        """
        t0 = time.perf_counter()
        sarvam_key = self.settings.sarvam_api_key
        if not sarvam_key or sarvam_key == "your_sarvam_api_key_here":
            raise ValueError("SARVAM_API_KEY is not configured.")

        # Decode base64 audio
        audio_bytes = base64.b64decode(audio_base64)
        client = self._get_http()

        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
        data = {
            "model": self.settings.sarvam_stt_model,
            "language_code": language_code,
        }
        headers = {"api-subscription-key": sarvam_key}

        resp = await client.post(
            "https://api.sarvam.ai/speech-to-text",
            headers=headers,
            data=data,
            files=files,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        if resp.status_code != 200:
            logger.error(f"Sarvam STT failed: {resp.status_code} - {resp.text}")
            raise RuntimeError(f"Sarvam STT error: {resp.text}")

        res_json = resp.json()
        transcript = res_json.get("transcript", "").strip()
        detected_lang = res_json.get("language_code", language_code)
        return transcript, detected_lang, latency_ms

    async def retrieve(self, query: str, top_k: int = 5) -> tuple[list[RetrievedChunk], float, float]:
        """
        Vector search via FastEmbed ONNX + LanceDB.
        Returns: (retrieved_chunks, embed_latency_ms, retrieval_latency_ms)
        """
        # Embed query (runs in threadpool to avoid event loop blocking)
        t_embed_0 = time.perf_counter()
        embedder = self._get_embedder()
        loop = asyncio.get_running_loop()
        embeddings = await loop.run_in_executor(None, lambda: list(embedder.embed([query])))
        query_vector = embeddings[0]
        embed_ms = (time.perf_counter() - t_embed_0) * 1000

        # Vector search in LanceDB
        t_ret_0 = time.perf_counter()
        table = self._get_table()
        chunks: list[RetrievedChunk] = []

        if table is not None:
            results = (
                table.search(query_vector)
                .metric("cosine")
                .limit(top_k)
                .to_pandas()
            )
            for _, row in results.iterrows():
                cid = str(row.get("chunk_id", row.get("id", "")))
                text = str(row.get("text", row.get("chunk_text", "")))
                parent_id = str(row.get("parent_id", "")) if "parent_id" in row else None
                dist = float(row.get("_distance", 0.0))
                chunks.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        text=text,
                        parent_id=parent_id,
                        distance=dist,
                        metadata={},
                    )
                )
        retrieval_ms = (time.perf_counter() - t_ret_0) * 1000
        return chunks, embed_ms, retrieval_ms

    async def stream_rag(
        self,
        query: str,
        language: str = "auto",
        top_k: int = 5,
        stt_latency_ms: float = 0.0,
    ) -> AsyncGenerator[dict, None]:
        """
        Full end-to-end streaming generator yielding SSE-ready events.
        Emits:
          - {"event": "stage", "stage": "...", "duration_ms": ...}
          - {"event": "chunks", "chunks": [...]}
          - {"event": "sentence", "text": "...", "index": N}  <-- In-browser TTS uses this!
          - {"event": "token", "token": "..."}
          - {"event": "done", "response": {...}}
        """
        start_time = time.perf_counter()
        latencies = LatencyBreakdown(stt_ms=stt_latency_ms)

        # 1. Input Sanitization
        is_safe, refusal_reason = sanitize_input(query)
        if not is_safe:
            yield {
                "event": "error",
                "message": refusal_reason or "Input validation failed.",
            }
            return

        yield {"event": "stage", "stage": "input_guardrail", "status": "passed"}

        # 2. Check LRU Cache
        t_cache_0 = time.perf_counter()
        cached = await self.cache.get(query, language)
        latencies.cache_lookup_ms = (time.perf_counter() - t_cache_0) * 1000

        if cached:
            yield {"event": "stage", "stage": "cache_hit", "duration_ms": latencies.cache_lookup_ms}
            yield {"event": "sentence", "text": cached.answer, "index": 0}
            yield {"event": "done", "response": cached.model_dump()}
            return

        # 3. Embedding & Retrieval
        yield {"event": "stage", "stage": "retrieval_started"}
        chunks, embed_ms, ret_ms = await self.retrieve(query, top_k=top_k)
        latencies.embedding_ms = embed_ms
        latencies.retrieval_ms = ret_ms

        yield {
            "event": "stage",
            "stage": "retrieval_completed",
            "embed_ms": embed_ms,
            "retrieval_ms": ret_ms,
            "count": len(chunks),
        }
        yield {"event": "chunks", "chunks": [c.model_dump() for c in chunks]}

        # 4. Distance Gate
        distances = [c.distance for c in chunks]
        is_in_domain = check_distance_gate(distances, threshold=self.settings.distance_threshold)

        # Build context
        if is_in_domain and chunks:
            context_text = "\n\n".join(
                f"[{c.chunk_id}]: {c.text}" for c in chunks
            )
        else:
            context_text = "No relevant domain knowledge found in database. Answer using general factual knowledge if appropriate."

        # 5. Groq Streaming LLM Call
        yield {"event": "stage", "stage": "generation_started"}
        system_prompt = (
            "You are a helpful, accurate multilingual voice assistant. "
            "Your answer will be spoken out loud to the user using text-to-speech. "
            "Keep the response concise, engaging, and under 80 words. "
            "If citing facts from the provided context, include the reference like [chunk_id]. "
            f"Target Language: {language}."
        )

        user_prompt = (
            f"CONTEXT PASSAGES:\n{context_text}\n\n"
            f"USER QUESTION: {query}\n\n"
            "Please provide a direct, concise answer suitable for voice reading."
        )

        groq_client = self._get_groq()
        t_gen_0 = time.perf_counter()
        first_token_received = False
        full_text_buffer = []
        sentence_buffer = ""
        sentence_count = 0

        stream = await groq_client.chat.completions.create(
            model=self.settings.generation_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.generation_temperature,
            max_tokens=self.settings.generation_max_tokens,
            stream=True,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if not delta:
                continue

            if not first_token_received:
                first_token_received = True
                latencies.ttft_ms = (time.perf_counter() - t_gen_0) * 1000
                yield {
                    "event": "stage",
                    "stage": "first_token",
                    "ttft_ms": latencies.ttft_ms,
                }

            full_text_buffer.append(delta)
            sentence_buffer += delta
            yield {"event": "token", "token": delta}

            # Check if sentence terminator is reached -> immediately stream sentence for In-Browser TTS
            parts = SENTENCE_SPLIT_REGEX.split(sentence_buffer)
            if len(parts) > 2:
                # We have at least one complete sentence
                complete_sentence = "".join(parts[:-1]).strip()
                sentence_buffer = parts[-1]  # remaining fragment
                if complete_sentence:
                    sentence_count += 1
                    yield {
                        "event": "sentence",
                        "text": complete_sentence,
                        "index": sentence_count,
                    }

        # Flush remaining sentence buffer
        if sentence_buffer.strip():
            sentence_count += 1
            yield {
                "event": "sentence",
                "text": sentence_buffer.strip(),
                "index": sentence_count,
            }

        latencies.generation_ms = (time.perf_counter() - t_gen_0) * 1000
        latencies.total_pipeline_ms = (time.perf_counter() - start_time) * 1000

        full_answer = "".join(full_text_buffer).strip()
        valid_chunk_ids = {c.chunk_id for c in chunks}
        citations = extract_citations(full_answer, valid_chunk_ids)

        final_response = QueryResponse(
            query=query,
            answer=full_answer,
            language=language,
            confidence=0.95 if is_in_domain else 0.70,
            is_refusal=False,
            citations=citations,
            retrieved_chunks=chunks,
            latencies=latencies,
        )

        # Cache valid response
        await self.cache.set(query, language, final_response)

        yield {"event": "done", "response": final_response.model_dump()}
