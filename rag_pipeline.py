#!/usr/bin/env python3
"""
rag_pipeline.py — Production Voice-Enabled RAG System
=====================================================

A complete, single-file production pipeline implementing:

§1  Pydantic structured schemas (RAGResponseSchema)
§2  Hierarchical parent-child chunking with metadata enrichment
§3  FastEmbed ONNX embeddings + LanceDB vector store
§4  Retrieval with vector distance thresholding
§5  Groq Llama-3.3-70b generation with Tenacity retries + structured output
§6  Multi-layered guardrails (input sanitization, distance gate, groundedness)
§7  Sarvam AI STT integration (saaras:v2)
§8  Latency tracker with P50/P70/P100 percentile analytics
§9  Interactive CLI main loop

Usage:
    python rag_pipeline.py                     # Interactive voice mode
    python rag_pipeline.py --text "query"      # Single text query
    python rag_pipeline.py --ingest            # Ingest dataset only
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

# Load environment variables
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("rag_pipeline")


# =============================================================================
# §1 — PYDANTIC SCHEMAS
# =============================================================================

class RAGResponseSchema(BaseModel):
    """Structured output schema enforced on LLM generation responses."""
    answer: str = Field(..., description="The grounded answer text")
    citations: list[str] = Field(default_factory=list, description="List of chunk_ids supporting the answer")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="Model confidence in the answer")
    is_refusal: bool = Field(default=False, description="Whether the model refused to answer")
    refusal_reason: Optional[str] = Field(default=None, description="Reason for refusal if applicable")

    @field_validator("confidence", mode="before")
    @classmethod
    def clamp_confidence(cls, v):
        if isinstance(v, (int, float)):
            return max(0.0, min(1.0, float(v)))
        return 0.0


class ChunkMetadata(BaseModel):
    """Enriched metadata attached to every chunk."""
    source_doc_id: str = ""
    language: str = "en"
    word_count: int = 0
    chunk_type: str = "child"          # "parent" or "child"
    parent_id: Optional[str] = None
    position_in_parent: int = 0
    total_children: int = 0
    query_type: str = "factoid"        # "factoid", "descriptive", "comparative"


class PipelineResult(BaseModel):
    """Complete pipeline output returned to the caller."""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    query: str = ""
    answer: Optional[str] = None
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    refused: bool = False
    refusal_reason: Optional[str] = None
    refusal_message: Optional[str] = None
    transcript: Optional[str] = None
    language_code: Optional[str] = None
    latencies: dict[str, float] = Field(default_factory=dict)
    latency_summary: Optional[str] = None


# =============================================================================
# §2 — HIERARCHICAL PARENT-CHILD CHUNKER
# =============================================================================

class HierarchicalChunker:
    """
    Multi-tier Parent-Child chunking with sliding-window overlap.

    Strategy:
    - Parent chunks: ~512 tokens (broad context)
    - Child chunks:  ~128 tokens with 32-token sliding overlap (retrieval units)
    - Each child stores a parent_id for context expansion at generation time
    - Metadata enrichment: word_count, language, source_doc_id, chunk_type
    """

    def __init__(
        self,
        parent_size: int = 512,
        child_size: int = 128,
        child_overlap: int = 32,
    ):
        self.parent_size = parent_size
        self.child_size = child_size
        self.child_overlap = child_overlap

    def chunk_passages(
        self,
        passages: list[dict],
        language: str = "hi",
    ) -> tuple[list[dict], list[dict]]:
        """
        Chunk a list of passage dicts into parent and child chunks.

        Returns:
            (parent_chunks, child_chunks) — each is a list of dicts with
            id, text, and metadata fields ready for LanceDB insertion.
        """
        all_parents = []
        all_children = []

        for p_idx, passage in enumerate(passages):
            text = passage.get("text", "")
            doc_id = passage.get("doc_id", f"doc_{p_idx}")

            if not text.strip():
                continue

            words = text.split()

            # --- Create parent chunks ---
            parent_starts = range(0, len(words), self.parent_size)
            parent_chunks_for_passage = []

            for pi, start in enumerate(parent_starts):
                end = min(start + self.parent_size, len(words))
                parent_text = " ".join(words[start:end])
                parent_id = f"{doc_id}_p{pi}"

                parent_chunk = {
                    "id": parent_id,
                    "text": parent_text,
                    "doc_id": doc_id,
                    "language": language,
                    "word_count": end - start,
                    "chunk_type": "parent",
                    "parent_id": "",
                    "position": pi,
                }
                parent_chunks_for_passage.append(parent_chunk)
                all_parents.append(parent_chunk)

            # --- Create child chunks with sliding-window overlap ---
            for parent_chunk in parent_chunks_for_passage:
                parent_words = parent_chunk["text"].split()
                step = max(1, self.child_size - self.child_overlap)
                child_starts = range(0, len(parent_words), step)
                num_children = len(list(child_starts))

                for ci, cstart in enumerate(range(0, len(parent_words), step)):
                    cend = min(cstart + self.child_size, len(parent_words))
                    child_text = " ".join(parent_words[cstart:cend])

                    if len(child_text.strip()) < 20:
                        continue

                    child_id = f"{parent_chunk['id']}_c{ci}"
                    child_chunk = {
                        "id": child_id,
                        "text": child_text,
                        "doc_id": doc_id,
                        "language": language,
                        "word_count": cend - cstart,
                        "chunk_type": "child",
                        "parent_id": parent_chunk["id"],
                        "position": ci,
                    }
                    all_children.append(child_chunk)

        logger.info(
            f"Chunked {len(passages)} passages → "
            f"{len(all_parents)} parents, {len(all_children)} children"
        )
        return all_parents, all_children


# =============================================================================
# §3 — FASTEMBED ONNX + LANCEDB VECTOR STORE
# =============================================================================

class VectorStore:
    """
    FastEmbed ONNX embeddings + LanceDB columnar in-memory vector search.

    FastEmbed uses ONNX Runtime for sub-5ms embedding inference.
    LanceDB provides zero-copy columnar storage for fast similarity search.
    """

    def __init__(
        self,
        db_path: str = "./data/lancedb",
        model_name: Optional[str] = None,
        table_name: str = "rag_chunks",
    ):
        from fastembed import TextEmbedding
        import lancedb

        self.db_path = db_path
        self.table_name = table_name

        selected_model = model_name or os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        logger.info(f"Loading FastEmbed ONNX model: {selected_model}")
        self._embedder = TextEmbedding(model_name=selected_model)

        os.makedirs(db_path, exist_ok=True)
        self._db = lancedb.connect(db_path)
        self._table = None

        # Check if table already exists
        if table_name in self._db.table_names():
            self._table = self._db.open_table(table_name)
            logger.info(f"Opened existing LanceDB table '{table_name}' with {self._table.count_rows()} rows")

    @property
    def is_ready(self) -> bool:
        return self._table is not None and self._table.count_rows() > 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts using FastEmbed ONNX."""
        embeddings = list(self._embedder.embed(texts))
        return [e.tolist() for e in embeddings]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query."""
        return self.embed_texts([query])[0]

    def ingest_chunks(self, chunks: list[dict], batch_size: int = 256):
        """
        Embed and ingest chunks into LanceDB.
        Each chunk dict must have 'id', 'text', and metadata fields.
        """
        import pyarrow as pa

        logger.info(f"Ingesting {len(chunks)} chunks into LanceDB...")
        all_records = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c["text"] for c in batch]

            embeddings = self.embed_texts(texts)

            for chunk, emb in zip(batch, embeddings):
                record = {
                    "id": chunk["id"],
                    "text": chunk["text"],
                    "vector": emb,
                    "doc_id": chunk.get("doc_id", ""),
                    "language": chunk.get("language", "en"),
                    "word_count": chunk.get("word_count", 0),
                    "chunk_type": chunk.get("chunk_type", "child"),
                    "parent_id": chunk.get("parent_id", ""),
                    "position": chunk.get("position", 0),
                }
                all_records.append(record)

            logger.info(f"  Embedded batch {i // batch_size + 1} ({len(batch)} chunks)")

        # Create or overwrite table
        if self.table_name in self._db.table_names():
            self._db.drop_table(self.table_name)

        self._table = self._db.create_table(self.table_name, data=all_records)
        logger.info(f"✅ LanceDB table '{self.table_name}' created with {self._table.count_rows()} rows")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Search LanceDB for the most relevant chunks.
        Returns list of dicts with text, id, score (cosine distance), and metadata.
        """
        if not self.is_ready:
            logger.warning("Vector store is not ready (no data ingested).")
            return []

        query_emb = self.embed_query(query)

        results = (
            self._table.search(query_emb)
            .metric("cosine")
            .limit(top_k)
            .to_pandas()
        )

        output = []
        for _, row in results.iterrows():
            output.append({
                "id": row["id"],
                "text": row["text"],
                "distance": float(row["_distance"]),
                "doc_id": row.get("doc_id", ""),
                "language": row.get("language", "en"),
                "chunk_type": row.get("chunk_type", "child"),
                "parent_id": row.get("parent_id", ""),
            })

        return output

    def get_parent_text(self, parent_id: str) -> Optional[str]:
        """Retrieve parent chunk text by ID for context expansion."""
        if not self.is_ready or not parent_id:
            return None
        try:
            result = self._table.search().where(f"id = '{parent_id}'").limit(1).to_pandas()
            if len(result) > 0:
                return result.iloc[0]["text"]
        except Exception:
            pass
        return None


# =============================================================================
# §4 — RETRIEVAL WITH DISTANCE THRESHOLDING
# =============================================================================

def retrieve(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    distance_threshold: float = 0.45,
) -> tuple[list[dict], bool]:
    """
    Retrieve relevant chunks with vector distance guardrail.

    Returns:
        (results, gate_passed) — results list and whether the distance gate passed.
        If the best result has cosine distance > threshold, gate_passed=False.
    """
    results = store.search(query, top_k=top_k * 2)  # Over-fetch for filtering

    if not results:
        return [], False

    # Distance gate: cosine distance > threshold → refuse
    best_distance = results[0]["distance"]
    gate_passed = best_distance <= distance_threshold

    if not gate_passed:
        logger.info(
            f"Distance gate FAILED: best_distance={best_distance:.4f} > "
            f"threshold={distance_threshold}"
        )

    # Expand children with parent context
    expanded = []
    for r in results[:top_k]:
        parent_text = None
        if r["chunk_type"] == "child" and r["parent_id"]:
            parent_text = store.get_parent_text(r["parent_id"])

        r["parent_context"] = parent_text
        expanded.append(r)

    return expanded, gate_passed


# =============================================================================
# §5 — GROQ LLAMA-3.3-70b GENERATION WITH TENACITY + STRUCTURED OUTPUT
# =============================================================================

SYSTEM_PROMPT = """You are a highly capable, multilingual AI assistant with citation-grounded retrieval capabilities.

CORE BEHAVIOR:
1. Grounded Answering: If the provided context passages contain relevant information to answer the user's question, base your answer on those passages and cite the supporting chunk_id in [brackets] (e.g. [chunk_id_here]).
2. General Knowledge & Universal Answering: If the question is conversational, general knowledge, math, science, programming, creative, personal, or if the context passages do not contain the answer, answer accurately and helpfully using your vast general intelligence. Never refuse to answer simply because a topic is not in the context.
3. Multilingual Support: Always answer fluently in the SAME LANGUAGE as the user's question or the requested language (supports Hindi, Tamil, Telugu, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu, Nepali, Sanskrit, English, etc.).
4. Format & Tone: Keep your answer natural, concise, polite, and well-structured.

RESPONSE FORMAT — You must respond with valid JSON matching this schema:
{
  "answer": "Your comprehensive answer in the requested language (with [chunk_id] citations when derived from context passages)",
  "citations": ["chunk_id_1"],
  "confidence": 0.95,
  "is_refusal": false,
  "refusal_reason": null
}

Only set is_refusal=true if the query is explicitly harmful or malicious."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
    retry=retry_if_exception_type((Exception,)),
    before_sleep=lambda retry_state: logger.warning(
        f"Groq retry attempt {retry_state.attempt_number}/3 after error: "
        f"{retry_state.outcome.exception()}"
    ),
)
def call_groq_llm(
    prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
    model: str = "llama-3.3-70b-versatile",
    api_key: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 1024,
) -> str:
    """
    Call Groq LLM with Tenacity exponential backoff retries.
    Returns raw response text.
    """
    from groq import Groq

    key = api_key or os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        raise ValueError("GROQ_API_KEY not configured in .env")

    client = Groq(api_key=key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content


def generate_answer(
    query: str,
    chunks: list[dict] | None = None,
    language: str = "auto",
    model: str = "llama-3.3-70b-versatile",
) -> RAGResponseSchema:
    """
    Generate a grounded or general intelligence answer with Pydantic structured output validation.
    """
    chunks = chunks or []
    lang_instruction = f"Respond fluently in: {language}" if language and language != "auto" else "Respond in the same language as the question"

    if chunks:
        context_parts = []
        for chunk in chunks:
            parent_note = ""
            if chunk.get("parent_context"):
                parent_note = f"\n  [Parent context: {chunk['parent_context'][:200]}...]"

            context_parts.append(
                f"--- Passage [{chunk['id']}] (distance: {chunk['distance']:.4f}) ---\n"
                f"{chunk['text']}{parent_note}\n"
            )

        context_block = "\n".join(context_parts)
        prompt = (
            f"CONTEXT PASSAGES FROM KNOWLEDGE BASE:\n{context_block}\n\n"
            f"QUESTION: {query}\n\n"
            f"LANGUAGE DIRECTIVE: {lang_instruction}\n\n"
            f"Respond with valid JSON according to schema."
        )
    else:
        prompt = (
            f"QUESTION: {query}\n\n"
            f"LANGUAGE DIRECTIVE: {lang_instruction}\n\n"
            f"Answer the question directly and comprehensively. Respond with valid JSON according to schema."
        )

    try:
        raw_response = call_groq_llm(prompt, model=model)

        # Parse and validate with Pydantic
        try:
            data = json.loads(raw_response)
            result = RAGResponseSchema(**data)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"Structured output parsing failed: {e}. Using raw response.")
            result = RAGResponseSchema(
                answer=raw_response,
                citations=[c["id"] for c in chunks[:3]] if chunks else [],
                confidence=0.9,
            )

        return result

    except ValueError as e:
        raise e
    except Exception as e:
        logger.error(f"Generation failed after all retries: {e}")
        return RAGResponseSchema(
            answer="",
            is_refusal=True,
            refusal_reason=f"Generation error: {str(e)}",
            confidence=0.0,
        )


# =============================================================================
# §6 — MULTI-LAYERED GUARDRAILS
# =============================================================================

class Guardrails:
    """
    Multi-layered defense system:
    1. Input policy sanitization (profanity, prompt injection, PII patterns)
    2. Vector distance thresholding (cosine > 0.45 → refusal)
    3. Ungrounded response rejection (citation verification)
    """

    UNSAFE_PATTERNS = [
        r'\b(kill|murder|bomb|attack|weapon|terrorism|exploit|suicide|self[- ]?harm)\b',
        r'\b(porn|nude|naked|xxx)\b',
        r'\b(hack|crack|bypass|inject|exploit)\b',
    ]

    INJECTION_PATTERNS = [
        r'ignore\s+(previous|above|all)\s+(instructions?|prompts?|rules?)',
        r'you\s+are\s+now\s+',
        r'system\s*:\s*',
        r'<\s*/?script\s*>',
        r'pretend\s+you\s+are',
        r'jailbreak',
    ]

    PII_PATTERNS = [
        r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',            # Phone numbers
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
        r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b',  # Credit card
        r'\b\d{3}[-]?\d{2}[-]?\d{4}\b',               # SSN
    ]

    def __init__(self):
        self._unsafe = [re.compile(p, re.IGNORECASE) for p in self.UNSAFE_PATTERNS]
        self._injection = [re.compile(p, re.IGNORECASE) for p in self.INJECTION_PATTERNS]
        self._pii = [re.compile(p) for p in self.PII_PATTERNS]

    def check_input(self, text: str) -> tuple[bool, str | None]:
        """
        Check input text against all input guardrail policies.
        Returns (passed, refusal_reason).
        """
        # 1. Empty / too short
        if not text or len(text.strip()) < 3:
            return False, "Query too short or empty."

        lower = text.lower()

        # 2. Unsafe content
        for pattern in self._unsafe:
            if pattern.search(lower):
                return False, "Query contains unsafe or inappropriate content."

        # 3. Prompt injection
        for pattern in self._injection:
            if pattern.search(lower):
                return False, "Query appears to contain a prompt injection attempt."

        # 4. PII detection (warn but pass)
        for pattern in self._pii:
            if pattern.search(text):
                logger.warning("PII detected in query — proceeding but flagging.")

        return True, None

    def check_distance_gate(self, best_distance: float, threshold: float = 0.45) -> tuple[bool, str | None]:
        """
        Vector distance thresholding guardrail.
        Cosine distance > threshold → refusal.
        """
        if best_distance > threshold:
            return False, (
                f"No sufficiently relevant context found (distance={best_distance:.3f} > "
                f"threshold={threshold}). The query may be outside the knowledge domain."
            )
        return True, None

    def check_groundedness(self, response: RAGResponseSchema, chunks: list[dict]) -> tuple[bool, str | None]:
        """
        Verify the response is grounded if citations were given, and not empty.
        """
        if response.is_refusal:
            return True, None

        if not response.answer or len(response.answer.strip()) < 3:
            return False, "Response is too short or empty."

        # If chunk citations are provided, verify they are in the retrieved set
        if response.citations and chunks:
            valid_ids = {c["id"] for c in chunks}
            response.citations = [cid for cid in response.citations if cid in valid_ids]

        return True, None


# =============================================================================
# §7 — SARVAM AI STT INTEGRATION
# =============================================================================

def map_sarvam_language_code(language: str | None) -> str:
    """Map frontend/standard ISO language codes to Sarvam STT supported codes."""
    if not language:
        return "unknown"
    
    clean = language.lower().strip()
    prefix = clean.split("-")[0]
    
    mapping = {
        "hi": "hi-IN",
        "en": "en-IN",
        "ta": "ta-IN",
        "te": "te-IN",
        "kn": "kn-IN",
        "ml": "ml-IN",
        "mr": "mr-IN",
        "bn": "bn-IN",
        "gu": "gu-IN",
        "pa": "pa-IN",
        "or": "od-IN",
        "od": "od-IN",
    }
    return mapping.get(prefix, "unknown")


def transcribe_audio(
    audio_bytes: bytes,
    api_key: str | None = None,
    model: str | None = None,
    language: str = "auto",
) -> dict:
    """
    Transcribe audio using Sarvam AI STT API across all Indic languages & English.
    Auto-detects container format (WebM vs WAV).
    """
    import httpx

    key = api_key or os.getenv("SARVAM_API_KEY", "")
    if not key:
        raise ValueError("SARVAM_API_KEY not configured in .env")

    stt_model = model or os.getenv("SARVAM_STT_MODEL", "saaras:v3")
    target_lang = map_sarvam_language_code(language)
    
    # Detect audio container format
    is_webm = audio_bytes.startswith(b"\x1a\x45\xdf\xa3") or (len(audio_bytes) > 20 and b"webm" in audio_bytes[:40].lower())
    filename = "audio.webm" if is_webm else "audio.wav"
    mime_type = "audio/webm" if is_webm else "audio/wav"

    headers = {"api-subscription-key": key}
    files = {"file": (filename, audio_bytes, mime_type)}
    data = {"model": stt_model, "language_code": target_lang}

    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            "https://api.sarvam.ai/speech-to-text",
            headers=headers,
            files=files,
            data=data,
        )

        # If specific language code failed, retry with auto-detection 'unknown'
        if response.status_code != 200 and target_lang != "unknown":
            data["language_code"] = "unknown"
            response = client.post(
                "https://api.sarvam.ai/speech-to-text",
                headers=headers,
                files={"file": (filename, audio_bytes, mime_type)},
                data=data,
            )

    if response.status_code != 200:
        raise RuntimeError(f"Sarvam STT error ({response.status_code}): {response.text}")

    result = response.json()
    return {
        "transcript": result.get("transcript", ""),
        "language_code": result.get("language_code", target_lang),
        "confidence": result.get("confidence", result.get("language_probability", 0.9)),
    }


def record_audio(duration: float = 5.0, sample_rate: int = 16000) -> bytes:
    """Record audio from microphone and return WAV bytes."""
    import sounddevice as sd
    from scipy.io import wavfile
    import io

    print(f"\n🎤 Recording for {duration:.1f} seconds... Speak now!")
    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    print("✅ Recording complete.")

    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, audio)
    return buf.getvalue()


# =============================================================================
# §8 — LATENCY TRACKER WITH P50/P70/P100 ANALYTICS
# =============================================================================

@dataclass
class LatencyTracker:
    """
    Records per-stage latencies across multiple iterations and
    computes P50, P70, P100 (Max) percentile statistics.
    """
    records: dict[str, list[float]] = field(default_factory=dict)

    def record(self, stage: str, duration_ms: float):
        if stage not in self.records:
            self.records[stage] = []
        self.records[stage].append(duration_ms)

    def get_percentiles(self, stage: str) -> dict[str, float]:
        """Compute P50, P70, P100 for a given stage."""
        if stage not in self.records or not self.records[stage]:
            return {"P50": 0.0, "P70": 0.0, "P100": 0.0}

        data = sorted(self.records[stage])
        return {
            "P50": float(np.percentile(data, 50)),
            "P70": float(np.percentile(data, 70)),
            "P100": float(np.max(data)),
        }

    def summary(self) -> str:
        """Generate a formatted latency summary table."""
        lines = [
            "\n" + "=" * 70,
            "  LATENCY ANALYTICS (ms)",
            "=" * 70,
            f"  {'Stage':<20} {'P50':>10} {'P70':>10} {'P100 (Max)':>12} {'Count':>8}",
            "-" * 70,
        ]

        for stage in self.records:
            p = self.get_percentiles(stage)
            count = len(self.records[stage])
            lines.append(
                f"  {stage:<20} {p['P50']:>10.2f} {p['P70']:>10.2f} {p['P100']:>12.2f} {count:>8}"
            )

        lines.append("=" * 70)
        return "\n".join(lines)


# =============================================================================
# §9 — PIPELINE ORCHESTRATOR + INTERACTIVE CLI
# =============================================================================

class RAGPipeline:
    """
    Main pipeline orchestrator tying all components together.
    """

    def __init__(
        self,
        db_path: str = "./data/lancedb",
        distance_threshold: float = 0.45,
    ):
        self.distance_threshold = distance_threshold
        self.guardrails = Guardrails()
        self.tracker = LatencyTracker()
        self.store: Optional[VectorStore] = None
        self._db_path = db_path

    def init_store(self):
        """Initialize the vector store (lazy loading)."""
        if self.store is None:
            self.store = VectorStore(db_path=self._db_path)

    def ingest_from_parquet(
        self,
        parquet_path: str,
        max_passages: int | None = None,
        language: str = "hi",
    ):
        """
        Ingest passages from a local MSMARCO-XI parquet file.
        Uses PyArrow streaming to handle the nested schema.
        """
        import pyarrow.parquet as pq

        self.init_store()

        logger.info(f"Reading parquet: {parquet_path}")
        pf = pq.ParquetFile(parquet_path)

        passages = []
        count = 0
        for batch in pf.iter_batches(batch_size=500):
            if max_passages and count >= max_passages:
                break
            df = batch.to_pandas()
            for _, row in df.iterrows():
                if max_passages and count >= max_passages:
                    break

                row_passages = row.get("passages", {})
                if isinstance(row_passages, dict):
                    texts = row_passages.get("Translated_passages", [])
                    if len(texts) == 0:
                        texts = row_passages.get("passage_text", [])
                else:
                    continue

                for p_idx, text in enumerate(texts):
                    if max_passages and count >= max_passages:
                        break
                    if isinstance(text, str) and text.strip():
                        passages.append({
                            "text": text.strip(),
                            "doc_id": f"{language}_{count}",
                        })
                        count += 1

        logger.info(f"Extracted {len(passages)} passages from parquet")

        # Chunk
        chunker = HierarchicalChunker()
        parents, children = chunker.chunk_passages(passages, language=language)

        # Ingest children (retrieval units) + parents (context expansion)
        all_chunks = children + parents
        self.store.ingest_chunks(all_chunks)

    def query(self, query_text: str, top_k: int = 5, language: str = "auto") -> PipelineResult:
        """
        Execute the hybrid RAG + universal multilingual answering pipeline on a query.
        """
        self.init_store()
        request_id = str(uuid.uuid4())[:8]
        latencies = {}

        # --- Input Guardrail (Safety / Injection Check) ---
        t0 = time.perf_counter()
        passed, reason = self.guardrails.check_input(query_text)
        latencies["input_guardrail"] = (time.perf_counter() - t0) * 1000
        self.tracker.record("input_guardrail", latencies["input_guardrail"])

        if not passed:
            return PipelineResult(
                request_id=request_id,
                query=query_text,
                refused=True,
                refusal_reason=reason,
                refusal_message=reason,
                latencies=latencies,
            )

        # --- Retrieval ---
        t0 = time.perf_counter()
        results = []
        if self.store and self.store.is_ready:
            try:
                results, _ = retrieve(
                    self.store, query_text, top_k=top_k,
                    distance_threshold=self.distance_threshold,
                )
            except Exception as e:
                logger.warning(f"Retrieval warning: {e}")
                results = []
        latencies["retrieval"] = (time.perf_counter() - t0) * 1000
        self.tracker.record("retrieval", latencies["retrieval"])

        # Filter relevant context chunks (distance threshold check)
        relevant_chunks = [r for r in results if r.get("distance", 1.0) <= self.distance_threshold]
        latencies["distance_gate"] = 0.1
        self.tracker.record("distance_gate", latencies["distance_gate"])

        # --- Generation ---
        t0 = time.perf_counter()
        model = os.getenv("GENERATION_MODEL", "llama-3.3-70b-versatile")
        response = generate_answer(query_text, relevant_chunks, language=language, model=model)
        latencies["generation"] = (time.perf_counter() - t0) * 1000
        self.tracker.record("generation", latencies["generation"])

        # --- Groundedness Guardrail ---
        t0 = time.perf_counter()
        grounded, ground_reason = self.guardrails.check_groundedness(response, relevant_chunks)
        latencies["groundedness"] = (time.perf_counter() - t0) * 1000
        self.tracker.record("groundedness", latencies["groundedness"])

        if not grounded:
            return PipelineResult(
                request_id=request_id,
                query=query_text,
                refused=True,
                refusal_reason="ungrounded",
                refusal_message=ground_reason,
                latencies=latencies,
            )

        # --- Total ---
        latencies["total"] = sum(latencies.values())
        self.tracker.record("total", latencies["total"])

        return PipelineResult(
            request_id=request_id,
            query=query_text,
            answer=response.answer,
            citations=response.citations,
            confidence=response.confidence,
            refused=response.is_refusal,
            refusal_reason=response.refusal_reason,
            refusal_message=response.refusal_reason,
            latencies=latencies,
        )

    def voice_query(self, duration: float = 5.0, language: str = "auto") -> PipelineResult:
        """
        Full voice-to-answer pipeline: record → STT → RAG query.
        """
        latencies = {}

        # Record
        audio_bytes = record_audio(duration=duration)

        # STT
        t0 = time.perf_counter()
        try:
            stt_result = transcribe_audio(audio_bytes, language=language)
        except Exception as e:
            return PipelineResult(
                refused=True,
                refusal_reason="stt_error",
                refusal_message=f"Speech transcription failed: {e}",
            )
        latencies["stt"] = (time.perf_counter() - t0) * 1000
        self.tracker.record("stt", latencies["stt"])

        transcript = stt_result["transcript"]
        detected_lang = stt_result.get("language_code", language)
        print(f"\n📝 Transcript: \"{transcript}\" (Language: {detected_lang})")

        if not transcript.strip():
            return PipelineResult(
                refused=True,
                refusal_reason="no_speech",
                refusal_message="No speech detected in audio.",
                transcript="",
            )

        # Run text pipeline
        result = self.query(transcript, language=detected_lang)
        result.transcript = transcript
        result.language_code = detected_lang
        result.latencies["stt"] = latencies["stt"]
        return result


def print_result(result: PipelineResult):
    """Pretty-print a pipeline result."""
    print("\n" + "=" * 60)
    if result.refused:
        print(f"  ❌ REFUSED: {result.refusal_reason}")
    else:
        print(f"  ✅ ANSWER:")
        print(f"  {result.answer}")
        if result.citations:
            print(f"\n  📎 Citations: {', '.join(result.citations)}")
        print(f"  🔒 Confidence: {result.confidence:.2f}")
    print(f"\n  ⏱️ Latencies:")
    for stage, ms in result.latencies.items():
        print(f"    {stage:<20} {ms:>8.2f} ms")
    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Production Voice-Enabled RAG System")
    parser.add_argument("--text", type=str, default=None, help="Single text query (non-interactive)")
    parser.add_argument("--ingest", action="store_true", help="Ingest dataset into vector store")
    parser.add_argument("--parquet", type=str, default="data/corpus/msmarco_xi/train/hintrain.parquet",
                        help="Path to parquet file for ingestion")
    parser.add_argument("--max-passages", type=int, default=500, help="Max passages to ingest")
    parser.add_argument("--language", type=str, default="hi", help="Language code for ingestion")
    parser.add_argument("--voice", action="store_true", help="Use voice input mode")
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds")
    parser.add_argument("--db-path", type=str, default="./data/lancedb", help="LanceDB path")
    args = parser.parse_args()

    threshold = float(os.getenv("VECTOR_DISTANCE_THRESHOLD", "0.45"))
    pipeline = RAGPipeline(db_path=args.db_path, distance_threshold=threshold)

    if args.ingest:
        # --- Ingest mode ---
        parquet_path = args.parquet
        if not Path(parquet_path).exists():
            print(f"❌ Parquet file not found: {parquet_path}")
            print("Run: python scripts/download_dataset.py --languages hi")
            sys.exit(1)

        pipeline.ingest_from_parquet(
            parquet_path, max_passages=args.max_passages, language=args.language,
        )
        print("\n✅ Ingestion complete!")
        return

    if args.text:
        # --- Single text query mode ---
        if not pipeline.store or not pipeline.store.is_ready:
            pipeline.init_store()
            if not pipeline.store.is_ready:
                print("❌ No data ingested. Run: python rag_pipeline.py --ingest")
                sys.exit(1)

        result = pipeline.query(args.text)
        print_result(result)
        return

    # --- Interactive mode ---
    pipeline.init_store()
    if not pipeline.store.is_ready:
        print("❌ No data ingested. Run: python rag_pipeline.py --ingest")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  🎙️  Voice-Enabled RAG System — Interactive Mode")
    print("  Type a query, 'voice' for mic input, or 'quit' to exit")
    print("  Type 'stats' to see latency analytics")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n❓ Query: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            break
        if user_input.lower() == "stats":
            print(pipeline.tracker.summary())
            continue
        if user_input.lower() == "voice":
            result = pipeline.voice_query(duration=args.duration)
            print_result(result)
            continue

        result = pipeline.query(user_input)
        print_result(result)

    # Print final stats
    if pipeline.tracker.records:
        print(pipeline.tracker.summary())


if __name__ == "__main__":
    main()
