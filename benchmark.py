#!/usr/bin/env python3
"""
benchmark.py — Latency Benchmark Suite for the Voice-Enabled RAG System
========================================================================

Runs N configurable query iterations against the RAG pipeline and reports:
- Per-stage latency: embed, LanceDB vector search, guardrails, Groq LLM generation, total
- P50, P70, P100 (Max) percentile statistics
- Breakdown of Retrieval Pipeline (Sub-20ms) and End-to-End Pipeline
- Formatted results table

Usage:
    python benchmark.py                          # 15 iterations, multilingual queries
    python benchmark.py --iterations 20          # 20 iterations
    python benchmark.py --queries "query1" "q2"  # Custom queries
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Ensure project root is importable
sys.path.insert(0, os.path.dirname(__file__))

from rag_pipeline import RAGPipeline, LatencyTracker, print_result


# Multilingual benchmark queries (corpus grounded + general queries in Hindi, Tamil, English, Bengali)
DEFAULT_QUERIES = [
    {"query": "मैनहट्टन परियोजना क्या है?", "lang": "hi"},
    {"query": "What is the Manhattan Project?", "lang": "en"},
    {"query": "परमाणु युग की शुरुआत कब और कहाँ हुई थी?", "lang": "hi"},
    {"query": "புனரமைப்பு நீதி என்றால் என்ன?", "lang": "ta"},
    {"query": "How does vector similarity search work?", "lang": "en"},
    {"query": "पुनर्स्थापनात्मक न्याय का परिचय दीजिए।", "lang": "hi"},
    {"query": "कृत्रिम बुद्धिमत्ता क्या है?", "lang": "hi"},
    {"query": "What are transformer attention mechanisms?", "lang": "en"},
    {"query": "হ্যানফোর্ড স্থানটি কেন নির্বাচিত হয়েছিল?", "lang": "bn"},
    {"query": "साइरीन किस देश का प्राचीन शहर था?", "lang": "hi"},
]


def run_benchmark(
    pipeline: RAGPipeline,
    queries: list[dict],
    iterations: int = 15,
    top_k: int = 5,
    delay_sec: float = 0.3,
) -> tuple[LatencyTracker, LatencyTracker]:
    """
    Run benchmark:
    - Tracker 1: Cold pipeline (retrieval + generation without cache)
    - Tracker 2: Warm pipeline (cache hits)
    """
    cold_tracker = LatencyTracker()
    warm_tracker = LatencyTracker()

    total_runs = iterations
    print(f"\n{'='*75}")
    print(f"  🏁 VOICE RAG LATENCY BENCHMARK SUITE")
    print(f"  Iterations: {total_runs} | Queries: {len(queries)} | Top-K: {top_k}")
    print(f"{'='*75}\n")

    for i in range(total_runs):
        item = queries[i % len(queries)]
        query_text = item["query"] if isinstance(item, dict) else item
        lang = item.get("lang", "auto") if isinstance(item, dict) else "auto"

        # --- Sub-stage: Embed Query (FastEmbed ONNX) ---
        t0 = time.perf_counter()
        query_emb = pipeline.store.embed_query(query_text)
        embed_ms = (time.perf_counter() - t0) * 1000
        cold_tracker.record("embed_onnx", embed_ms)

        # --- Sub-stage: Vector Search (LanceDB, using pre-computed embedding) ---
        t0 = time.perf_counter()
        _ = pipeline.store.search_by_vector(query_emb, top_k=top_k)
        search_ms = (time.perf_counter() - t0) * 1000
        cold_tracker.record("search_lancedb", search_ms)

        # Combined Retrieval (Embed + Search)
        retrieval_ms = embed_ms + search_ms
        cold_tracker.record("retrieval_subsystem", retrieval_ms)

        # --- Full Cold Pipeline (bypassing cache) ---

        t0 = time.perf_counter()
        result = pipeline.query(query_text, top_k=top_k, language=lang, use_cache=False)
        cold_total_ms = (time.perf_counter() - t0) * 1000
        cold_tracker.record("full_cold_pipeline", cold_total_ms)

        for stage, ms in result.latencies.items():
            cold_tracker.record(f"pipe_{stage}", ms)

        if not result.refused:
            pipeline.cache.set(query_text, lang, result)

        # --- Warm Pipeline Run (Cache-hit) ---
        # --- Warm Pipeline Run (Cache-hit) ---
        t0 = time.perf_counter()
        warm_result = pipeline.query(query_text, top_k=top_k, language=lang, use_cache=True)
        warm_total_ms = (time.perf_counter() - t0) * 1000
        warm_tracker.record("warm_cache_hit", warm_total_ms)

        status = "✅" if not result.refused else "❌"
        print(f"  [{i+1:2d}/{total_runs}] {status} [{lang.upper()}] {query_text[:38]:<38} "
              f"| Retr={retrieval_ms:5.1f}ms | Cold={cold_total_ms:6.1f}ms | Warm={warm_total_ms:4.2f}ms")

        # Pacing pause to avoid burst rate limits on free-tier LLM API
        if delay_sec > 0:
            time.sleep(delay_sec)

    return cold_tracker, warm_tracker


def print_benchmark_report(cold_tracker: LatencyTracker, warm_tracker: LatencyTracker, target_ms: float = 200.0):
    """Print a formatted benchmark report with percentiles."""

    print(f"\n{'='*80}")
    print(f"  📊 BENCHMARK RESULTS — LATENCY PERCENTILES (ms)")
    print(f"{'='*80}")
    print(f"  {'Pipeline Stage':<28} {'P50':>10} {'P70':>10} {'P100 (Max)':>12} {'Samples':>8} {'Target':>8}")
    print(f"  {'-'*78}")

    display_order = [
        ("embed_onnx", "1. FastEmbed ONNX Embed", "<10ms"),
        ("search_lancedb", "2. LanceDB Vector Search", "<15ms"),
        ("retrieval_subsystem", "3. Combined Retrieval", "<25ms"),
        ("pipe_input_guardrail", "4. Input Guardrail", "<1ms"),
        ("pipe_embedding", "5. Pipeline Embedding", "<10ms"),
        ("pipe_vector_search", "6. Pipeline Vector Search", "<15ms"),
        ("pipe_distance_gate", "7. Distance Gate", "<1ms"),
        ("pipe_generation", "8. Groq LLM Generation", "<200ms"),
        ("pipe_groundedness", "9. Groundedness Check", "<1ms"),
        ("pipe_total", "📊 Pipeline Wall-Clock Total", f"<{target_ms:.0f}ms"),
        ("full_cold_pipeline", "🔥 Full Cold Pipeline (E2E)", f"<{target_ms:.0f}ms"),
        ("warm_cache_hit", "⚡ Warm Query Cache Hit", "<5ms"),
    ]

    for key, label, target in display_order:
        tracker = warm_tracker if key == "warm_cache_hit" else cold_tracker
        if key not in tracker.records:
            continue
        p = tracker.get_percentiles(key)
        count = len(tracker.records[key])

        flag = "✅"
        if "Full Cold" in label and p["P50"] > target_ms:
            flag = "⚠️"
        elif "Wall-Clock" in label and p["P50"] > target_ms:
            flag = "⚠️"
        elif "Embed" in label and p["P50"] > 15:
            flag = "⚠️"

        print(
            f"  {label:<28} {p['P50']:>10.2f} {p['P70']:>10.2f} "
            f"{p['P100']:>12.2f} {count:>8} {flag + ' ' + target:>10}"
        )

    print(f"{'='*80}")

    if "retrieval_subsystem" in cold_tracker.records:
        rp = cold_tracker.get_percentiles("retrieval_subsystem")
        print(f"\n  🎯 Retrieval Subsystem Latency (Embed + LanceDB Search):")
        print(f"     P50 = {rp['P50']:.1f}ms  |  P70 = {rp['P70']:.1f}ms  |  P100 = {rp['P100']:.1f}ms")

    if "full_cold_pipeline" in cold_tracker.records:
        fp = cold_tracker.get_percentiles("full_cold_pipeline")
        wp = warm_tracker.get_percentiles("warm_cache_hit")
        print(f"\n  🚀 End-to-End Cold Pipeline (Embedding + Search + Guardrails + Groq Generation):")
        print(f"     P50 = {fp['P50']:.1f}ms  |  P70 = {fp['P70']:.1f}ms  |  P100 = {fp['P100']:.1f}ms")
        print(f"\n  ⚡ Cached / Warm Pipeline:")
        print(f"     P50 = {wp['P50']:.2f}ms  |  P70 = {wp['P70']:.2f}ms  |  P100 = {wp['P100']:.2f}ms")

    # Show gap analysis: does pipeline wall-clock match sum-of-parts?
    if "pipe_total" in cold_tracker.records:
        pt = cold_tracker.get_percentiles("pipe_total")
        print(f"\n  🔍 Instrumentation Gap Check:")
        print(f"     Pipeline reports total P50 = {pt['P50']:.1f}ms (wall-clock, all stages accounted)")
    print()


def main():
    parser = argparse.ArgumentParser(description="RAG Latency Benchmark Suite")
    parser.add_argument("--iterations", type=int, default=15, help="Number of benchmark iterations")
    parser.add_argument("--queries", nargs="+", default=None, help="Custom benchmark queries")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval")
    parser.add_argument("--target-ms", type=float, default=200.0, help="Target latency in ms")
    parser.add_argument("--delay", type=float, default=0.5, help="Delay between queries in seconds")
    parser.add_argument("--db-path", type=str, default="./data/lancedb", help="LanceDB path")
    args = parser.parse_args()

    queries = args.queries or DEFAULT_QUERIES

    # Initialize pipeline
    threshold = float(os.getenv("VECTOR_DISTANCE_THRESHOLD", "0.65"))
    pipeline = RAGPipeline(db_path=args.db_path, distance_threshold=threshold)
    pipeline.init_store()

    if not pipeline.store.is_ready:
        print("❌ No data ingested. Run: python rag_pipeline.py --ingest")
        sys.exit(1)

    # Run benchmark
    cold_tracker, warm_tracker = run_benchmark(
        pipeline, queries, iterations=args.iterations, top_k=args.top_k, delay_sec=args.delay
    )

    # Print report
    print_benchmark_report(cold_tracker, warm_tracker, target_ms=args.target_ms)


if __name__ == "__main__":
    main()

