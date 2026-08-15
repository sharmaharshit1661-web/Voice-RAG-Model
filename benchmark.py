#!/usr/bin/env python3
"""
benchmark.py — Latency Benchmark Suite for the Voice-Enabled RAG System
========================================================================

Runs N configurable query iterations against the RAG pipeline and reports:
- Per-stage latency: embed, search, generate, guardrails, total
- P50, P70, P100 (Max) percentile statistics
- Formatted results table

Usage:
    python benchmark.py                          # 10 iterations, default queries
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


# Default benchmark queries (multilingual)
DEFAULT_QUERIES = [
    "What is machine learning?",
    "Explain the concept of neural networks",
    "How does natural language processing work?",
    "What are the applications of deep learning?",
    "Define information retrieval",
    "What is transfer learning?",
    "Explain attention mechanism in transformers",
    "What is the difference between supervised and unsupervised learning?",
    "How does gradient descent optimize neural networks?",
    "What are word embeddings?",
]


def run_benchmark(
    pipeline: RAGPipeline,
    queries: list[str],
    iterations: int = 10,
    top_k: int = 5,
) -> LatencyTracker:
    """
    Run the benchmark: cycle through queries for N iterations,
    recording per-stage latencies.
    """
    tracker = LatencyTracker()

    total_runs = iterations
    print(f"\n{'='*70}")
    print(f"  🏁 RAG LATENCY BENCHMARK")
    print(f"  Iterations: {total_runs} | Queries: {len(queries)} | Top-K: {top_k}")
    print(f"{'='*70}\n")

    for i in range(total_runs):
        query = queries[i % len(queries)]

        # --- Embedding latency ---
        t0 = time.perf_counter()
        _ = pipeline.store.embed_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000
        tracker.record("embed", embed_ms)

        # --- Search latency ---
        t0 = time.perf_counter()
        results = pipeline.store.search(query, top_k=top_k)
        search_ms = (time.perf_counter() - t0) * 1000
        tracker.record("search", search_ms)

        # --- Full pipeline (includes all stages) ---
        t0 = time.perf_counter()
        result = pipeline.query(query, top_k=top_k)
        total_ms = (time.perf_counter() - t0) * 1000
        tracker.record("full_pipeline", total_ms)

        # Record sub-stage latencies from the result
        for stage, ms in result.latencies.items():
            tracker.record(f"pipe_{stage}", ms)

        status = "✅" if not result.refused else "❌"
        print(f"  [{i+1:3d}/{total_runs}] {status} {query[:50]:<50} "
              f"embed={embed_ms:.1f}ms search={search_ms:.1f}ms total={total_ms:.1f}ms")

    return tracker


def print_benchmark_report(tracker: LatencyTracker, target_ms: float = 200.0):
    """Print a formatted benchmark report with percentiles."""

    print(f"\n{'='*80}")
    print(f"  📊 BENCHMARK RESULTS — LATENCY PERCENTILES (ms)")
    print(f"{'='*80}")
    print(f"  {'Stage':<25} {'P50':>10} {'P70':>10} {'P100 (Max)':>12} {'Samples':>8} {'Target':>8}")
    print(f"  {'-'*73}")

    priority_stages = ["embed", "search", "full_pipeline"]
    other_stages = [s for s in tracker.records if s not in priority_stages]

    for stage in priority_stages + other_stages:
        if stage not in tracker.records:
            continue
        p = tracker.get_percentiles(stage)
        count = len(tracker.records[stage])

        target = ""
        flag = ""
        if stage == "embed":
            target = "<5ms"
            flag = "✅" if p["P50"] < 5 else "⚠️"
        elif stage == "search":
            target = f"<{target_ms:.0f}ms"
            flag = "✅" if p["P50"] < target_ms else "⚠️"
        elif stage == "full_pipeline":
            target = f"<{target_ms:.0f}ms"
            flag = "✅" if p["P50"] < target_ms else "⚠️"

        stage_display = stage.replace("pipe_", "  └─ ")
        print(
            f"  {stage_display:<25} {p['P50']:>10.2f} {p['P70']:>10.2f} "
            f"{p['P100']:>12.2f} {count:>8} {flag + ' ' + target:>8}"
        )

    print(f"{'='*80}")

    # Summary
    if "full_pipeline" in tracker.records:
        p = tracker.get_percentiles("full_pipeline")
        status = "✅ PASS" if p["P50"] < target_ms else "❌ FAIL"
        print(f"\n  Sub-{target_ms:.0f}ms target: {status}")
        print(f"  P50={p['P50']:.1f}ms  P70={p['P70']:.1f}ms  P100={p['P100']:.1f}ms\n")


def main():
    parser = argparse.ArgumentParser(description="RAG Latency Benchmark Suite")
    parser.add_argument("--iterations", type=int, default=10, help="Number of benchmark iterations")
    parser.add_argument("--queries", nargs="+", default=None, help="Custom benchmark queries")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K retrieval")
    parser.add_argument("--target-ms", type=float, default=200.0, help="Target latency in ms")
    parser.add_argument("--db-path", type=str, default="./data/lancedb", help="LanceDB path")
    parser.add_argument("--no-generate", action="store_true", help="Skip generation (benchmark retrieval only)")
    args = parser.parse_args()

    queries = args.queries or DEFAULT_QUERIES

    # Initialize pipeline
    threshold = float(os.getenv("VECTOR_DISTANCE_THRESHOLD", "0.45"))
    pipeline = RAGPipeline(db_path=args.db_path, distance_threshold=threshold)
    pipeline.init_store()

    if not pipeline.store.is_ready:
        print("❌ No data ingested. Run: python rag_pipeline.py --ingest")
        sys.exit(1)

    # Run benchmark
    tracker = run_benchmark(pipeline, queries, iterations=args.iterations, top_k=args.top_k)

    # Print report
    print_benchmark_report(tracker, target_ms=args.target_ms)


if __name__ == "__main__":
    main()
