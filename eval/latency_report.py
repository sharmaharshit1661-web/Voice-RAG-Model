"""
latency_report.py — Read pipeline JSONL logs and compute P50/P70/P100
latency percentiles per stage.

Usage:
    python eval/latency_report.py
    python eval/latency_report.py --log-file data/logs/pipeline_latency.jsonl
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_latency_logs(log_path: Path) -> list[dict]:
    """Load structured latency records from JSONL log file."""
    records = []
    with open(log_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return records


def compute_percentiles(durations: list[float]) -> dict:
    """Compute P50, P70, P100 from a list of duration values."""
    if not durations:
        return {"p50": 0, "p70": 0, "p100": 0, "mean": 0, "count": 0}

    arr = np.array(durations)
    return {
        "p50": float(np.percentile(arr, 50)),
        "p70": float(np.percentile(arr, 70)),
        "p100": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "count": len(durations),
    }


def generate_report(records: list[dict]) -> dict:
    """
    Group latency records by stage and compute percentiles.

    Also computes retrieval-stage end-to-end (embed + retrieval + rerank)
    which is the 200ms budget target per PRD §8.
    """
    # Group durations by stage
    stage_durations: dict[str, list[float]] = {}
    request_retrieval_total: dict[str, float] = {}

    for record in records:
        stage = record.get("stage", "unknown")
        duration = record.get("duration_ms", 0)
        request_id = record.get("request_id", "unknown")

        if stage not in stage_durations:
            stage_durations[stage] = []
        stage_durations[stage].append(duration)

        # Track retrieval-stage total (embed + retrieval + rerank + retrieval_gate)
        retrieval_stages = {"embed", "retrieval", "rerank", "retrieval_gate"}
        if stage in retrieval_stages:
            if request_id not in request_retrieval_total:
                request_retrieval_total[request_id] = 0
            request_retrieval_total[request_id] += duration

    # Compute per-stage percentiles
    report: dict = {"per_stage": {}, "retrieval_end_to_end": {}, "sample_size": len(records)}

    for stage, durations in sorted(stage_durations.items()):
        report["per_stage"][stage] = compute_percentiles(durations)

    # Retrieval end-to-end
    if request_retrieval_total:
        retrieval_totals = list(request_retrieval_total.values())
        report["retrieval_end_to_end"] = compute_percentiles(retrieval_totals)

    return report


def print_report(report: dict):
    """Print the latency report as a formatted table."""
    print("\n" + "=" * 80)
    print("LATENCY REPORT — Per-Stage Percentiles")
    print("=" * 80)
    print(f"\nSample size: {report['sample_size']} latency records")
    print(f"\n{'Stage':<25} {'P50 (ms)':<12} {'P70 (ms)':<12} {'P100 (ms)':<12} {'Mean (ms)':<12} {'Count':<8}")
    print("-" * 80)

    for stage, stats in report["per_stage"].items():
        print(
            f"{stage:<25} "
            f"{stats['p50']:<12.2f} "
            f"{stats['p70']:<12.2f} "
            f"{stats['p100']:<12.2f} "
            f"{stats['mean']:<12.2f} "
            f"{stats['count']:<8}"
        )

    if report.get("retrieval_end_to_end") and report["retrieval_end_to_end"].get("count"):
        print("-" * 80)
        stats = report["retrieval_end_to_end"]
        budget = 200  # ms
        status = "✅ WITHIN BUDGET" if stats["p50"] <= budget else "⚠️ EXCEEDS BUDGET"
        print(
            f"{'RETRIEVAL E2E':<25} "
            f"{stats['p50']:<12.2f} "
            f"{stats['p70']:<12.2f} "
            f"{stats['p100']:<12.2f} "
            f"{stats['mean']:<12.2f} "
            f"{stats['count']:<8}"
        )
        print(f"\nRetrieval-stage P50 vs 200ms budget: {status}")

    print("=" * 80)

    # Notes
    print("\nNOTES:")
    print("- 'retrieval_gate' is the confidence-threshold check (negligible time).")
    print("- 'stt' is reported separately — not part of the 200ms retrieval budget.")
    print("- 'generation' time includes full LLM completion. TTFT reported in API response.")
    print("- All times are wall-clock measurements from the orchestrator's timed() context manager.")
    print("- Hardware/network conditions affect these numbers — report alongside system specs.\n")


def main():
    parser = argparse.ArgumentParser(description="Compute latency P50/P70/P100 from pipeline logs")
    parser.add_argument(
        "--log-file",
        type=str,
        default="data/logs/pipeline_latency.jsonl",
        help="Path to JSONL latency log file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Save report as JSON to this path",
    )

    args = parser.parse_args()
    log_path = Path(args.log_file)

    if not log_path.exists():
        logger.error(f"Log file not found: {log_path}")
        logger.info("Run some queries through the pipeline first to generate latency data.")
        sys.exit(1)

    records = load_latency_logs(log_path)
    logger.info(f"Loaded {len(records)} latency records from {log_path}")

    report = generate_report(records)
    print_report(report)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info(f"Report saved to {output_path}")


if __name__ == "__main__":
    main()
