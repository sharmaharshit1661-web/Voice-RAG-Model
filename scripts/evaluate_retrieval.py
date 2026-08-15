"""
evaluate_retrieval.py — Compare chunking strategies by measuring Recall@5
and MRR against MSMARCO-XI gold passages.

Usage:
    python scripts/evaluate_retrieval.py --strategies passage_native,fixed_window,semantic,sentence_window
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sentence_transformers import SentenceTransformer

from app.retrieval.retrieval_service import RetrievalService
from app.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def evaluate_retrieval(
    strategy_name: str,
    eval_queries: list[dict],
    embedding_model: SentenceTransformer,
    index_dir: Path,
    top_k: int = 5,
) -> dict:
    """
    Evaluate a single strategy's retrieval quality.

    Args:
        strategy_name: Name of the chunking strategy to evaluate.
        eval_queries: List of dicts with 'query' and 'gold_passages' keys.
        embedding_model: Shared embedding model.
        index_dir: Directory containing strategy-specific indices.
        top_k: K for Recall@K.

    Returns:
        Dict with recall@k, mrr, and per-query details.
    """
    logger.info(f"Evaluating strategy: {strategy_name}")

    try:
        retrieval = RetrievalService(
            index_dir=index_dir,
            strategy_name=strategy_name,
            embedding_model=embedding_model,
        )
    except Exception as e:
        logger.error(f"Could not load index for {strategy_name}: {e}")
        return {"strategy": strategy_name, "error": str(e)}

    if not retrieval.is_ready:
        return {"strategy": strategy_name, "error": "Index not loaded"}

    recalls = []
    reciprocal_ranks = []
    per_query = []

    for q in eval_queries:
        query_text = q["query"]
        gold_texts = q.get("gold_passages", [])

        # Embed and retrieve
        query_emb = retrieval.embed_query(query_text)
        result = retrieval.retrieve(query_emb, query_text, top_k=top_k)

        # Compute recall@k: fraction of gold passages found in top-k
        retrieved_texts = [c.text.lower().strip() for c in result.chunks[:top_k]]
        gold_lower = [g.lower().strip() for g in gold_texts]

        hits = 0
        first_rank = None
        for rank, ret_text in enumerate(retrieved_texts):
            for gold in gold_lower:
                # Fuzzy match: check if gold passage is a substring or vice versa
                if gold in ret_text or ret_text in gold:
                    hits += 1
                    if first_rank is None:
                        first_rank = rank + 1
                    break

        recall = hits / max(len(gold_lower), 1)
        rr = 1.0 / first_rank if first_rank else 0.0

        recalls.append(recall)
        reciprocal_ranks.append(rr)
        per_query.append({
            "query": query_text,
            "recall": recall,
            "reciprocal_rank": rr,
            "hits": hits,
            "gold_count": len(gold_lower),
            "retrieved_count": len(retrieved_texts),
        })

    avg_recall = np.mean(recalls) if recalls else 0.0
    mrr = np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0

    return {
        "strategy": strategy_name,
        "recall_at_k": float(avg_recall),
        "mrr": float(mrr),
        "k": top_k,
        "num_queries": len(eval_queries),
        "per_query": per_query,
    }


def build_eval_queries(languages: list[str], max_queries: int = 50) -> list[dict]:
    """
    Build evaluation query set from MSMARCO-XI or synthetic data.
    """
    try:
        from datasets import load_dataset

        queries = []
        for lang in languages:
            try:
                ds = load_dataset("ai4bharat/MSMARCO-XI", lang, split="train", trust_remote_code=True)
                for idx, row in enumerate(ds):
                    if len(queries) >= max_queries:
                        break
                    query = row.get("query", "")
                    passages = row.get("passages", {})
                    passage_texts = passages.get("passage_text", [])
                    is_selected = passages.get("is_selected", [])

                    gold = [
                        passage_texts[i]
                        for i in range(len(passage_texts))
                        if i < len(is_selected) and is_selected[i] == 1
                    ]
                    if query and gold:
                        queries.append({"query": query, "gold_passages": gold})
            except Exception as e:
                logger.warning(f"Could not load eval data for {lang}: {e}")

        if queries:
            return queries[:max_queries]

    except ImportError:
        pass

    # Fallback: synthetic queries
    logger.info("Using synthetic evaluation queries")
    return [
        {"query": "What is the capital of India?", "gold_passages": ["The capital of India is New Delhi."]},
        {"query": "Who built the Taj Mahal?", "gold_passages": ["The Taj Mahal was built by Mughal emperor Shah Jahan."]},
        {"query": "What is ISRO?", "gold_passages": ["The Indian Space Research Organisation (ISRO) is the space agency of the Government of India."]},
        {"query": "What is the Ganges river?", "gold_passages": ["The Ganges is a sacred river in India."]},
        {"query": "What is cricket in India?", "gold_passages": ["Cricket is the most popular sport in India."]},
    ]


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality across chunking strategies")
    parser.add_argument(
        "--strategies",
        type=str,
        default="passage_native,fixed_window,sentence_window",
        help="Comma-separated strategy names to compare",
    )
    parser.add_argument("--top-k", type=int, default=5, help="K for Recall@K")
    parser.add_argument("--max-queries", type=int, default=50, help="Max evaluation queries")
    parser.add_argument("--output", type=str, default=None, help="Output JSON file path")

    args = parser.parse_args()
    settings = get_settings()

    strategies = [s.strip() for s in args.strategies.split(",")]
    index_dir = Path(settings.index_dir)
    languages = settings.target_language_list

    # Load embedding model once
    logger.info(f"Loading embedding model: {settings.embedding_model}")
    model = SentenceTransformer(settings.embedding_model)

    # Build eval query set
    eval_queries = build_eval_queries(languages, args.max_queries)
    logger.info(f"Built {len(eval_queries)} evaluation queries")

    # Evaluate each strategy
    results = []
    for strategy in strategies:
        result = evaluate_retrieval(
            strategy_name=strategy,
            eval_queries=eval_queries,
            embedding_model=model,
            index_dir=index_dir,
            top_k=args.top_k,
        )
        results.append(result)

    # Print comparison table
    print("\n" + "=" * 70)
    print(f"{'Strategy':<20} {'Recall@' + str(args.top_k):<15} {'MRR':<15} {'Queries':<10}")
    print("=" * 70)
    for r in results:
        if "error" in r:
            print(f"{r['strategy']:<20} {'ERROR: ' + r['error']}")
        else:
            print(f"{r['strategy']:<20} {r['recall_at_k']:<15.4f} {r['mrr']:<15.4f} {r['num_queries']:<10}")
    print("=" * 70)

    # Save results
    output_path = args.output or str(index_dir.parent / "eval" / "retrieval_eval_results.json")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
