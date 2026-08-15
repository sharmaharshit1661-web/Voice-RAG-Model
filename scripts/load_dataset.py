"""
load_dataset.py — Data loading utility for AI4Bharat MSMARCO-XI dataset.

Usage:
    python scripts/load_dataset.py
    python scripts/load_dataset.py --lang hi --max-samples 5
"""

import argparse
import sys
from pathlib import Path

# Explicit HuggingFace datasets import as requested
from datasets import load_dataset

# Language code to parquet file mapping for ai4bharat/MSMARCO-XI
LANG_PARQUET_MAP = {
    "as": "train/asmtrain.parquet",
    "bn": "train/bentrain.parquet",
    "gu": "train/gujtrain.parquet",
    "hi": "train/hintrain.parquet",
    "kn": "train/kantrain.parquet",
    "ml": "train/maltrain.parquet",
    "mr": "train/martrain.parquet",
    "ne": "train/neptrain.parquet",
    "or": "train/oritrain.parquet",
    "pa": "train/pantrain.parquet",
    "sa": "train/santrain.parquet",
    "ta": "train/tamtrain.parquet",
    "ur": "train/urdtrain.parquet",
}


def load_msmarco_dataset(lang: str | None = None, split: str = "train"):
    """
    Loads the ai4bharat/MSMARCO-XI dataset.

    If `lang` is specified, loads the specific language parquet split.
    Otherwise, loads the full dataset dictionary via default HuggingFace loading.
    """
    print("Loading dataset: ai4bharat/MSMARCO-XI ...")

    if lang and lang in LANG_PARQUET_MAP:
        parquet_file = LANG_PARQUET_MAP[lang]
        print(f"Loading language '{lang}' from parquet file: {parquet_file}")
        ds = load_dataset("ai4bharat/MSMARCO-XI", data_files={split: parquet_file}, split=split)
    else:
        # Standard HuggingFace dataset load
        ds = load_dataset("ai4bharat/MSMARCO-XI")

    return ds


def main():
    parser = argparse.ArgumentParser(description="Load and inspect ai4bharat/MSMARCO-XI dataset")
    parser.add_argument("--lang", type=str, default=None, help="Language code (e.g. hi, ta, bn, mr, kn)")
    parser.add_argument("--max-samples", type=int, default=3, help="Number of sample passages to print")
    args = parser.parse_args()

    ds = load_msmarco_dataset(lang=args.lang)
    print("Dataset object loaded successfully:")
    print(ds)

    # Inspect sample records
    if isinstance(ds, dict):
        sample_split = list(ds.keys())[0]
        data = ds[sample_split]
    else:
        data = ds

    print(f"\nTotal items: {len(data)}")
    print("Column names:", data.column_names if hasattr(data, "column_names") else "N/A")

    print(f"\n--- Sample Passages (max {args.max_samples}) ---")
    for i, row in enumerate(data):
        if i >= args.max_samples:
            break
        print(f"\n[Sample #{i+1}]")
        row_passages = row.get("passages", {})
        if isinstance(row_passages, dict):
            texts = row_passages.get("passage_text", [])
            for j, t in enumerate(texts[:2]):
                print(f"  Passage {j+1}: {t[:120]}...")
        elif "text" in row:
            print(f"  Text: {str(row['text'])[:120]}...")


if __name__ == "__main__":
    main()
