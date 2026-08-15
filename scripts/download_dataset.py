"""
download_dataset.py — Downloader script for AI4Bharat MSMARCO-XI dataset.

Usage:
    python scripts/download_dataset.py --languages hi,ta
    python scripts/download_dataset.py --languages all
    python scripts/download_dataset.py --output-dir data/corpus/msmarco_xi
"""

import argparse
import os
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from datasets import load_dataset

LANG_FILES = {
    "as": ("train/asmtrain.parquet", "validation/asmval.parquet"),
    "bn": ("train/bentrain.parquet", "validation/benval.parquet"),
    "gu": ("train/gujtrain.parquet", "validation/gujval.parquet"),
    "hi": ("train/hintrain.parquet", "validation/hinval.parquet"),
    "kn": ("train/kantrain.parquet", "validation/kanval.parquet"),
    "ml": ("train/maltrain.parquet", "validation/malval.parquet"),
    "mr": ("train/martrain.parquet", "validation/marval.parquet"),
    "ne": ("train/neptrain.parquet", "validation/nepval.parquet"),
    "or": ("train/oritrain.parquet", "validation/orival.parquet"),
    "pa": ("train/pantrain.parquet", "validation/panval.parquet"),
    "sa": ("train/santrain.parquet", "validation/sanval.parquet"),
    "ta": ("train/tamtrain.parquet", "validation/tamval.parquet"),
    "te": ("validation/telval.parquet",),
    "ur": ("train/urdtrain.parquet", "validation/urdval.parquet"),
}


def download_msmarco_xi(
    languages: list[str] | None = None,
    output_dir: str | Path = "data/corpus/msmarco_xi",
    download_all: bool = False,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("======================================================================")
    print(" Downloading AI4Bharat MSMARCO-XI Dataset (ai4bharat/MSMARCO-XI)")
    print(f" Target Directory: {output_dir.resolve()}")
    print("======================================================================")

    if download_all:
        print("Downloading all dataset files via HuggingFace Hub snapshot...")
        local_path = snapshot_download(
            repo_id="ai4bharat/MSMARCO-XI",
            repo_type="dataset",
            local_dir=str(output_dir),
            local_dir_use_symlinks=False,
        )
        print(f"\n✅ All dataset files downloaded to: {local_path}")
    else:
        langs = languages or ["hi", "ta", "en"]
        downloaded_files = []

        for lang in langs:
            lang = lang.strip().lower()
            if lang in LANG_FILES:
                files_to_dl = LANG_FILES[lang]
                print(f"\n[Language: {lang.upper()}] Downloading {len(files_to_dl)} split files...")
                for rfile in files_to_dl:
                    print(f"  ⬇️ Fetching {rfile} ...")
                    dest_file = output_dir / rfile
                    dest_file.parent.mkdir(parents=True, exist_ok=True)
                    cached_file = hf_hub_download(
                        repo_id="ai4bharat/MSMARCO-XI",
                        filename=rfile,
                        repo_type="dataset",
                        local_dir=str(output_dir),
                        local_dir_use_symlinks=False,
                    )
                    downloaded_files.append(cached_file)
                    print(f"  ✓ Saved to: {cached_file} ({os.path.getsize(cached_file) / (1024*1024):.2f} MB)")
            elif lang == "en":
                print("\n[Language: EN] English is base MSMARCO; downloading Hindi/Tamil reference for Indic translation.")
            else:
                print(f"Warning: Unknown language code '{lang}'. Available: {list(LANG_FILES.keys())}")

        print(f"\n✅ Total files downloaded: {len(downloaded_files)}")

    # Verify loading with HuggingFace datasets library
    print("\n--- Verifying with datasets.load_dataset ---")
    try:
        parquet_pattern = str(output_dir / "**/*.parquet")
        ds = load_dataset("parquet", data_files=parquet_pattern)
        print("Successfully loaded downloaded dataset:")
        print(ds)
        first_split = list(ds.keys())[0]
        print(f"Total records in '{first_split}': {len(ds[first_split])}")
        print("Features:", ds[first_split].features)
        print("\nFirst sample item:")
        sample = ds[first_split][0]
        for k, v in sample.items():
            print(f"  {k}: {str(v)[:120]}...")
    except Exception as e:
        print(f"Note on datasets load: {e}")


def main():
    parser = argparse.ArgumentParser(description="Download ai4bharat/MSMARCO-XI dataset")
    parser.add_argument(
        "--languages",
        type=str,
        default="hi,ta",
        help="Comma-separated language codes (e.g. hi,ta,bn,mr,te) or 'all'",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/corpus/msmarco_xi",
        help="Local output directory for dataset files",
    )
    args = parser.parse_args()

    if args.languages.strip().lower() == "all":
        download_msmarco_xi(download_all=True, output_dir=args.output_dir)
    else:
        langs = [l.strip() for l in args.languages.split(",") if l.strip()]
        download_msmarco_xi(languages=langs, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
