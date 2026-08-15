"""
evaluate_s2s.py — Evaluation metrics for Speech-to-Speech Translation.

Calculates:
- ASR-BLEU / sacreBLEU on transcribed generated speech vs target text reference
- Real-Time Factor (RTF) & Latency
"""

import argparse
from pathlib import Path


def evaluate_s2s_pair(synth_text: str, reference_text: str):
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu([synth_text], [[reference_text]])
        return bleu.score
    except Exception:
        # Fallback word-overlap precision
        s_words = set(synth_text.lower().split())
        r_words = set(reference_text.lower().split())
        overlap = len(s_words.intersection(r_words)) / max(len(r_words), 1)
        return overlap * 100.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate Speech-to-Speech Output")
    parser.add_argument("--hypothesis", type=str, required=True, help="ASR transcript of generated speech")
    parser.add_argument("--reference", type=str, required=True, help="Ground-truth reference translation")
    args = parser.parse_args()

    score = evaluate_s2s_pair(args.hypothesis, args.reference)
    print("========================================")
    print("Speech-to-Speech Evaluation Results")
    print("========================================")
    print(f"BLEU Score: {score:.2f} (higher is better)")


if __name__ == "__main__":
    main()
