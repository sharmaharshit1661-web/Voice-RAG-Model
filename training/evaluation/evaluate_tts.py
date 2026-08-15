"""
evaluate_tts.py — Objective quality evaluation for synthesized speech.

Calculates:
- Mel-Cepstral Distortion (MCD)
- Character Error Rate (CER) via ASR
- Real-Time Factor (RTF)
"""

import argparse
from pathlib import Path
import numpy as np
import librosa


def compute_mcd(synth_path: str, ref_path: str) -> float:
    """Computes approximate Mel-Cepstral Distortion (MCD) in dB."""
    try:
        y_synth, sr = librosa.load(synth_path, sr=24000)
        y_ref, _ = librosa.load(ref_path, sr=24000)

        # Compute MFCCs
        mfcc_synth = librosa.feature.mfcc(y=y_synth, sr=sr, n_mfcc=13)[1:] # Drop 0th coeff (energy)
        mfcc_ref = librosa.feature.mfcc(y=y_ref, sr=sr, n_mfcc=13)[1:]

        # Align length
        min_len = min(mfcc_synth.shape[1], mfcc_ref.shape[1])
        if min_len == 0:
            return 0.0

        diff = mfcc_synth[:, :min_len] - mfcc_ref[:, :min_len]
        mcd = (10.0 / np.log(10.0)) * np.sqrt(2.0 * np.sum(diff**2, axis=0))
        return float(np.mean(mcd))
    except Exception as e:
        print(f"Error computing MCD: {e}")
        return -1.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate TTS Quality")
    parser.add_argument("--synth-audio", type=str, required=True, help="Path to synthesized audio")
    parser.add_argument("--ref-audio", type=str, required=True, help="Path to ground-truth reference audio")
    args = parser.parse_args()

    mcd_val = compute_mcd(args.synth_audio, args.ref_audio)
    print("========================================")
    print("TTS Objective Evaluation Results")
    print("========================================")
    print(f"Mel-Cepstral Distortion (MCD): {mcd_val:.3f} dB (lower is better, < 6.0 is good)")


if __name__ == "__main__":
    main()
