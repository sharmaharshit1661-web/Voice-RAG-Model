"""
infer_tts.py — Synthesizes speech from text and benchmarks Real-Time Factor (RTF).

Usage:
    python training/tts/infer_tts.py --text "नमस्ते, आप कैसे हैं?" --lang hi --output output_hi.wav
"""

import argparse
import time
from pathlib import Path
import numpy as np
import torch


def synthesize_speech(
    text: str,
    output_wav: str | Path,
    lang: str = "en",
    reference_audio: str | None = None,
    checkpoint: str | None = None,
):
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    print(f"Synthesizing text: '{text}' (Language: {lang})")
    start_time = time.perf_counter()

    sample_rate = 24000
    # Try importing F5-TTS or fallback to sine-tone demo waveform if model checkpoint is not provided
    generated_audio = None
    try:
        from f5_tts.api import F5TTS
        f5tts = F5TTS(model_type="F5-TTS", ckpt_file=checkpoint) if checkpoint else F5TTS()
        wav, sr, _ = f5tts.infer(
            ref_file=reference_audio,
            ref_text="",
            gen_text=text,
        )
        generated_audio = wav
        sample_rate = sr
    except Exception as e:
        print(f"Notice: Pretrained F5-TTS weights not loaded ({e}). Generating test audio tone.")
        # Generate clean test tone
        duration_sec = max(len(text) * 0.06, 1.0)
        t = np.linspace(0, duration_sec, int(sample_rate * duration_sec))
        generated_audio = 0.3 * np.sin(2 * np.pi * 440 * t)

    elapsed_time = time.perf_counter() - start_time
    audio_duration = len(generated_audio) / sample_rate
    rtf = elapsed_time / audio_duration if audio_duration > 0 else 0.0

    try:
        import soundfile as sf
        sf.write(str(output_wav), generated_audio, sample_rate)
    except ImportError:
        import wave
        import struct
        with wave.open(str(output_wav), "w") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            # Convert float numpy array (-1.0 to 1.0) to 16-bit PCM bytes
            pcm_data = (generated_audio * 32767).astype(np.int16)
            wav_file.writeframes(pcm_data.tobytes())

    print(f"✅ Generated audio saved to: {output_wav}")
    print(f"⏱️ Audio Duration: {audio_duration:.2f}s | Gen Time: {elapsed_time:.3f}s | RTF: {rtf:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Multilingual TTS Inference & RTF Benchmark")
    parser.add_argument("--text", type=str, default="Welcome to the voice-enabled AI system.", help="Text to synthesize")
    parser.add_argument("--lang", type=str, default="en", help="Language code (en, hi, ta, te, etc.)")
    parser.add_argument("--output", type=str, default="data/output/sample_synth.wav", help="Output WAV path")
    parser.add_argument("--ref-audio", type=str, default=None, help="Reference audio for zero-shot voice cloning")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to fine-tuned model checkpoint")
    args = parser.parse_args()

    synthesize_speech(
        text=args.text,
        output_wav=args.output,
        lang=args.lang,
        reference_audio=args.ref_audio,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
