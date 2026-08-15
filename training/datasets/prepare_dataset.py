"""
prepare_dataset.py — Prepares standardized manifests (JSONL/CSV) for TTS and S2S training.

Generates manifest entries:
{
    "audio_filepath": "/path/to/audio.wav",
    "duration": 4.25,
    "text": "Normalized transcript",
    "phonemes": "n|ə|m|ə|s|t|e|ɪ",
    "speaker_id": "spk_01",
    "language": "hi"
}
"""

import argparse
import json
from pathlib import Path
import soundfile as sf
from tqdm import tqdm

from training.datasets.audio_cleaner import AudioCleaner
from training.datasets.text_normalizer import TextNormalizer


def build_manifest(
    audio_dir: str | Path,
    transcripts_file: str | Path,
    output_manifest: str | Path,
    language: str = "en",
    clean_audio: bool = True,
    cleaned_audio_dir: str | Path | None = None,
    target_sr: int = 24000,
):
    """
    Builds a JSONL manifest from an audio folder and a transcript mapping file (tab or comma separated).
    """
    audio_dir = Path(audio_dir)
    transcripts_file = Path(transcripts_file)
    output_manifest = Path(output_manifest)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)

    normalizer = TextNormalizer(default_lang=language)
    cleaner = AudioCleaner(target_sr=target_sr) if clean_audio else None

    # Load transcript mapping: audio_filename -> text
    transcripts = {}
    with open(transcripts_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                parts = line.split("\t", 1)
            elif "|" in line:
                parts = line.split("|", 1)
            elif "," in line:
                parts = line.split(",", 1)
            else:
                continue
            transcripts[parts[0].strip()] = parts[1].strip()

    print(f"Loaded {len(transcripts)} transcript entries.")
    manifest_records = []

    for fname, raw_text in tqdm(transcripts.items(), desc="Building manifest"):
        audio_path = audio_dir / fname
        if not audio_path.exists():
            # Try appending .wav / .flac
            for ext in [".wav", ".flac", ".mp3"]:
                if (audio_dir / f"{fname}{ext}").exists():
                    audio_path = audio_dir / f"{fname}{ext}"
                    break

        if not audio_path.exists():
            continue

        target_audio_path = audio_path
        if clean_audio and cleaner and cleaned_audio_dir:
            cleaned_out = Path(cleaned_audio_dir) / f"{audio_path.stem}_cleaned.wav"
            res = cleaner.process_audio(audio_path, cleaned_out)
            if res is None:
                continue
            target_audio_path = cleaned_out

        try:
            info = sf.info(str(target_audio_path))
            duration = info.duration
        except Exception:
            continue

        cleaned_text = normalizer.clean_text(raw_text, language)
        phonemes = normalizer.phonemize(cleaned_text, language)

        record = {
            "audio_filepath": str(target_audio_path.resolve()),
            "duration": round(duration, 3),
            "text": cleaned_text,
            "phonemes": phonemes,
            "speaker_id": "default",
            "language": language,
        }
        manifest_records.append(record)

    with open(output_manifest, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"✅ Successfully wrote {len(manifest_records)} records to {output_manifest}")


def main():
    parser = argparse.ArgumentParser(description="Prepare dataset manifest for TTS/S2S")
    parser.add_argument("--audio-dir", type=str, required=True)
    parser.add_argument("--transcripts-file", type=str, required=True)
    parser.add_argument("--output-manifest", type=str, required=True)
    parser.add_argument("--lang", type=str, default="en")
    parser.add_argument("--clean-audio", action="store_true")
    parser.add_argument("--cleaned-audio-dir", type=str, default=None)
    args = parser.parse_args()

    build_manifest(
        audio_dir=args.audio_dir,
        transcripts_file=args.transcripts_file,
        output_manifest=args.output_manifest,
        language=args.lang,
        clean_audio=args.clean_audio,
        cleaned_audio_dir=args.cleaned_audio_dir,
    )


if __name__ == "__main__":
    main()
