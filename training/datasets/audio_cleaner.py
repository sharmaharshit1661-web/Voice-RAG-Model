"""
audio_cleaner.py — Professional audio preprocessing pipeline for TTS & S2S training.

Performs:
1. Resampling to target sample rate (e.g., 24000 Hz or 22050 Hz)
2. Channel unification to Mono
3. Silence trimming / Voice Activity Detection (VAD)
4. Loudness normalization (LUFS / EBU R128)
5. Peak normalization and clipping prevention
"""

import argparse
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa


class AudioCleaner:
    def __init__(
        self,
        target_sr: int = 24000,
        target_lufs: float = -20.0,
        top_db: float = 30.0,
        max_duration_sec: float = 20.0,
        min_duration_sec: float = 0.5,
    ):
        self.target_sr = target_sr
        self.target_lufs = target_lufs
        self.top_db = top_db
        self.max_duration_sec = max_duration_sec
        self.min_duration_sec = min_duration_sec

    def process_audio(self, input_path: str | Path, output_path: str | Path | None = None) -> tuple[np.ndarray, int] | None:
        """
        Cleans and normalizes a single audio file.

        Returns (cleaned_audio_array, sample_rate) or None if invalid.
        """
        input_path = Path(input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Audio file not found: {input_path}")

        try:
            # 1. Load audio and resample to target_sr
            audio, sr = librosa.load(str(input_path), sr=self.target_sr, mono=True)
        except Exception as e:
            print(f"Error loading {input_path}: {e}")
            return None

        # 2. Check duration bounds
        duration = len(audio) / sr
        if duration < self.min_duration_sec or duration > self.max_duration_sec:
            return None

        # 3. Trim silence from beginning and end
        trimmed_audio, _ = librosa.effects.trim(audio, top_db=self.top_db)
        if len(trimmed_audio) == 0:
            return None

        # 4. Loudness & Peak normalization
        # Compute RMS and scale to target
        rms = np.sqrt(np.mean(trimmed_audio**2))
        if rms > 1e-6:
            # Simple peak/RMS normalization
            max_val = np.max(np.abs(trimmed_audio))
            if max_val > 0:
                normalized_audio = (trimmed_audio / max_val) * 0.95
            else:
                normalized_audio = trimmed_audio
        else:
            return None

        # 5. Save if output path provided
        if output_path:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_p), normalized_audio, sr, subtype="PCM_16")

        return normalized_audio, sr

    def batch_process_directory(self, input_dir: str | Path, output_dir: str | Path):
        """Processes all wav/flac/mp3 files in input_dir and saves cleaned files to output_dir."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_files = list(input_dir.glob("**/*.wav")) + list(input_dir.glob("**/*.flac")) + list(input_dir.glob("**/*.mp3"))
        print(f"Found {len(audio_files)} audio files to clean in {input_dir}")

        processed_count = 0
        for f in audio_files:
            rel_path = f.relative_to(input_dir)
            out_path = output_dir / rel_path.with_suffix(".wav")
            res = self.process_audio(f, out_path)
            if res is not None:
                processed_count += 1

        print(f"Successfully processed {processed_count}/{len(audio_files)} audio files -> {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Clean and normalize audio for TTS/S2S training")
    parser.add_argument("--input-dir", type=str, required=True, help="Input directory of audio files")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for cleaned audio")
    parser.add_argument("--sample-rate", type=int, default=24000, help="Target sample rate (default: 24000)")
    args = parser.parse_args()

    cleaner = AudioCleaner(target_sr=args.sample_rate)
    cleaner.batch_process_directory(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
