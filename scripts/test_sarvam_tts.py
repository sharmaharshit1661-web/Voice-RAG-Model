"""
test_sarvam_tts.py — Convert text to speech using Sarvam AI (Bulbul v3).

Usage:
    python scripts/test_sarvam_tts.py
    python scripts/test_sarvam_tts.py --text "नमस्ते, आप कैसे हैं?" --lang hi-IN --speaker shubh --output data/output/hindi.wav
"""

import argparse
import base64
import os
import sys
from pathlib import Path
import httpx
from dotenv import load_dotenv

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.config import get_settings


def text_to_speech(
    text: str,
    target_language_code: str = "hi-IN",
    speaker: str = "shubh",
    model: str = "bulbul:v3",
    output_path: str | Path = "data/output/sarvam_tts_test.wav",
    api_key: str | None = None,
):
    load_dotenv()
    settings = get_settings()
    key = api_key or settings.sarvam_api_key

    if not key or key == "your_sarvam_api_key_here":
        raise ValueError("SARVAM_API_KEY is not configured in .env")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    headers = {
        "api-subscription-key": key,
        "Content-Type": "application/json",
    }

    payload = {
        "inputs": [text],
        "target_language_code": target_language_code,
        "speaker": speaker,
        "model": model,
    }

    print("=" * 60)
    print(" Sarvam AI Text-to-Speech (Bulbul v3)")
    print(f" Text:      '{text}'")
    print(f" Language:  {target_language_code}")
    print(f" Speaker:   {speaker}")
    print(f" Model:     {model}")
    print("=" * 60)

    with httpx.Client(timeout=30.0) as client:
        response = client.post(
            "https://api.sarvam.ai/text-to-speech",
            headers=headers,
            json=payload,
        )

        if response.status_code != 200:
            print(f"❌ Error from Sarvam AI ({response.status_code}): {response.text}")
            return None

        data = response.json()
        audios = data.get("audios", [])
        if not audios:
            print("❌ No audio returned in response.")
            return None

        wav_bytes = base64.b64decode(audios[0])
        with open(output_path, "wb") as f:
            f.write(wav_bytes)

        print(f"✅ Generated audio saved successfully to: {output_path}")
        print(f"📁 File size: {len(wav_bytes):,} bytes")
        return output_path


def main():
    parser = argparse.ArgumentParser(description="Sarvam AI Text-to-Speech CLI")
    parser.add_argument(
        "--text",
        type=str,
        default="नमस्ते, आज मैं आपकी क्या मदद कर सकता हूँ?",
        help="Text to convert to speech",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="hi-IN",
        help="Target language code (e.g. hi-IN, ta-IN, te-IN, bn-IN, en-IN)",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default="shubh",
        help="Speaker voice (e.g. shubh, priya, arvind, neha)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="bulbul:v3",
        help="Model name (default: bulbul:v3)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/sarvam_tts_test.wav",
        help="Output audio path",
    )
    args = parser.parse_args()

    text_to_speech(
        text=args.text,
        target_language_code=args.lang,
        speaker=args.speaker,
        model=args.model,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
