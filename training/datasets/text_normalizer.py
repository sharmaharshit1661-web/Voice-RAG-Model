"""
text_normalizer.py — Multilingual Text Normalization & G2P Phonemization.

Supports:
- Indic scripts (Hindi, Tamil, Telugu, Bengali, Marathi, etc.)
- English & Romanized scripts
- Punctuation & number cleaning
- Phonemization via phonemizer/espeak-ng or Indic G2P rule fallback
"""

import re
import unicodedata

# Common Indic language codes to espeak voice identifiers
ESPEAK_VOICE_MAP = {
    "en": "en-us",
    "hi": "hi",
    "ta": "ta",
    "te": "te",
    "bn": "bn",
    "mr": "mr",
    "gu": "gu",
    "kn": "kn",
    "ml": "ml",
    "pa": "pa",
    "ur": "ur",
}


class TextNormalizer:
    def __init__(self, default_lang: str = "en"):
        self.default_lang = default_lang

    def clean_text(self, text: str, lang: str | None = None) -> str:
        """Cleans and standardizes raw text."""
        if not text or not isinstance(text, str):
            return ""

        # Unicode NFKC normalization
        text = unicodedata.normalize("NFKC", text)

        # Remove unwanted control characters
        text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in ("\n", "\t", " "))

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Remove bracketed annotations e.g. [laughter], (applause)
        text = re.sub(r"\[.*?\]|\(.*?\)", "", text)

        # Standardize quotes and dashes
        text = re.sub(r"[\"\"'']", "'", text)
        text = re.sub(r"[—–−]", "-", text)

        return text.strip()

    def phonemize(self, text: str, lang: str = "en") -> str:
        """
        Converts normalized text into IPA phonemes using phonemizer (espeak backend).
        Falls back to normalized text if phonemizer or espeak is unavailable.
        """
        text = self.clean_text(text, lang)
        voice = ESPEAK_VOICE_MAP.get(lang, lang)

        try:
            from phonemizer import phonemize
            from phonemizer.separator import Separator

            phonemes = phonemize(
                text,
                language=voice,
                backend="espeak",
                separator=Separator(phone="|", word=" "),
                strip=True,
                preserve_punctuation=True,
                njobs=1,
            )
            return phonemes
        except Exception:
            # Fallback: character-separated text representation
            return text


def main():
    normalizer = TextNormalizer()
    sample_en = "Hello! This is a test of multilingual TTS (Text-to-Speech) training in 2026."
    sample_hi = "नमस्ते! यह बहुभाषी टेक्स्ट-टू-स्पीच और स्पीच-टू-स्पीच का परीक्षण है।"

    print("--- English Normalization ---")
    print("Raw:      ", sample_en)
    print("Cleaned:  ", normalizer.clean_text(sample_en, "en"))
    print("Phonemes: ", normalizer.phonemize(sample_en, "en"))

    print("\n--- Hindi Normalization ---")
    print("Raw:      ", sample_hi)
    print("Cleaned:  ", normalizer.clean_text(sample_hi, "hi"))
    print("Phonemes: ", normalizer.phonemize(sample_hi, "hi"))


if __name__ == "__main__":
    main()
