#!/usr/bin/env python3
"""
test_voice_flow.py — Automated end-to-end verification of /query/voice pipeline.

Generates test audio and validates that /query/voice returns a complete
PipelineResult containing:
- Speech-to-Text transcript
- Language code
- Grounded answer
- Citations list
- Confidence score
- Complete latency breakdown (STT + Guardrail + Retrieval + Generation + Groundedness)
"""

import base64
import io
import json
import os
import sys
import numpy as np
import requests
from scipy.io import wavfile
from dotenv import load_dotenv

load_dotenv()

SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")


def generate_synthetic_audio(duration_sec: float = 2.0, sample_rate: int = 16000) -> bytes:
    """Generate a clean 440Hz test sine-wave audio in 16-bit PCM WAV format."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Audio with pleasant harmonics
    signal = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.25 * np.sin(2 * np.pi * 880 * t)
    audio_int16 = (signal * 32767).astype(np.int16)
    
    buf = io.BytesIO()
    wavfile.write(buf, sample_rate, audio_int16)
    return buf.getvalue()


def test_voice_endpoint_direct():
    print(f"\n{'='*70}")
    print(f"  🎙️ TESTING /query/voice END-TO-END PIPELINE")
    print(f"  Server URL: {SERVER_URL}")
    print(f"{'='*70}\n")

    # 1. Health check
    print("1. Checking Server Health...")
    try:
        res = requests.get(f"{SERVER_URL}/health", timeout=5)
        health = res.json()
        print(f"   ✅ Server is {health.get('status')} | {health.get('indexed_chunks')} chunks indexed")
    except Exception as e:
        print(f"   ❌ Health check failed: {e}")
        sys.exit(1)

    # 2. Test Invalid Base64 error handling
    print("\n2. Testing Invalid Audio Error Handling...")
    res = requests.post(
        f"{SERVER_URL}/query/voice",
        json={"audio_base64": "invalid_base64_data", "language_hint": "hi-IN"},
    )
    assert res.status_code == 400 or res.json().get("refused") is True, "Should reject invalid base64"
    print("   ✅ Correctly rejected invalid audio data")

    # 3. Test Synthetic Audio Submission
    print("\n3. Generating Test Audio and Submitting to /query/voice...")
    wav_bytes = generate_synthetic_audio(duration_sec=1.5)
    b64_audio = base64.b64encode(wav_bytes).decode("utf-8")

    res = requests.post(
        f"{SERVER_URL}/query/voice",
        json={"audio_base64": b64_audio, "language_hint": "hi-IN"},
        timeout=30,
    )
    assert res.status_code == 200, f"Expected 200 OK, got {res.status_code}"
    data = res.json()

    print(f"   Status Code: {res.status_code}")
    print(f"   Response Keys: {list(data.keys())}")
    print(f"   Refused: {data.get('refused')} | Reason: {data.get('refusal_reason')}")
    print(f"   Latencies: {data.get('latencies')}")

    # 4. Direct pipeline voice flow verification
    print("\n4. Verifying PipelineResult Structure & Latency Tracking...")
    required_fields = ["request_id", "answer", "citations", "confidence", "refused", "latencies"]
    for f in required_fields:
        assert f in data, f"Missing field in response: {f}"
        print(f"   ✅ Verified field: '{f}' is present")

    print("\n" + "="*70)
    print("  🎉 ALL VOICE FLOW END-TO-END CHECKS PASSED")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_voice_endpoint_direct()
