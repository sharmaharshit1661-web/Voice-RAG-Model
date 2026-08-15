#!/usr/bin/env bash
# ==============================================================================
# setup_env.sh — Setup script for Multilingual TTS & Speech-to-Speech Training
# ==============================================================================

set -euo pipefail

echo "======================================================================"
echo " Setting up Multilingual TTS & Speech-to-Speech (S2S) Training Env"
echo "======================================================================"

# 1. Check OS and system audio dependencies
OS="$(uname -s)"
echo "[1/4] Checking system audio packages for OS: $OS"

if [ "$OS" = "Darwin" ]; then
    if command -v brew >/dev/null 2>&1; then
        echo "Checking Homebrew packages (ffmpeg, espeak-ng, libsndfile)..."
        command -v ffmpeg >/dev/null 2>&1 || { echo "Installing ffmpeg via brew..."; brew install ffmpeg || true; }
        command -v espeak-ng >/dev/null 2>&1 || { echo "Installing espeak-ng via brew..."; brew install espeak-ng || true; }
        brew install libsndfile || true
    else
        echo "Warning: Homebrew not found. Please ensure ffmpeg and espeak-ng are installed manually."
    fi
elif [ "$OS" = "Linux" ]; then
    if command -v apt-get >/dev/null 2>&1; then
        echo "Installing system packages via apt..."
        sudo apt-get update -y && sudo apt-get install -y ffmpeg espeak-ng libsndfile1 sox
    elif command -v yum >/dev/null 2>&1; then
        sudo yum install -y ffmpeg espeak-ng libsndfile sox
    fi
fi

# 2. Check Python version (3.10 or 3.11 recommended for C-extensions)
echo "[2/4] Verifying Python runtime..."
PYTHON_BIN=""
for py_cmd in python3.11 python3.10 python3; do
    if command -v "$py_cmd" >/dev/null 2>&1; then
        PYTHON_BIN="$py_cmd"
        break
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "Error: Python 3 not found on system."
    exit 1
fi

echo "Using Python binary: $PYTHON_BIN ($($PYTHON_BIN -V))"

# 3. Create or update virtual environment
TRAIN_VENV="training_venv"
if [ ! -d "$TRAIN_VENV" ]; then
    echo "[3/4] Creating virtual environment at: $TRAIN_VENV ..."
    "$PYTHON_BIN" -m venv "$TRAIN_VENV"
else
    echo "[3/4] Virtual environment $TRAIN_VENV already exists."
fi

# Activate environment
source "$TRAIN_VENV/bin/activate"
pip install --upgrade pip setuptools wheel

# 4. Install training packages
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[4/4] Installing TTS and S2S training dependencies..."
pip install -r "$SCRIPT_DIR/requirements-tts.txt"
pip install -r "$SCRIPT_DIR/requirements-s2s.txt"

echo "======================================================================"
echo "✅ Environment setup complete!"
echo "Activate via: source $TRAIN_VENV/bin/activate"
echo "======================================================================"
