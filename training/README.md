# Multilingual TTS & Speech-to-Speech (S2S) Training Environment

This directory provides the complete toolkit to preprocess audio datasets, train/fine-tune multilingual **Text-to-Speech (TTS)** and **Speech-to-Speech (S2S)** models across Indic and global languages, and evaluate synthesis performance.

---

## 📁 Directory Structure

```
training/
├── environment/
│   ├── setup_env.sh              # Automatic environment & dependency setup
│   ├── requirements-tts.txt      # PyTorch, F5-TTS, Matcha, Vocos, Phonemizer
│   └── requirements-s2s.txt      # SeamlessCommunication, EnCodec, Fairseq2, BLEU
├── datasets/
│   ├── audio_cleaner.py          # Resampling, LUFS loudness & silence trimming
│   ├── text_normalizer.py       # Indic script cleaner & espeak-ng G2P phonemizer
│   └── prepare_dataset.py        # Manifest builder (JSONL format with durations)
├── tts/
│   ├── configs/
│   │   ├── f5_tts_multilingual.yaml # Diffusion Transformer flow-matching config
│   │   └── matcha_indic.yaml        # Fast ODE acoustic model config
│   ├── train_f5_tts.py           # Training/Fine-tuning runner (Accelerate/MPS/CUDA)
│   └── infer_tts.py              # Inference & RTF benchmark
├── s2s/
│   ├── configs/
│   │   └── seamless_m4t_s2st.yaml   # Multilingual S2ST config
│   ├── train_s2s.py              # Speech-to-speech fine-tuning runner
│   └── infer_s2s.py              # End-to-end speech-in -> speech-out inference
└── evaluation/
    ├── evaluate_tts.py           # Mel-Cepstral Distortion (MCD) & CER metric
    └── evaluate_s2s.py           # ASR-BLEU & translation fidelity metric
```

---

## 🚀 Quick Start

### 1. Setup Environment
```bash
# Make script executable and run setup
chmod +x training/environment/setup_env.sh
./training/environment/setup_env.sh

# Activate training environment
source training_venv/bin/activate
```

### 2. Preprocess Audio & Prepare Manifests
```bash
# Clean audio folder (resample to 24kHz, trim silence, normalize loudness)
python training/datasets/audio_cleaner.py \
    --input-dir path/to/raw_wavs \
    --output-dir path/to/cleaned_wavs \
    --sample-rate 24000

# Build training manifest
python training/datasets/prepare_dataset.py \
    --audio-dir path/to/cleaned_wavs \
    --transcripts-file path/to/transcripts.tsv \
    --output-manifest data/training/tts_train.jsonl \
    --lang hi
```

### 3. Train / Fine-Tune Models

#### Multilingual Flow-Matching TTS (F5-TTS):
```bash
python training/tts/train_f5_tts.py --config training/tts/configs/f5_tts_multilingual.yaml
```

#### Multilingual Speech-to-Speech (S2ST):
```bash
python training/s2s/train_s2s.py --config training/s2s/configs/seamless_m4t_s2st.yaml
```

### 4. Run Inference & Benchmarking

#### TTS Voice Generation & RTF Profiling:
```bash
python training/tts/infer_tts.py \
    --text "नमस्ते! बहुभाषी स्पीच मॉडल में आपका स्वागत है।" \
    --lang hi \
    --output data/output/hindi_sample.wav
```

#### Speech-to-Speech Translation:
```bash
python training/s2s/infer_s2s.py \
    --input-audio data/sample_hi.wav \
    --src-lang hin \
    --tgt-lang eng \
    --output data/output/translated_en.wav
```

### 5. Evaluate Quality
```bash
# Measure Mel-Cepstral Distortion (MCD)
python training/evaluation/evaluate_tts.py \
    --synth-audio data/output/hindi_sample.wav \
    --ref-audio data/reference/hindi_ref.wav
```
