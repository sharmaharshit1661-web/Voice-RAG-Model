# ⚡ Edge Voice RAG — Sub-Second Multilingual Voice AI

An ultra-low latency, next-generation **Voice-Enabled Multilingual Retrieval-Augmented Generation (RAG)** architecture combining:
* **Server-side FastEmbed (ONNX)** + **LanceDB** for sub-5ms local vector retrieval.
* **Groq LPU (`llama-3.1-8b-instant`)** for high-throughput sub-150ms token and sentence streaming over Server-Sent Events (SSE).
* **Client-side In-Browser Text-to-Speech (TTS) Queue** (WebGPU / WebSpeech API) for **instant zero-network audio playback**.

---

## 🌟 Architecture & Latency Advantage

```
┌─────────────────────────────────────────────────────────────┐
│                    CLIENT BROWSER (EDGE)                    │
│  User Voice  ──► Web Audio Visualizer                       │
│  Audio In    ──► Base64 WebM Stream                         │
│                                                             │
│  SSE Stream  ◄── Stream Tokens & Sentences                  │
│       │                                                     │
│       ▼                                                     │
│  In-Browser TTS Queue (WebGPU / WebSpeech) ──► Immediate    │
│  (Starts speaking 1st sentence while LLM generates 2nd) Audio Out
└──────────────────────────────┬──────────────────────────────┘
                               │ HTTP / SSE
┌──────────────────────────────▼──────────────────────────────┐
│                  FASTAPI BACKEND (PORT 8001)                │
│  1. Sarvam AI Saaras v3 STT Transcribe                      │
│  2. LRU In-Memory Query Cache (~0.5ms hit)                  │
│  3. FastEmbed ONNX Local Vector Embed (~3ms)                │
│  4. LanceDB Vector Search Top-K (~2ms)                      │
│  5. Distance Gate Safety Guardrail                          │
│  6. Groq Llama-3.1-8B-Instant Sentence Stream (~120ms TTFT) │
└─────────────────────────────────────────────────────────────┘
```

### Why This Architecture Wins:
1. **Zero Audio Lag**: Standard voice bots wait for full cloud TTS audio downloads (adding 400–1000ms delay). Here, the browser's client engine speaks each completed sentence chunk **concurrently with generation**.
2. **Zero Audio Cloud Cost**: All voice audio synthesis runs on the client's device.
3. **High Multilingual Intelligence**: Uses Groq Llama 3.1 8B for accurate Indic reasoning and source grounding without the hallucination risks of tiny 300M models.

---

## 📁 Repository Structure

```
edge_voice_rag/
├── backend/
│   ├── main.py          # FastAPI application with SSE streaming endpoints
│   ├── pipeline.py      # Async RAG pipeline with FastEmbed, LanceDB, and Groq
│   ├── config.py        # Settings & environment variable configuration
│   ├── schemas.py       # Pydantic v2 schemas for requests, responses, and events
│   ├── guardrails.py    # Input sanitization and distance threshold checks
│   └── requirements.txt # Python dependencies
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx                  # Main interface with voice & text streaming
│   │   ├── index.css                # Glassmorphism dark design system
│   │   ├── tts/
│   │   │   ├── speechEngine.js      # Client-side sentence audio queue manager
│   │   │   └── voiceMap.js          # Multilingual voice mappings (15+ Indic languages)
│   │   └── components/
│   │       ├── AudioVisualizer.jsx  # Real-time HTML5 audio waveform
│   │       ├── LatencyWaterfall.jsx # Live latency breakdown waterfall
│   │       └── CitationViewer.jsx   # Interactive source passage drawer
│   ├── package.json
│   └── vite.config.js
│
├── start.sh             # One-command startup script
└── README.md
```

---

## 🚀 Quickstart

### 1. Configure Environment Variables
Ensure your root `.env` file contains your API keys:
```env
GROQ_API_KEY=gsk_...
SARVAM_API_KEY=...
GENERATION_MODEL=llama-3.1-8b-instant
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

### 2. Launch Backend & Frontend
Run the unified startup script:
```bash
./edge_voice_rag/start.sh
```

- **Frontend UI**: [http://localhost:5174](http://localhost:5174)
- **Backend API Docs**: [http://localhost:8001/docs](http://localhost:8001/docs)
- **Health Check**: [http://localhost:8001/health](http://localhost:8001/health)

---

## 📊 Measured Latency Budget

| Pipeline Stage | Technology | Typical Duration |
|---|---|---|
| **Voice In (STT)** | Sarvam Saaras v3 | ~180 ms |
| **Embedding** | FastEmbed ONNX | ~3.5 ms |
| **Vector Search** | LanceDB Columnar Table | ~2.0 ms |
| **Time to First Token (TTFT)** | Groq `llama-3.1-8b-instant` | ~120 ms |
| **Audio Voice Out (TTS)** | **Client In-Browser Queue** | **~15 ms (0ms network delay)** |
| **Total Perceived Response Time** | **< 350 ms** |
