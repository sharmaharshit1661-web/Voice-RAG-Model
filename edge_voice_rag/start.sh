#!/usr/bin/env bash
# ==============================================================================
# Edge Voice RAG — Next-Gen Sub-Second Voice AI Pipeline Launcher
# ==============================================================================

set -e

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
ROOT_DIR="$( cd "$DIR/.." >/dev/null 2>&1 && pwd )"

echo "⚡ Starting Edge Voice RAG System..."

# 1. Activate Python Environment
if [ -d "$ROOT_DIR/venv" ]; then
    source "$ROOT_DIR/venv/bin/activate"
fi

# 2. Check Backend Dependencies
export PYTHONPATH="$ROOT_DIR:$PYTHONPATH"

# 3. Start Backend in Background
echo "🚀 Launching FastAPI SSE Backend on http://localhost:8001..."
python3 -m uvicorn edge_voice_rag.backend.main:app --host 0.0.0.0 --port 8001 --reload &
BACKEND_PID=$!

# 4. Start Frontend
echo "✨ Starting Vite React Frontend on http://localhost:5174..."
cd "$DIR/frontend"
if [ ! -d "node_modules" ]; then
    echo "📦 Installing frontend dependencies..."
    npm install
fi

# Trap exits to kill background processes cleanly
trap "echo '🛑 Stopping services...'; kill $BACKEND_PID 2>/dev/null; exit 0" SIGINT SIGTERM

npm run dev
