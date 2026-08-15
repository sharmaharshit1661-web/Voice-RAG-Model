import { useState, useRef, useCallback, useEffect } from 'react'
import './index.css'

const API_BASE = 'http://localhost:8000'

// ============================================================================
// API Service
// ============================================================================

async function submitTextQuery(query, language) {
  const res = await fetch(`${API_BASE}/query/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, language }),
  })
  if (!res.ok) throw new Error(`API error: ${res.status}`)
  return res.json()
}

async function submitVoiceQuery(audioBlob) {
  const buffer = await audioBlob.arrayBuffer()
  const base64 = btoa(
    new Uint8Array(buffer).reduce((data, byte) => data + String.fromCharCode(byte), '')
  )
  const res = await fetch(`${API_BASE}/query/voice`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ audio_base64: base64 }),
  })
  if (!res.ok) throw new Error(`API error: ${res.status}`)
  return res.json()
}

async function fetchHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`)
    if (!res.ok) return null
    return res.json()
  } catch {
    return null
  }
}

async function fetchConfig() {
  try {
    const res = await fetch(`${API_BASE}/config`)
    if (!res.ok) return null
    return res.json()
  } catch {
    return null
  }
}

// ============================================================================
// Components
// ============================================================================

function Header({ health }) {
  const isOnline = health !== null
  const indexLoaded = health?.index_loaded ?? health?.index_ready

  return (
    <header className="app-header">
      <div className="app-logo">
        <div className="logo-icon">🎙️</div>
        <div className="logo-text">
          <h1>Voice RAG</h1>
          <p>Retrieval-Augmented Generation Pipeline</p>
        </div>
      </div>
      <div className="header-status">
        {indexLoaded !== undefined && (
          <div className={`status-badge ${indexLoaded ? '' : 'offline'}`}>
            <span className="status-dot" />
            {indexLoaded ? 'Index Loaded' : 'No Index'}
          </div>
        )}
        <div className={`status-badge ${isOnline ? '' : 'offline'}`}>
          <span className="status-dot" />
          {isOnline ? 'Connected' : 'Offline'}
        </div>
      </div>
    </header>
  )
}

function InputModeToggle({ mode, setMode }) {
  return (
    <div className="input-mode-toggle">
      <button
        className={`mode-btn ${mode === 'voice' ? 'active' : ''}`}
        onClick={() => setMode('voice')}
      >
        🎤 Voice
      </button>
      <button
        className={`mode-btn ${mode === 'text' ? 'active' : ''}`}
        onClick={() => setMode('text')}
      >
        ⌨️ Text
      </button>
    </div>
  )
}

function AudioVisualizer() {
  return (
    <div className="audio-visualizer">
      {Array.from({ length: 7 }).map((_, i) => (
        <div key={i} className="viz-bar" />
      ))}
    </div>
  )
}

function VoiceInput({ onRecordingComplete, isProcessing }) {
  const [isRecording, setIsRecording] = useState(false)
  const mediaRecorderRef = useRef(null)
  const chunksRef = useRef([])

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' })
      mediaRecorderRef.current = mediaRecorder
      chunksRef.current = []

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data)
      }

      mediaRecorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' })
        stream.getTracks().forEach((t) => t.stop())
        onRecordingComplete(blob)
      }

      mediaRecorder.start()
      setIsRecording(true)
    } catch (err) {
      console.error('Mic access denied:', err)
    }
  }, [onRecordingComplete])

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
      mediaRecorderRef.current.stop()
      setIsRecording(false)
    }
  }, [])

  return (
    <div className="voice-input-area">
      {isRecording && <AudioVisualizer />}
      <button
        className={`mic-button ${isRecording ? 'recording' : ''}`}
        onClick={isRecording ? stopRecording : startRecording}
        disabled={isProcessing}
        id="mic-button"
        aria-label={isRecording ? 'Stop recording' : 'Start recording'}
      >
        {isRecording ? '⏹' : '🎤'}
      </button>
      <p className="mic-label">
        {isProcessing ? (
          'Processing your query...'
        ) : isRecording ? (
          <span className="recording-text">Recording... Click to stop</span>
        ) : (
          'Click to start recording your question'
        )}
      </p>
    </div>
  )
}

function TextInput({ onSubmit, isProcessing }) {
  const [query, setQuery] = useState('')
  const [language, setLanguage] = useState('en')

  const handleSubmit = (e) => {
    e.preventDefault()
    if (query.trim() && !isProcessing) {
      onSubmit(query.trim(), language)
      setQuery('')
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSubmit(e)
    }
  }

  return (
    <div className="text-input-area">
      <div className="language-selector">
        <label htmlFor="lang-select">Language</label>
        <select
          id="lang-select"
          className="lang-select"
          value={language}
          onChange={(e) => setLanguage(e.target.value)}
        >
          <option value="en">English</option>
          <option value="hi">Hindi</option>
          <option value="ta">Tamil</option>
        </select>
      </div>
      <form onSubmit={handleSubmit}>
        <div className="text-input-wrapper">
          <textarea
            className="text-input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question... (Enter to send, Shift+Enter for new line)"
            disabled={isProcessing}
            rows={1}
            id="text-input"
          />
          <button
            type="submit"
            className="submit-btn"
            disabled={!query.trim() || isProcessing}
            id="submit-btn"
          >
            {isProcessing ? '⏳' : '→'} Send
          </button>
        </div>
      </form>
    </div>
  )
}

function LoadingState({ stage }) {
  const stageMessages = {
    stt: 'Transcribing audio...',
    embed: 'Embedding query...',
    input_guardrail: 'Running safety checks...',
    retrieval: 'Searching knowledge base...',
    retrieval_gate: 'Checking confidence...',
    rerank: 'Reranking results...',
    generation: 'Generating answer...',
    groundedness_check: 'Verifying groundedness...',
  }

  return (
    <div className="loading-area">
      <div className="loading-spinner" />
      <p className="loading-text">Processing your query</p>
      {stage && <p className="loading-stage">{stageMessages[stage] || stage}</p>}
    </div>
  )
}

function TranscriptCard({ transcript, language }) {
  return (
    <div className="response-card glass-card transcript-card">
      <div className="response-header">
        <span className="icon">📝</span>
        TRANSCRIPT
      </div>
      <p className="transcript-text">"{transcript}"</p>
      {language && (
        <div className="transcript-meta">
          <span className="meta-tag">lang: {language}</span>
        </div>
      )}
    </div>
  )
}

function AnswerCard({ result }) {
  // Highlight citations in the answer text
  const highlightCitations = (text) => {
    if (!text) return text
    return text.replace(/\[([^\]]+)\]/g, '<span class="citation">[$1]</span>')
  }

  return (
    <div className="response-card glass-card answer-card">
      <div className="response-header">
        <span className="icon">✨</span>
        ANSWER
        {result.is_fallback && <span className="meta-tag" style={{ marginLeft: 'auto' }}>fallback model</span>}
      </div>
      <div
        className="answer-text"
        dangerouslySetInnerHTML={{ __html: highlightCitations(result.answer) }}
      />
      {result.citations && result.citations.length > 0 && (
        <div className="citations-section">
          <p className="citations-title">📎 Sources</p>
          <div className="citation-list">
            {result.citations.map((cid, i) => (
              <span key={i} className="citation-chip">{cid}</span>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function RefusalCard({ result }) {
  return (
    <div className="response-card glass-card refusal-card">
      <div className="response-header">
        <span className="icon">🛡️</span>
        GUARDRAIL ACTIVATED
      </div>
      <p className="refusal-text">{result.refusal_message || result.refusal_reason || 'Request was refused by a guardrail.'}</p>
      {result.refusal_reason && (
        <p className="refusal-reason">Reason: {result.refusal_reason}</p>
      )}
    </div>
  )
}

function ErrorCard({ error }) {
  return (
    <div className="response-card glass-card error-card">
      <div className="response-header">
        <span className="icon">⚠️</span>
        ERROR
      </div>
      <p className="error-text">{error}</p>
    </div>
  )
}

function LatencyPanel({ latencies }) {
  if (!latencies || Object.keys(latencies).length === 0) {
    return (
      <div className="latency-panel glass-card">
        <h3 className="panel-title">⏱️ Latency Breakdown</h3>
        <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          Run a query to see latency data
        </p>
      </div>
    )
  }

  const maxLatency = Math.max(...Object.values(latencies), 1)
  const total = Object.values(latencies).reduce((a, b) => a + b, 0)

  const getSpeedClass = (ms) => {
    if (ms < 100) return 'fast'
    if (ms < 500) return 'medium'
    return 'slow'
  }

  const stageLabels = {
    stt: 'Speech-to-Text',
    embed: 'Query Embedding',
    input_guardrail: 'Input Guardrail',
    retrieval: 'Hybrid Retrieval',
    retrieval_gate: 'Confidence Gate',
    rerank: 'Cross-Encoder Rerank',
    generation: 'LLM Generation',
    groundedness_check: 'Groundedness Check',
  }

  const stageOrder = [
    'stt', 'embed', 'input_guardrail', 'retrieval',
    'retrieval_gate', 'rerank', 'generation', 'groundedness_check'
  ]

  const orderedStages = stageOrder.filter((s) => s in latencies)
  // Add any stages not in the predefined order
  Object.keys(latencies).forEach((s) => {
    if (!orderedStages.includes(s)) orderedStages.push(s)
  })

  return (
    <div className="latency-panel glass-card">
      <h3 className="panel-title">⏱️ Latency Breakdown</h3>
      <div className="latency-grid">
        {orderedStages.map((stage) => {
          const ms = latencies[stage]
          const speedClass = getSpeedClass(ms)
          const barWidth = (ms / maxLatency) * 100
          return (
            <div key={stage} className="latency-row">
              <div style={{ flex: 1 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                  <span className="latency-stage">
                    {stageLabels[stage] || stage}
                  </span>
                  <span className={`latency-value ${speedClass}`}>
                    {ms.toFixed(1)}ms
                  </span>
                </div>
                <div className="latency-bar-container">
                  <div
                    className={`latency-bar ${speedClass}`}
                    style={{ width: `${barWidth}%` }}
                  />
                </div>
              </div>
            </div>
          )
        })}
      </div>
      <div className="latency-total">
        <span className="label">Total Pipeline</span>
        <span className="value">{total.toFixed(0)}ms</span>
      </div>
    </div>
  )
}

function ConfigPanel({ config }) {
  if (!config) return null

  return (
    <div className="config-panel glass-card">
      <h3 className="panel-title">⚙️ System Config</h3>
      <div className="config-grid">
        <div className="config-row">
          <span className="config-label">Embedding</span>
          <span className="config-value">{config.embedding_model ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Reranker</span>
          <span className="config-value">{config.reranker_model ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Generation</span>
          <span className="config-value">{config.generation_model ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Strategy</span>
          <span className="config-value">{config.active_chunking_strategy ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Languages</span>
          <span className="config-value">{config.target_languages?.join(', ') ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Retrieval K</span>
          <span className="config-value">{config.retrieval_top_k ?? 'N/A'}</span>
        </div>
        <div className="config-row">
          <span className="config-label">Rerank K</span>
          <span className="config-value">{config.rerank_top_k ?? 'N/A'}</span>
        </div>
      </div>
    </div>
  )
}

function EmptyState() {
  return (
    <div className="empty-state">
      <div className="empty-icon">🔍</div>
      <h2 className="empty-title">Ready to answer your questions</h2>
      <p className="empty-description">
        Use voice input or type your question below. The system will search through
        the MSMARCO-XI knowledge base and provide grounded, cited answers.
      </p>
    </div>
  )
}

// ============================================================================
// Main App
// ============================================================================

function App() {
  const [inputMode, setInputMode] = useState('text')
  const [isProcessing, setIsProcessing] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [health, setHealth] = useState(null)
  const [config, setConfig] = useState(null)
  const [processingStage, setProcessingStage] = useState(null)

  // Fetch health and config on mount
  useEffect(() => {
    const checkStatus = async () => {
      const h = await fetchHealth()
      setHealth(h)
      const c = await fetchConfig()
      setConfig(c)
    }
    checkStatus()
    const interval = setInterval(checkStatus, 15000)
    return () => clearInterval(interval)
  }, [])

  const handleTextSubmit = async (query, language) => {
    setIsProcessing(true)
    setError(null)
    setResult(null)
    setProcessingStage('embed')

    try {
      // Simulate stage progression
      const stages = ['embed', 'input_guardrail', 'retrieval', 'rerank', 'generation', 'groundedness_check']
      let stageIdx = 0
      const stageInterval = setInterval(() => {
        stageIdx++
        if (stageIdx < stages.length) {
          setProcessingStage(stages[stageIdx])
        }
      }, 600)

      const res = await submitTextQuery(query, language)
      clearInterval(stageInterval)
      setResult(res)
    } catch (err) {
      setError(err.message || 'Failed to get response. Is the backend running?')
    } finally {
      setIsProcessing(false)
      setProcessingStage(null)
    }
  }

  const handleVoiceSubmit = async (audioBlob) => {
    setIsProcessing(true)
    setError(null)
    setResult(null)
    setProcessingStage('stt')

    try {
      const stages = ['stt', 'embed', 'input_guardrail', 'retrieval', 'rerank', 'generation', 'groundedness_check']
      let stageIdx = 0
      const stageInterval = setInterval(() => {
        stageIdx++
        if (stageIdx < stages.length) {
          setProcessingStage(stages[stageIdx])
        }
      }, 800)

      const res = await submitVoiceQuery(audioBlob)
      clearInterval(stageInterval)
      setResult(res)
    } catch (err) {
      setError(err.message || 'Failed to process voice query')
    } finally {
      setIsProcessing(false)
      setProcessingStage(null)
    }
  }

  return (
    <>
      <div className="app-background" />
      <Header health={health} />

      <main className="app-main">
        <div className="query-section">
          <InputModeToggle mode={inputMode} setMode={setInputMode} />

          <div className="glass-card" style={{ padding: 'var(--space-lg)' }}>
            {inputMode === 'voice' ? (
              <VoiceInput
                onRecordingComplete={handleVoiceSubmit}
                isProcessing={isProcessing}
              />
            ) : (
              <TextInput onSubmit={handleTextSubmit} isProcessing={isProcessing} />
            )}
          </div>

          <div className="response-area">
            {isProcessing && <LoadingState stage={processingStage} />}

            {error && <ErrorCard error={error} />}

            {result && !result.refused && result.transcript && (
              <TranscriptCard
                transcript={result.transcript}
                language={result.language_code}
              />
            )}

            {result && result.refused && <RefusalCard result={result} />}

            {result && !result.refused && result.answer && <AnswerCard result={result} />}

            {!result && !error && !isProcessing && <EmptyState />}
          </div>
        </div>

        <aside className="sidebar">
          <LatencyPanel latencies={result?.latencies} />
          <ConfigPanel config={config} />
        </aside>
      </main>
    </>
  )
}

export default App
