import React, { useState, useEffect, useRef } from 'react';
import {
  Mic,
  MicOff,
  Send,
  Volume2,
  VolumeX,
  Sparkles,
  Zap,
  RotateCcw,
  Activity,
  Globe,
  Radio,
} from 'lucide-react';
import AudioVisualizer from './components/AudioVisualizer';
import LatencyWaterfall from './components/LatencyWaterfall';
import CitationViewer from './components/CitationViewer';
import { speechEngine } from './tts/speechEngine';
import { LANGUAGE_OPTIONS } from './tts/voiceMap';

const SAMPLE_QUERIES = [
  { text: 'भारत की राजधानी क्या है और इसका इतिहास क्या है?', lang: 'hi', label: '🇮🇳 Capital of India (HI)' },
  { text: 'What are the main causes and effects of climate change?', lang: 'en', label: '🌍 Climate Change (EN)' },
  { text: 'தமிழ்நாட்டின் தலைநகரம் எது?', lang: 'ta', label: '🏛️ Capital of TN (TA)' },
  { text: 'How does FastEmbed ONNX vectorization improve RAG speed?', lang: 'en', label: '⚡ FastEmbed ONNX (EN)' },
];

export default function App() {
  const [query, setQuery] = useState('');
  const [selectedLang, setSelectedLang] = useState('auto');
  const [isRecording, setIsRecording] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [currentAnswer, setCurrentAnswer] = useState('');
  const [retrievedChunks, setRetrievedChunks] = useState([]);
  const [citations, setCitations] = useState([]);
  const [latencies, setLatencies] = useState(null);
  const [ttsFirstAudioMs, setTtsFirstAudioMs] = useState(0);
  const [streamAudio, setStreamAudio] = useState(null);
  const [currentStage, setCurrentStage] = useState('');

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);

  // Initialize Speech Engine hooks
  useEffect(() => {
    speechEngine.setLanguage(selectedLang);
    speechEngine.onSentenceStart = () => setIsSpeaking(true);
    speechEngine.onQueueEmpty = () => setIsSpeaking(false);
    speechEngine.onFirstAudioTime = (ms) => setTtsFirstAudioMs(ms);

    return () => {
      speechEngine.stop();
    };
  }, [selectedLang]);

  // Handle SSE streaming from response
  const processSSEStream = async (response) => {
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const event = JSON.parse(line.slice(6));

          if (event.event === 'transcript') {
            setQuery(event.transcript);
            if (event.detected_lang) setSelectedLang(event.detected_lang);
          } else if (event.event === 'stage') {
            setCurrentStage(event.stage);
            if (event.ttft_ms) {
              setLatencies((prev) => ({ ...(prev || {}), ttft_ms: event.ttft_ms }));
            }
          } else if (event.event === 'chunks') {
            setRetrievedChunks(event.chunks || []);
          } else if (event.event === 'token') {
            setCurrentAnswer((prev) => prev + event.token);
          } else if (event.event === 'sentence') {
            // Instantly feed sentence to In-Browser TTS Queue
            speechEngine.enqueueSentence(event.text);
          } else if (event.event === 'done') {
            const resp = event.response;
            setCurrentAnswer(resp.answer);
            setCitations(resp.citations || []);
            setRetrievedChunks(resp.retrieved_chunks || []);
            setLatencies(resp.latencies || null);
            setCurrentStage('complete');
          } else if (event.event === 'error') {
            alert(`Error: ${event.message}`);
          }
        } catch (err) {
          console.error('SSE JSON parsing error:', err);
        }
      }
    }
  };

  // Submit Text Query
  const handleTextSubmit = async (e) => {
    if (e) e.preventDefault();
    if (!query.trim() || isStreaming) return;

    speechEngine.startSession();
    setIsStreaming(true);
    setCurrentAnswer('');
    setRetrievedChunks([]);
    setCitations([]);
    setLatencies(null);
    setTtsFirstAudioMs(0);
    setCurrentStage('connecting');

    try {
      const response = await fetch('/api/query/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query: query.trim(),
          language: selectedLang,
          top_k: 5,
        }),
      });

      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      await processSSEStream(response);
    } catch (err) {
      console.error('Query execution failed:', err);
      alert(`Query failed: ${err.message}`);
    } finally {
      setIsStreaming(false);
    }
  };

  // Voice Recording Toggle
  const toggleRecording = async () => {
    if (isRecording) {
      // Stop recording
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        mediaRecorderRef.current.stop();
      }
      setIsRecording(false);
    } else {
      // Start recording
      try {
        speechEngine.stop();
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        setStreamAudio(stream);
        audioChunksRef.current = [];

        const mediaRecorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });
        mediaRecorderRef.current = mediaRecorder;

        mediaRecorder.ondataavailable = (event) => {
          if (event.data.size > 0) audioChunksRef.current.push(event.data);
        };

        mediaRecorder.onstop = async () => {
          stream.getTracks().forEach((track) => track.stop());
          setStreamAudio(null);

          const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
          const reader = new FileReader();
          reader.readAsDataURL(audioBlob);
          reader.onloadend = async () => {
            const base64Audio = reader.result.split(',')[1];
            await handleVoiceSubmit(base64Audio);
          };
        };

        mediaRecorder.start(250);
        setIsRecording(true);
      } catch (err) {
        console.error('Microphone access denied:', err);
        alert('Could not access microphone. Please grant permission.');
      }
    }
  };

  // Submit Base64 Voice Query
  const handleVoiceSubmit = async (base64Audio) => {
    speechEngine.startSession();
    setIsStreaming(true);
    setCurrentAnswer('');
    setRetrievedChunks([]);
    setCitations([]);
    setLatencies(null);
    setTtsFirstAudioMs(0);
    setCurrentStage('transcribing');

    try {
      const response = await fetch('/api/query/voice', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          audio_base64: base64Audio,
          language_hint: selectedLang === 'auto' ? 'hi-IN' : `${selectedLang}-IN`,
          top_k: 5,
        }),
      });

      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      await processSSEStream(response);
    } catch (err) {
      console.error('Voice query failed:', err);
      alert(`Voice query failed: ${err.message}`);
    } finally {
      setIsStreaming(false);
    }
  };

  const handleStopSpeaking = () => {
    speechEngine.stop();
    setIsSpeaking(false);
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="brand-section">
          <div className="brand-logo">
            <Zap size={26} />
          </div>
          <div>
            <h1 className="brand-title">Edge Voice RAG</h1>
            <p className="brand-subtitle">
              FastEmbed ONNX + LanceDB + Groq LPU + In-Browser WebGPU/WebSpeech TTS
            </p>
          </div>
        </div>

        <div className="header-controls">
          <select
            className="lang-select"
            value={selectedLang}
            onChange={(e) => setSelectedLang(e.target.value)}
            aria-label="Select language"
          >
            {LANGUAGE_OPTIONS.map((opt) => (
              <option key={opt.code} value={opt.code}>
                {opt.flag} {opt.name}
              </option>
            ))}
          </select>
        </div>
      </header>

      {/* Main Interaction Hub */}
      <main className="main-stage-card">
        <form onSubmit={handleTextSubmit} className="interaction-bar">
          <button
            type="button"
            className={`mic-button ${isRecording ? 'recording' : ''}`}
            onClick={toggleRecording}
            title={isRecording ? 'Stop Recording' : 'Hold / Click to Speak'}
            aria-label="Toggle voice recording"
          >
            {isRecording ? <MicOff size={28} /> : <Mic size={28} />}
          </button>

          <div className="text-input-wrapper">
            <input
              type="text"
              className="query-input"
              placeholder={isRecording ? 'Listening to voice...' : 'Ask any question or tap mic to speak...'}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              disabled={isRecording || isStreaming}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={!query.trim() || isStreaming}
              aria-label="Send Query"
            >
              <Send size={20} />
            </button>
          </div>
        </form>

        {/* Live Audio Waveform & Status */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <AudioVisualizer
            isRecording={isRecording}
            isSpeaking={isSpeaking}
            stream={streamAudio}
          />
          {currentStage && (
            <span style={{ fontSize: '0.8rem', color: 'var(--accent-cyan)', fontFamily: 'var(--font-mono)' }}>
              ⚡ Stage: {currentStage}
            </span>
          )}
        </div>

        {/* Sample Queries */}
        <div className="sample-chips-row">
          <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
            <Sparkles size={13} /> Try:
          </span>
          {SAMPLE_QUERIES.map((sq, i) => (
            <button
              key={i}
              type="button"
              className="sample-chip"
              onClick={() => {
                setQuery(sq.text);
                setSelectedLang(sq.lang);
              }}
            >
              {sq.label}
            </button>
          ))}
        </div>

        {/* Live Answer Box */}
        {(currentAnswer || isStreaming) && (
          <div className="answer-stage">
            <div className="answer-header">
              <div className="speaker-indicator">
                {isSpeaking ? (
                  <>
                    <Volume2 size={16} className="text-success" />
                    <span>In-Browser Voice Speaking...</span>
                  </>
                ) : (
                  <>
                    <Radio size={16} />
                    <span>Grounded Answer</span>
                  </>
                )}
              </div>

              {isSpeaking && (
                <button
                  type="button"
                  className="stop-voice-btn"
                  onClick={handleStopSpeaking}
                >
                  <VolumeX size={14} /> Stop Voice
                </button>
              )}
            </div>

            <p className="answer-text">
              {currentAnswer || <span style={{ color: 'var(--text-muted)' }}>Thinking & streaming...</span>}
            </p>
          </div>
        )}
      </main>

      {/* Latency Waterfall Breakdown */}
      {latencies && (
        <LatencyWaterfall
          latencies={latencies}
          ttsFirstAudioMs={ttsFirstAudioMs}
        />
      )}

      {/* Citation Sources */}
      {retrievedChunks.length > 0 && (
        <CitationViewer
          chunks={retrievedChunks}
          citations={citations}
        />
      )}
    </div>
  );
}
