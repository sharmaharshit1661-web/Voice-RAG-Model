import React from 'react';
import { Zap, Clock, Cpu, Volume2, Database } from 'lucide-react';

export default function LatencyWaterfall({ latencies, ttsFirstAudioMs }) {
  if (!latencies) return null;

  const stages = [
    {
      key: 'stt_ms',
      label: 'Speech-to-Text (Sarvam Saaras)',
      icon: <Volume2 size={14} />,
      color: '#ff4757',
      value: latencies.stt_ms || 0,
      visible: Boolean(latencies.stt_ms && latencies.stt_ms > 0),
    },
    {
      key: 'embedding_ms',
      label: 'FastEmbed ONNX (Local Vectorizer)',
      icon: <Cpu size={14} />,
      color: '#a55eea',
      value: latencies.embedding_ms || 0,
      visible: true,
    },
    {
      key: 'retrieval_ms',
      label: 'LanceDB Cosine Retrieval',
      icon: <Database size={14} />,
      color: '#3867d6',
      value: latencies.retrieval_ms || 0,
      visible: true,
    },
    {
      key: 'ttft_ms',
      label: 'Groq LPU Time to First Token (TTFT)',
      icon: <Zap size={14} />,
      color: '#ffa502',
      value: latencies.ttft_ms || 0,
      visible: true,
    },
    {
      key: 'tts_playback',
      label: 'In-Browser TTS Synthesis (WebGPU/WASM)',
      icon: <Volume2 size={14} />,
      color: '#2ed573',
      value: ttsFirstAudioMs || 0,
      visible: Boolean(ttsFirstAudioMs && ttsFirstAudioMs > 0),
    },
  ];

  const activeStages = stages.filter((s) => s.visible && s.value > 0);
  const maxVal = Math.max(1, ...activeStages.map((s) => s.value));

  return (
    <div className="telemetry-card">
      <div className="telemetry-header">
        <div className="telemetry-title">
          <Clock size={16} className="telemetry-icon" />
          <span>Real-Time Latency Breakdown</span>
        </div>
        <div className="telemetry-badge">
          Total Pipeline: <strong>{Math.round(latencies.total_pipeline_ms || 0)}ms</strong>
        </div>
      </div>

      <div className="telemetry-bars">
        {activeStages.map((stage) => {
          const pct = Math.min(100, Math.max(8, (stage.value / maxVal) * 100));
          return (
            <div key={stage.key} className="telemetry-bar-row">
              <div className="bar-info">
                <span className="bar-icon" style={{ color: stage.color }}>{stage.icon}</span>
                <span className="bar-label">{stage.label}</span>
                <span className="bar-val">{Math.round(stage.value)}ms</span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: `${pct}%`,
                    backgroundColor: stage.color,
                    boxShadow: `0 0 10px ${stage.color}80`,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
