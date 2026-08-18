import React, { useState } from 'react';
import { BookOpen, ExternalLink, ChevronDown, ChevronUp, ShieldCheck } from 'lucide-react';

export default function CitationViewer({ chunks = [], citations = [] }) {
  const [expandedChunkId, setExpandedChunkId] = useState(null);

  if (!chunks || chunks.length === 0) return null;

  return (
    <div className="citations-card">
      <div className="citations-header">
        <div className="citations-title">
          <BookOpen size={16} className="text-accent" />
          <span>Grounded Source Passages ({chunks.length})</span>
        </div>
        <div className="citations-status">
          <ShieldCheck size={14} className="text-success" />
          <span>Vector Distance Verified</span>
        </div>
      </div>

      <div className="chunks-list">
        {chunks.map((chunk, idx) => {
          const isCited = citations.includes(chunk.chunk_id) || citations.includes(`chunk_${chunk.chunk_id}`);
          const isExpanded = expandedChunkId === chunk.chunk_id;
          const score = (1 - (chunk.distance || 0)).toFixed(3);

          return (
            <div
              key={chunk.chunk_id || idx}
              className={`chunk-item ${isCited ? 'chunk-cited' : ''}`}
            >
              <div
                className="chunk-head"
                onClick={() => setExpandedChunkId(isExpanded ? null : chunk.chunk_id)}
              >
                <div className="chunk-id-tag">
                  <span className="chunk-badge">
                    {isCited ? '⭐ Cited' : 'Passage'} #{chunk.chunk_id}
                  </span>
                  <span className="chunk-distance">
                    Similarity: <strong>{score}</strong>
                  </span>
                </div>
                <button className="chunk-toggle-btn" aria-label="Toggle details">
                  {isExpanded ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
              </div>

              <div className={`chunk-body ${isExpanded ? 'expanded' : 'collapsed'}`}>
                <p className="chunk-text">{chunk.text}</p>
                {chunk.parent_id && (
                  <div className="chunk-parent-meta">
                    Parent Doc: <code>{chunk.parent_id}</code>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
