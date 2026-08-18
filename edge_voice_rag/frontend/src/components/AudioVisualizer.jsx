import React, { useEffect, useRef } from 'react';

export default function AudioVisualizer({ isRecording, isSpeaking, stream }) {
  const canvasRef = useRef(null);
  const animationFrameRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let audioCtx;
    let analyser;
    let source;

    if (isRecording && stream) {
      try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioCtx.createAnalyser();
        analyser.fftSize = 64;
        source = audioCtx.createMediaStreamSource(stream);
        source.connect(analyser);
      } catch (err) {
        console.warn('AudioContext visualization initialization failed:', err);
      }
    }

    const draw = () => {
      animationFrameRef.current = requestAnimationFrame(draw);
      const width = canvas.width;
      const height = canvas.height;
      ctx.clearRect(0, 0, width, height);

      const barCount = 24;
      const barWidth = 3;
      const gap = (width - barCount * barWidth) / (barCount - 1);

      let dataArray = new Uint8Array(barCount);
      if (analyser && isRecording) {
        analyser.getByteFrequencyData(dataArray);
      }

      for (let i = 0; i < barCount; i++) {
        let barHeight = 6;
        if (isRecording && analyser) {
          barHeight = Math.max(6, (dataArray[i] / 255) * height * 0.9);
        } else if (isSpeaking) {
          // Dynamic pulsing wave when speaking
          const time = Date.now() / 200;
          barHeight = 8 + Math.sin(time + i * 0.4) * 14;
        }

        const x = i * (barWidth + gap);
        const y = (height - barHeight) / 2;

        const gradient = ctx.createLinearGradient(0, y, 0, y + barHeight);
        if (isRecording) {
          gradient.addColorStop(0, '#ff4757');
          gradient.addColorStop(1, '#ff6b81');
        } else if (isSpeaking) {
          gradient.addColorStop(0, '#2ed573');
          gradient.addColorStop(1, '#10ac84');
        } else {
          gradient.addColorStop(0, 'rgba(255, 255, 255, 0.2)');
          gradient.addColorStop(1, 'rgba(255, 255, 255, 0.05)');
        }

        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, [2, 2, 2, 2]);
        ctx.fill();
      }
    };

    draw();

    return () => {
      if (animationFrameRef.current) cancelAnimationFrame(animationFrameRef.current);
      if (source) source.disconnect();
      if (audioCtx && audioCtx.state !== 'closed') audioCtx.close();
    };
  }, [isRecording, isSpeaking, stream]);

  return (
    <div className="audio-visualizer-container">
      <canvas ref={canvasRef} width={180} height={40} className="visualizer-canvas" />
    </div>
  );
}
