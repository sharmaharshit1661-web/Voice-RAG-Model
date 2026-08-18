/**
 * In-Browser Client-Side Sentence Queue Speech Engine.
 * Synthesizes streamed LLM sentences incrementally with zero network lag.
 */

import { getBestVoice } from './voiceMap';

export class BrowserSpeechEngine {
  constructor() {
    this.queue = [];
    this.isSpeaking = false;
    this.currentUtterance = null;
    this.onSentenceStart = null;
    this.onSentenceEnd = null;
    this.onQueueEmpty = null;
    this.currentLanguage = 'en';
    this.rate = 1.05;
    this.pitch = 1.0;
    this.volume = 1.0;
    this.ttsStartTime = null;
    this.firstAudioPlayed = false;
    this.onFirstAudioTime = null;

    if (typeof window !== 'undefined' && window.speechSynthesis) {
      // Chrome requires warm-up call to load voices
      window.speechSynthesis.onvoiceschanged = () => {
        window.speechSynthesis.getVoices();
      };
    }
  }

  setLanguage(langCode) {
    this.currentLanguage = langCode;
  }

  setRate(rate) {
    this.rate = Math.max(0.5, Math.min(2.0, rate));
  }

  /**
   * Cleans citation tags [chunk_123] and markdown symbols before feeding to TTS voice
   */
  _cleanForSpeech(text) {
    return text
      .replace(/\[chunk_[a-zA-Z0-9_\-]+\]/g, '')
      .replace(/\[\d+\]/g, '')
      .replace(/[*_#`~]/g, '')
      .replace(/\s+/g, ' ')
      .trim();
  }

  /**
   * Enqueue a new sentence as it streams in from backend
   */
  enqueueSentence(sentenceText) {
    const cleaned = this._cleanForSpeech(sentenceText);
    if (!cleaned) return;

    this.queue.push(cleaned);
    if (!this.isSpeaking) {
      this._processQueue();
    }
  }

  _processQueue() {
    if (typeof window === 'undefined' || !window.speechSynthesis) return;

    if (this.queue.length === 0) {
      this.isSpeaking = false;
      if (this.onQueueEmpty) this.onQueueEmpty();
      return;
    }

    this.isSpeaking = true;
    const sentence = this.queue.shift();

    const utterance = new SpeechSynthesisUtterance(sentence);
    utterance.rate = this.rate;
    utterance.pitch = this.pitch;
    utterance.volume = this.volume;

    const voice = getBestVoice(this.currentLanguage);
    if (voice) {
      utterance.voice = voice;
      utterance.lang = voice.lang;
    }

    utterance.onstart = () => {
      if (!this.firstAudioPlayed) {
        this.firstAudioPlayed = true;
        if (this.onFirstAudioTime && this.ttsStartTime) {
          const latency = performance.now() - this.ttsStartTime;
          this.onFirstAudioTime(latency);
        }
      }
      if (this.onSentenceStart) this.onSentenceStart(sentence);
    };

    utterance.onend = () => {
      if (this.onSentenceEnd) this.onSentenceEnd(sentence);
      this._processQueue();
    };

    utterance.onerror = (e) => {
      console.warn('Browser SpeechSynthesis error:', e);
      this._processQueue();
    };

    this.currentUtterance = utterance;
    window.speechSynthesis.speak(utterance);
  }

  startSession() {
    this.stop();
    this.queue = [];
    this.firstAudioPlayed = false;
    this.ttsStartTime = performance.now();
  }

  stop() {
    if (typeof window !== 'undefined' && window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    this.queue = [];
    this.isSpeaking = false;
    this.currentUtterance = null;
  }
}

export const speechEngine = new BrowserSpeechEngine();
