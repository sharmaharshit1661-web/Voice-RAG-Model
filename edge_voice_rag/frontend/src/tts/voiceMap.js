/**
 * Multilingual language to BCP-47 voice mappings for in-browser SpeechSynthesis.
 */
export const LANGUAGE_OPTIONS = [
  { code: 'auto', name: 'Auto Detect', bcp47: 'en-US', flag: '🌐' },
  { code: 'hi', name: 'Hindi (हिन्दी)', bcp47: 'hi-IN', flag: '🇮🇳' },
  { code: 'en', name: 'English', bcp47: 'en-US', flag: '🇺🇸' },
  { code: 'ta', name: 'Tamil (தமிழ்)', bcp47: 'ta-IN', flag: '🇮🇳' },
  { code: 'te', name: 'Telugu (తెలుగు)', bcp47: 'te-IN', flag: '🇮🇳' },
  { code: 'bn', name: 'Bengali (বাংলা)', bcp47: 'bn-IN', flag: '🇮🇳' },
  { code: 'mr', name: 'Marathi (मराठी)', bcp47: 'mr-IN', flag: '🇮🇳' },
  { code: 'gu', name: 'Gujarati (ગુજરાતી)', bcp47: 'gu-IN', flag: '🇮🇳' },
  { code: 'kn', name: 'Kannada (ಕನ್ನಡ)', bcp47: 'kn-IN', flag: '🇮🇳' },
  { code: 'ml', name: 'Malayalam (മലയാളം)', bcp47: 'ml-IN', flag: '🇮🇳' },
  { code: 'pa', name: 'Punjabi (ਪੰਜਾਬੀ)', bcp47: 'pa-IN', flag: '🇮🇳' },
  { code: 'or', name: 'Odia (ଓଡ଼ିଆ)', bcp47: 'or-IN', flag: '🇮🇳' },
];

/**
 * Finds best available browser voice matching the target language code.
 */
export function getBestVoice(langCode = 'en') {
  if (typeof window === 'undefined' || !window.speechSynthesis) return null;
  const voices = window.speechSynthesis.getVoices();
  if (!voices || voices.length === 0) return null;

  const target = LANGUAGE_OPTIONS.find((l) => l.code === langCode) || LANGUAGE_OPTIONS[0];
  const prefix = target.bcp47.split('-')[0].toLowerCase();

  // 1. Exact match (e.g. hi-IN)
  let match = voices.find((v) => v.lang.toLowerCase() === target.bcp47.toLowerCase());
  if (match) return match;

  // 2. Language prefix match (e.g. hi)
  match = voices.find((v) => v.lang.toLowerCase().startsWith(prefix));
  if (match) return match;

  // 3. Fallback to default or English
  match = voices.find((v) => v.default) || voices.find((v) => v.lang.startsWith('en')) || voices[0];
  return match;
}
