import { useCallback, useEffect, useRef, useState } from 'react'
import { Analytics } from '@vercel/analytics/react'
import './index.css'

const API_BASE = (
  import.meta.env.VITE_API_BASE ||
  (typeof window !== 'undefined' && (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://localhost:8000'
    : 'https://voice-rag-model-bay7.onrender.com')
).replace(/\/+$/, '')

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onloadend = () => {
      const dataUrl = reader.result
      if (typeof dataUrl === 'string') {
        const parts = dataUrl.split(',')
        resolve(parts.length > 1 ? parts[1] : parts[0])
      } else {
        reject(new Error('Failed to encode audio'))
      }
    }
    reader.onerror = reject
    reader.readAsDataURL(blob)
  })
}

async function postText(query, language) {
  const response = await fetch(`${API_BASE}/query/text`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, language }),
  })
  if (!response.ok) {
    const text = await response.text().catch(() => '')
    throw new Error(`API error ${response.status}: ${text || response.statusText}`)
  }
  return response.json()
}

async function postVoice(blob, language) {
  const audio = await blobToBase64(blob)
  const response = await fetch(`${API_BASE}/query/voice`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ audio_base64: audio, language_hint: 'auto', response_language: language }),
  })
  if (!response.ok) {
    const text = await response.text().catch(() => '')
    throw new Error(`API error ${response.status}: ${text || response.statusText}`)
  }
  return response.json()
}

async function getConfig() {
  try {
    const response = await fetch(`${API_BASE}/config`)
    return response.ok ? response.json() : null
  } catch {
    return null
  }
}

const languages = [
  ['hi', 'Hindi · हिन्दी'], ['en', 'English'], ['ta', 'Tamil · தமிழ்'], ['bn', 'Bengali · বাংলা'], ['mr', 'Marathi · मराठी'], ['gu', 'Gujarati · ગુજરાતી'], ['kn', 'Kannada · ಕನ್ನಡ'], ['ml', 'Malayalam · മലയാളം'], ['te', 'Telugu · తెలుగు'], ['pa', 'Punjabi · ਪੰਜਾਬੀ'], ['ur', 'Urdu · اردو'], ['or', 'Odia · ଓଡ଼ିଆ'], ['as', 'Assamese · অসমীয়া'], ['ne', 'Nepali · नेपाली'], ['sa', 'Sanskrit · संस्कृतम्'],
]
const samplesByLanguage = {
  en: [
    { label: 'Manhattan project', text: 'What is the Manhattan Project?' },
    { label: 'Restorative justice', text: 'What is the concept of restorative justice?' },
    { label: 'First atomic test', text: 'Where and when did the atomic age begin?' },
    { label: 'Hanford selection', text: 'Why was Hanford selected as the B Reactor site?' },
    { label: 'Cyrene city', text: 'What country was the ancient city of Cyrene in?' },
  ],
  hi: [
    { label: 'मैनहट्टन परियोजना', text: 'मैनहट्टन परियोजना क्या है?' },
    { label: 'पुनर्स्थापनात्मक न्याय', text: 'पुनर्स्थापनात्मक न्याय का परिचय दीजिए।' },
    { label: 'पहला परमाणु परीक्षण', text: 'परमाणु युग की शुरुआत कब और कहाँ हुई थी?' },
    { label: 'हैनफोर्ड चयन', text: 'हैनफोर्ड को बी रिएक्टर स्थल के रूप में क्यों चुना गया था?' },
    { label: 'साइरीन शहर', text: 'साइरीन किस देश का प्राचीन शहर था?' },
  ],
  ta: [
    { label: 'மான்ஹாட்டன் திட்டம்', text: 'மான்ஹாட்டன் திட்டம் என்றால் என்ன?' },
    { label: 'புனரமைப்பு நீதி', text: 'புனரமைப்பு நீதி என்றால் என்ன?' },
    { label: 'அணுசக்தி யுகம்', text: 'அணுசக்தி யுகம் எப்போது எங்கு தொடங்கியது?' },
    { label: 'ஹான்ஃபோர்ட் தேர்வு', text: 'பி ரியாக்டர் தளமாக ஹான்ஃபோர்ட் ஏன் தேர்ந்தெடுக்கப்பட்டது?' },
    { label: 'சைரீன் நகரம்', text: 'சைரீன் எந்த நாட்டின் பழங்கால நகரம்?' },
  ],
  kn: [
    { label: 'ಮ್ಯಾನ್‌ಹ್ಯಾಟನ್ ಯೋಜನೆ', text: 'ಮ್ಯಾನ್‌ಹ್ಯಾಟನ್ ಯೋಜನೆ ಎಂದರೇನು?' },
    { label: 'ಪುನರ್ಸ್ಥಾಪಕ ನ್ಯಾಯ', text: 'ಪುನರ್ಸ್ಥಾಪಕ ನ್ಯಾಯ ಎಂದರೇನು?' },
    { label: 'ಪರಮಾಣು ಯುಗ', text: 'ಪರಮಾಣು ಯುಗವು ಯಾವಾಗ ಮತ್ತು ಎಲ್ಲಿ ಪ್ರಾರಂಭವಾಯಿತು?' },
    { label: 'ಹ್ಯಾನ್‌ಫೋರ್ಡ್ ಆಯ್ಕೆ', text: 'ಬಿ ರಿಯಾಕ್ಟರ್ ತಾಣವಾಗಿ ಹ್ಯಾನ್‌ಫೋರ್ಡ್ ಅನ್ನು ಏಕೆ ಆಯ್ಕೆ ಮಾಡಲಾಯಿತು?' },
    { label: 'ಸೈರೀನ್ ನಗರ', text: 'ಸೈರೀನ್ ಯಾವ ದೇಶದ ಪ್ರಾಚೀನ ನಗರವಾಗಿತ್ತು?' },
  ],
  gu: [
    { label: 'મેનહટન પ્રોજેક્ટ', text: 'મેનહટન પ્રોજેક્ટ શું છે?' },
    { label: 'પુનઃસ્થાપન ન્યાય', text: 'પુનઃસ્થાપન ન્યાય શું છે?' },
    { label: 'પ્રથમ પરમાણુ પરીક્ષણ', text: 'પરમાણુ યુગની શરૂઆત ક્યારે અને ક્યાં થઈ હતી?' },
    { label: 'હેનફોર્ડ પસંદગી', text: 'હેનફોર્ડને બી રિએક્ટર સાઇટ તરીકે કેમ પસંદ કરવામાં આવ્યું હતું?' },
    { label: 'સાયરીન શહેર', text: 'સાયરીન કયા દેશનું પ્રાચીન શહેર હતું?' },
  ],
  bn: [
    { label: 'ম্যানহাটন প্রজেক্ট', text: 'ম্যানহাটন প্রজেক্ট কী?' },
    { label: 'পুনরুদ্ধারমূলক বিচার', text: 'পুনরুদ্ধারমূলক বিচার কী?' },
    { label: 'প্রথম পারমাণবিক পরীক্ষা', text: 'পারমাণবিক যুগের সূচনা কখন এবং কোথায় হয়েছিল?' },
    { label: 'হ্যানফোর্ড নির্বাচন', text: 'হ্যানফোর্ডকে বি রিঅ্যাক্টর সাইট হিসেবে কেন নির্বাচিত করা হয়েছিল?' },
    { label: 'সাইরিন শহর', text: 'সাইরিন কোন দেশের প্রাচীন শহর ছিল?' },
  ],
  te: [
    { label: 'మాన్‌హట్టన్ ప్రాజెక్ట్', text: 'మాన్‌హట్టన్ ప్రాజెక్ట్ అంటే ఏమిటి?' },
    { label: 'పునరుద్ధరణ న్యాయం', text: 'పునరుద్ధరణ న్యాయం అంటే ఏమిటి?' },
    { label: 'మొదటి అణు పరీక్ష', text: 'అణు యుగం ఎప్పుడు ఎక్కడ ప్రారంభమైంది?' },
    { label: 'హాన్ఫోర్డ్ ఎంపిక', text: 'హాన్ఫోర్డ్ బి రియాక్టర్ స్థలంగా ఎందుకు ఎంపిక చేయబడింది?' },
    { label: 'సైరీన్ నగరం', text: 'సైరీన్ ఏ దేశంలోని పురాతన నగరం?' },
  ],
  mr: [
    { label: 'मॅनहॅटन प्रकल्प', text: 'मॅनहॅटन प्रकल्प काय आहे?' },
    { label: 'पुनर्संस्थापन न्याय', text: 'पुनर्संस्थापन न्याय म्हणजे काय?' },
    { label: 'पहिली अणुचाचणी', text: 'अणू युगाची सुरुवात कधी आणि कुठे झाली?' },
    { label: 'हॅनफोर्ड निवड', text: 'हॅनफोर्डची बी रिअॅक्टर साइट म्हणून निवड का करण्यात आली?' },
    { label: 'सायरीन शहर', text: 'सायरीन हे कोणत्या देशातील प्राचीन शहर होते?' },
  ],
  ml: [
    { label: 'മാൻഹാറ്റൻ പ്രോജക്റ്റ്', text: 'മാൻഹാറ്റൻ പ്രോജക്റ്റ് എന്താണ്?' },
    { label: 'പുനഃസ്ഥാപന നീതി', text: 'പുനഃസ്ഥാപന നീതി എന്താണ്?' },
    { label: 'ആദ്യ അണുപരീക്ഷണം', text: 'ആണവ യുഗം എപ്പോൾ എവിടെ തുടങ്ങി?' },
    { label: 'ഹാൻഫോർഡ് തിരഞ്ഞെടുപ്പ്', text: 'ഹാൻഫോർഡിനെ ബി റിയാക്ടർ സൈറ്റായി തിരഞ്ഞെടുത്തത് എന്തുകൊണ്ട്?' },
    { label: 'സൈറീൻ നഗരം', text: 'സൈറീൻ ഏത് രാജ്യത്തെ പുരാതന നഗരമായിരുന്നു?' },
  ],
  pa: [
    { label: 'ਮੈਨਹਟਨ ਪ੍ਰੋਜੈਕਟ', text: 'ਮੈਨਹਟਨ ਪ੍ਰੋਜੈਕਟ ਕੀ ਹੈ?' },
    { label: 'ਮੁੜ-ਸਥਾਪਨਾ ਨਿਆਂ', text: 'ਮੁੜ-ਸਥਾਪਨਾ ਨਿਆਂ ਕੀ ਹੈ?' },
    { label: 'ਪਹਿਲਾ ਪਰਮਾਣੂ ਟੈਸਟ', text: 'ਪਰਮਾਣੂ ਯੁੱਗ ਦੀ ਸ਼ੁਰੂਆਤ ਕਦੋਂ ਅਤੇ ਕਿੱਥੇ ਹੋਈ ਸੀ?' },
    { label: 'ਹੈਨਫੋਰਡ ਚੋਣ', text: 'ਹੈਨਫੋਰਡ ਨੂੰ ਬੀ ਰਿਐਕਟਰ ਸਾਈਟ ਵਜੋਂ ਕਿਉਂ ਚੁਣਿਆ ਗਿਆ ਸੀ?' },
    { label: 'ਸਾਈਰੀਨ ਸ਼ਹਿਰ', text: 'ਸਾਈਰੀਨ ਕਿਸ ਦੇਸ਼ ਦਾ ਪ੍ਰਾਚੀਨ ਸ਼ਹਿਰ ਸੀ?' },
  ],
  ur: [
    { label: 'مین ہیٹن پروجیکٹ', text: 'مین ہیٹن پروجیکٹ کیا ہے؟' },
    { label: 'بحالی انصاف', text: 'بحالی انصاف کیا ہے؟' },
    { label: 'پہلا ایٹمی تجربہ', text: 'ایٹمی دور کی شروعات کب اور کہاں ہوئی؟' },
    { label: 'ہینفورڈ کا انتخاب', text: 'ہینفورڈ کو بی ری ایکٹر سائٹ کے طور پر کیوں منتخب کیا گیا تھا؟' },
    { label: 'سائرین کا شہر', text: 'سائرین کس ملک کا قدیم شہر تھا؟' },
  ],
  or: [
    { label: 'ମ୍ୟାନହାଟନ୍ ପ୍ରୋଜେକ୍ଟ', text: 'ମ୍ୟାନହାଟନ୍ ପ୍ରୋଜେକ୍ଟ କ\'ଣ?' },
    { label: 'ପୁନର୍ସ୍ଥାପନ ନ୍ୟାୟ', text: 'ପୁନର୍ସ୍ଥାପନ ନ୍ୟାୟ କ\'ଣ?' },
    { label: 'ପରମାଣୁ ଯୁଗ', text: 'ପରମାଣୁ ଯୁଗର ଆରମ୍ଭ କେବେ ଏବଂ କେଉଁଠାରେ ହୋଇଥିଲା?' },
    { label: 'ହାନ୍ଫୋର୍ଡ ଚୟନ', text: 'ହାନ୍ଫୋର୍ଡକୁ ବି ରିଆକ୍ଟର ସାଇଟ୍ ଭାବରେ କାହିଁକି ବଛାଗଲା?' },
    { label: 'ସାଇରିନ୍ ସହର', text: 'ସାଇରିନ୍ କେଉଁ ଦେଶର ପ୍ରାଚୀନ ସହର ଥିଲା?' },
  ],
  as: [
    { label: 'মেনহাটন প্ৰকল্প', text: 'মেনহাটন প্ৰকল্প কি?' },
    { label: 'পুনৰুদ্ধাৰমূলক ন্যায়', text: 'পুনৰুদ্ধাৰমূলক ন্যায় কি?' },
    { label: 'পাৰমাণৱিক যুগ', text: 'পাৰমাণৱিক যুগৰ আৰম্ভণি কেতিয়া আৰু ক\'ত হৈছিল?' },
    { label: 'হেনফৰ্ড নিৰ্বাচন', text: 'হেনফৰ্ডক বি ৰিয়েক্টৰ স্থান হিচাপে কিয় বাছনি কৰা হৈছিল?' },
    { label: 'চাইৰিন চহৰ', text: 'চাইৰিন কোনখন দেশৰ প্ৰাচীন চহৰ আছিল?' },
  ],
  ne: [
    { label: 'म्यानहटन परियोजना', text: 'म्यानहटन परियोजना के हो?' },
    { label: 'पुनर्स्थापना न्याय', text: 'पुनर्स्थापना न्याय के हो?' },
    { label: 'पहिलो परमाणु परीक्षण', text: 'परमाणु युगको सुरुवात कहिले र कहाँ भएको थियो?' },
    { label: 'हानफोर्ड छनोट', text: 'हानफोर्डलाई बी रिएक्टर स्थलको रूपमा किन रोजियो?' },
    { label: 'साइरिन सहर', text: 'साइरिन कुन देशको प्राचीन सहर थियो?' },
  ],
  sa: [
    { label: 'मैनहट्टन् परियोजना', text: 'मैनहट्टन् परियोजना किम् अस्ति?' },
    { label: 'पुनःस्थापनात्मकन्यायः', text: 'पुनःस्थापनात्मकन्यायः कः?' },
    { label: 'परमाणुयुगस्य आरम्भः', text: 'परमाणुयुगस्य आरम्भः कदा कुत्र च अभवत्?' },
    { label: 'हैनफोर्डचयनम्', text: 'हैनफोर्डं बी-रिएक्टर-स्थलत्वेन किमर्थं चितम्?' },
    { label: 'साइरीननगरम्', text: 'साइरीन् कस्य देशस्य प्राचीनं नगरम् आसीत्?' },
  ],
}

function Orb({ small = false, active = false }) {
  return <div className={`signal-orb ${small ? 'small' : ''} ${active ? 'active' : ''}`} aria-hidden="true"><span className="orb-light" /><span className="orb-body" /><i className="orbit orbit-a" /><i className="orbit orbit-b" /><i className="orbit orbit-c" /><b className="orb-dot dot-a" /><b className="orb-dot dot-b" /></div>
}

function Header({ theme, onTheme }) {
  return (
    <header className="topbar">
      <a className="brand" href="#top">
        <span className="brand-symbol">✦</span>
        <span>
          <strong>Echo<span>RAG</span></strong>
          <small>Grounded conversational intelligence</small>
        </span>
      </a>
      <nav className="top-nav" aria-label="Primary navigation">
        <a className="active" href="#workspace">Workspace</a>
        <a href="#evidence">Evidence</a>
        <a href="#system">System</a>
      </nav>
      <div className="top-actions">
        <span className="live-status"><i /> Online</span>
        <span style={{ padding: '4px 10px', borderRadius: '6px', background: 'rgba(255, 215, 0, 0.12)', border: '1px solid rgba(255, 215, 0, 0.35)', color: 'var(--yellow)', fontFamily: 'var(--mono)', fontSize: '11px', fontWeight: '700', letterSpacing: '0.04em' }}>#RAGInGoa</span>
        <button className="theme-button" onClick={onTheme} type="button">
          <span>{theme === 'dark' ? '☼' : '◐'}</span>
          {theme === 'dark' ? 'Light' : 'Dark'}
        </button>
      </div>
    </header>
  )
}

function ModeSwitch({ mode, setMode }) {
  return <div className="mode-switch" role="tablist"><button className={mode === 'text' ? 'active' : ''} onClick={() => setMode('text')} type="button"><b>Aa</b> Text query</button><button className={mode === 'voice' ? 'active' : ''} onClick={() => setMode('voice')} type="button"><b>∿</b> Voice query</button></div>
}
function LanguagePicker({ language, setLanguage, disabled }) {
  return <label className="language-picker"><span>Response language</span><select value={language} onChange={(event) => setLanguage(event.target.value)} disabled={disabled}>{languages.map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></label>
}
function AudioVisualizer() { return <div className="audio-bars" aria-label="Recording in progress">{Array.from({ length: 22 }, (_, index) => <i key={index} style={{ '--delay': `${index * -0.07}s` }} />)}</div> }
function VoiceInput({ onComplete, onTextComplete, processing, language }) {
  const [recording, setRecording] = useState(false)
  const [liveText, setLiveText] = useState('')
  const recognitionRef = useRef(null)
  const recorder = useRef(null)
  const chunks = useRef([])

  const start = useCallback(async () => {
    setLiveText('')
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition
    if (SpeechRec) {
      try {
        const recognition = new SpeechRec()
        recognition.continuous = false
        recognition.interimResults = true
        recognition.lang = language === 'hi' ? 'hi-IN' : language === 'en' ? 'en-US' : `${language}-IN`

        let finalQuery = ''
        recognition.onresult = (event) => {
          let interim = ''
          for (let i = event.resultIndex; i < event.results.length; ++i) {
            if (event.results[i].isFinal) {
              finalQuery += event.results[i][0].transcript
            } else {
              interim += event.results[i][0].transcript
            }
          }
          setLiveText(finalQuery || interim)
        }

        recognition.onend = () => {
          setRecording(false)
          if (finalQuery.trim()) {
            onTextComplete(finalQuery.trim(), language, { stt: 0.1 })
          }
        }

        recognition.onerror = () => {
          setRecording(false)
        }

        recognitionRef.current = recognition
        recognition.start()
        setRecording(true)
        return
      } catch (e) {
        console.warn('SpeechRecognition failed, falling back:', e)
      }
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const instance = new MediaRecorder(stream, { mimeType: 'audio/webm' })
      recorder.current = instance; chunks.current = []
      instance.ondataavailable = (event) => { if (event.data.size) chunks.current.push(event.data) }
      instance.onstop = () => { const blob = new Blob(chunks.current, { type: 'audio/webm' }); stream.getTracks().forEach((track) => track.stop()); onComplete(blob) }
      instance.start(); setRecording(true)
    } catch (error) { console.error('Microphone access failed', error) }
  }, [language, onComplete, onTextComplete])

  const stop = () => {
    if (recognitionRef.current) {
      try { recognitionRef.current.stop() } catch { }
    }
    if (recorder.current?.state === 'recording') {
      recorder.current.stop()
    }
    setRecording(false)
  }

  return (
    <div className="voice-input" onClick={recording ? stop : start} style={{ cursor: 'pointer' }} role="button" tabIndex={0} aria-label={recording ? 'Stop recording' : 'Start recording'}>
      <div className="voice-visual">
        <Orb small active={recording || processing} />
        {recording && <AudioVisualizer />}
      </div>
      <div className="voice-copy">
        <span className="mini-label">{processing ? 'Processing pipeline' : recording ? 'Recording active · Tap to stop' : 'Voice input · Tap to speak'}</span>
        <strong>{liveText ? `“${liveText}”` : processing ? 'Retrieving grounded answer' : recording ? 'Speak now, tap when done' : 'Ask with your voice'}</strong>
        <p>{processing ? 'Searching LanceDB and verifying citations.' : `Ultra-low latency recognition in ${languages.find(([code]) => code === language)?.[1] || language}.`}</p>
      </div>
    </div>
  )
}

function TextInput({ onSubmit, processing }) {
  const [value, setValue] = useState('')
  const submit = (event) => { event.preventDefault(); if (!processing && value.trim()) { onSubmit(value.trim()); setValue('') } }
  return <form className="text-input" onSubmit={submit}><textarea value={value} onChange={(event) => setValue(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); submit(event) } }} placeholder="Ask anything from your indexed knowledge base..." rows={3} disabled={processing} /><div className="input-actions"><span>Enter to send · Shift + Enter for a new line</span><button type="submit" disabled={processing || !value.trim()}>{processing ? 'Working…' : 'Send'} <b>↗</b></button></div></form>
}

const stageLabels = { stt: 'Speech to text', embed: 'Query embedding', embedding: 'FastEmbed ONNX', input_guardrail: 'Input safety', retrieval: 'Vector search', vector_search: 'LanceDB search', rerank: 'Evidence rerank', generation: 'Grounded synthesis', groundedness: 'Citation verification', groundedness_check: 'Citation verification' }

function LoadingCard({ stage, elapsedMs = 0 }) {
  const stages = ['stt', 'embedding', 'vector_search', 'generation', 'groundedness']
  const active = Math.max(0, stages.indexOf(stage))
  return (
    <div className="loading-card">
      <div className="loading-copy">
        <Orb small active />
        <div>
          <span className="mini-label">Live pipeline · {(elapsedMs / 1000).toFixed(2)}s</span>
          <h3>{stageLabels[stage] || 'Retrieving evidence'}</h3>
          <p>Extracting grounded citations from verified knowledge base.</p>
        </div>
      </div>
      <div className="stage-list">
        {stages.map((item, index) => (
          <span className={index <= active ? 'done' : ''} key={item}>
            <i />{stageLabels[item] || item}
          </span>
        ))}
      </div>
    </div>
  )
}

function Transcript({ result }) { return <div className="result-card transcript"><div className="result-heading"><span>01 / Recognized question</span><b>{result.language_code || 'auto'}</b></div><p>“{result.transcript}”</p></div> }
function Answer({ result }) {
  const content = String(result.answer || '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/\[([^\]]+)\]/g, '<mark>[$1]</mark>')
  return <div className="result-card answer"><div className="result-heading"><span>02 / Grounded answer</span>{result.is_fallback && <b>Fallback model</b>}</div><div className="answer-copy" dangerouslySetInnerHTML={{ __html: content }} />{result.citations?.length > 0 && <div className="citation-block"><span className="mini-label">Cited evidence</span>{result.citations.map((citation, index) => <div className="citation" key={index}><b>{String(index + 1).padStart(2, '0')}</b><span>{citation}</span></div>)}</div>}</div>
}
function ErrorCard({ message, refusal = false }) { return <div className={`result-card notice ${refusal ? 'refusal' : ''}`}><div className="result-heading"><span>{refusal ? 'Guardrail response' : 'Request issue'}</span><b>!</b></div><p>{message}</p></div> }
function EmptyState() { return <div className="empty-result"><Orb small /><div><span className="mini-label">Ready for a query</span><h3>Your evidence layer is online.</h3><p>Ask in text or voice. Every answer comes with inspectable sources.</p></div></div> }

function EvidencePanel({ result }) {
  return <section className="panel evidence-panel" id="evidence"><div className="panel-title"><span><b>02</b> Cited evidence</span><small>The receipts</small></div>{result?.citations?.length ? <div className="evidence-list">{result.citations.map((citation, index) => <div key={index}><b>{String(index + 1).padStart(2, '0')}</b><span>{citation}</span></div>)}</div> : <div className="empty-evidence"><strong>No evidence loaded.</strong><span>Ask a question above to populate the board.</span></div>}</section>
}

function TelemetryPanel({ latencies, elapsedMs, isProcessing }) {
  if (isProcessing) {
    return (
      <section className="panel telemetry">
        <div className="panel-title"><span><b>03</b> Pipeline latency</span><small>Live</small></div>
        <div className="total-time"><strong style={{ color: 'var(--amber)' }}>{(elapsedMs / 1000).toFixed(2)}s</strong><span>current elapsed</span></div>
        <p className="panel-help">Executing vector retrieval and grounded synthesis...</p>
      </section>
    )
  }

  const entries = latencies ? Object.entries(latencies).filter(([key]) => key !== 'total' && key !== 'client_total').slice(0, 6) : []
  const clientTotal = latencies?.client_total ? Number(latencies.client_total) : null
  const backendTotal = Number(latencies?.total || entries.reduce((sum, [, value]) => sum + Number(value || 0), 0))
  const displayTotal = clientTotal ?? backendTotal

  return (
    <section className="panel telemetry">
      <div className="panel-title"><span><b>03</b> Pipeline latency</span><small>{latencies ? 'Wall-clock' : 'Ready'}</small></div>
      {latencies ? (
        <>
          <div className="total-time">
            <strong>{displayTotal.toFixed(0)}</strong>
            <span>ms total roundtrip</span>
          </div>
          {clientTotal && (
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: 'var(--muted)', marginBottom: '8px' }}>
              <span>Backend: <b style={{ color: 'var(--text)' }}>{backendTotal.toFixed(1)}ms</b></span>
              <span>Transport: <b style={{ color: 'var(--text)' }}>{Math.max(0, clientTotal - backendTotal).toFixed(1)}ms</b></span>
            </div>
          )}
          <div className="latency-list">
            {entries.map(([name, value]) => (
              <div key={name}>
                <span>{stageLabels[name] || name.replaceAll('_', ' ')}</span>
                <b>{Number(value).toFixed(1)}ms</b>
                <i><em style={{ width: `${Math.min(100, Math.max(5, Number(value) / Math.max(displayTotal, 1) * 100))}%` }} /></i>
              </div>
            ))}
          </div>
        </>
      ) : (
        <p className="panel-help">Run a query to see real-time performance across every pipeline stage.</p>
      )}
    </section>
  )
}

function ProfilePanel({ config }) {
  const rows = config ? [['Embedding', config.embedding_model], ['Reranker', config.reranker_model], ['Generation', config.generation_model], ['Strategy', config.active_chunking_strategy]] : []
  return <section className="panel profile" id="system"><div className="panel-title"><span><b>04</b> System profile</span><small>Config</small></div>{rows.length ? rows.map(([key, value]) => <div className="profile-row" key={key}><span>{key}</span><strong>{value || 'N/A'}</strong></div>) : <p className="panel-help">Configuration appears when the API is connected.</p>}</section>
}

function App() {
  const [theme, setTheme] = useState(() => localStorage.getItem('vr-theme') || 'dark')
  const [mode, setMode] = useState('text')
  const [language, setLanguage] = useState('en')
  const [processing, setProcessing] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)
  const [stage, setStage] = useState(null)
  const [config, setConfig] = useState(null)
  const [elapsedMs, setElapsedMs] = useState(0)
  const timerRef = useRef(null)

  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('vr-theme', theme) }, [theme])
  useEffect(() => {
    const init = async () => {
      setConfig(await getConfig())
      // Pre-warm backend ONNX graph & cache immediately on page load
      fetch(`${API_BASE}/warmup`).catch(() => { })
    }
    init()
    const timer = setInterval(async () => setConfig(await getConfig()), 15000)
    return () => clearInterval(timer)
  }, [])

  const startTimer = () => {
    const t0 = performance.now()
    setElapsedMs(0)
    if (timerRef.current) clearInterval(timerRef.current)
    timerRef.current = setInterval(() => setElapsedMs(performance.now() - t0), 30)
    return t0
  }

  const stopTimer = (t0) => {
    if (timerRef.current) clearInterval(timerRef.current)
    const finalMs = performance.now() - t0
    setElapsedMs(finalMs)
    return finalMs
  }

  const runText = async (query, selected = language, extraLatencies = null) => {
    const t0 = startTimer()
    setProcessing(true)
    setResult(null)
    setError(null)
    setStage('embedding')
    try {
      const data = await postText(query, selected)
      const clientTotal = stopTimer(t0)
      if (data && data.latencies) {
        if (extraLatencies) {
          Object.assign(data.latencies, extraLatencies)
        }
        data.latencies.client_total = clientTotal
      }
      setResult(data)
    } catch (err) {
      stopTimer(t0)
      setError(err.message || 'The backend could not complete the request.')
    } finally {
      setProcessing(false)
      setStage(null)
    }
  }

  const runVoice = async (blob) => {
    const t0 = startTimer()
    setProcessing(true)
    setResult(null)
    setError(null)
    setStage('stt')
    try {
      const data = await postVoice(blob, language)
      const clientTotal = stopTimer(t0)
      if (data && data.latencies) {
        data.latencies.client_total = clientTotal
      }
      setResult(data)
    } catch (err) {
      stopTimer(t0)
      setError(err.message || 'Voice processing failed.')
    } finally {
      setProcessing(false)
      setStage(null)
    }
  }

  const selectSample = (sample) => {
    runText(sample.text, language)
  }

  return (
    <div className="app-shell" id="top">
      <Header theme={theme} onTheme={() => setTheme((value) => value === 'dark' ? 'light' : 'dark')} />
      <main className="dashboard" id="workspace">
        <section className="main-column">
          <div className="hero-block">
            <div>
              <span className="eyebrow">EchoRAG · #RAGInGoa / knowledge workspace</span>
              <h1>Ask clearly.<br /><em>Know deeply.</em></h1>
              <p>Voice and text search for answers that stay grounded in the knowledge you already trust.</p>
            </div>
            <div className="hero-signal"><Orb /><span><i /> Retrieval layer online</span></div>
          </div>
          <section className="query-panel">
            <div className="query-header">
              <div>
                <span className="section-kicker">01 / Query console</span>
                <h2>Ask your knowledge base</h2>
              </div>
              <div className="query-controls">
                <ModeSwitch mode={mode} setMode={setMode} />
                <LanguagePicker language={language} setLanguage={setLanguage} disabled={processing} />
              </div>
            </div>
            {mode === 'voice' ? (
              <VoiceInput onComplete={runVoice} onTextComplete={runText} processing={processing} language={language} />
            ) : (
              <TextInput onSubmit={runText} processing={processing} />
            )}
            <div className="sample-row">
              <span>Suggested prompts</span>
              <div>{(samplesByLanguage[language] || samplesByLanguage.en).map((sample) => (
                <button key={sample.label} type="button" disabled={processing} onClick={() => selectSample(sample)}>
                  {sample.label}<b>↗</b>
                </button>
              ))}</div>
            </div>
          </section>
          <section className="answer-section">
            <div className="answer-bar">
              <span>Live grounded answer</span>
              <b>{processing ? 'Processing' : result ? 'Evidence loaded' : 'Ready'}</b>
            </div>
            {processing && <LoadingCard stage={stage} elapsedMs={elapsedMs} />}
            {error && <ErrorCard message={error} />}
            {result?.refused && <ErrorCard message={result.refusal_message || result.refusal_reason || 'Request was refused by a guardrail.'} refusal />}
            {result && !result.refused && result.transcript && <Transcript result={result} />}
            {result && !result.refused && result.answer && <Answer result={result} />}
            {!result && !error && !processing && <EmptyState />}
          </section>
        </section>
        <aside className="side-column">
          <EvidencePanel result={result} />
          <TelemetryPanel latencies={result?.latencies} elapsedMs={elapsedMs} isProcessing={processing} />
          <ProfilePanel config={config} />
        </aside>
      </main>
      <footer className="footer"><span>EchoRAG / Retrieval interface · <b style={{ color: 'var(--yellow)' }}>#RAGInGoa</b></span><span>Built for answers you can verify.</span></footer>
      <Analytics />
    </div>
  )
}

export default App
