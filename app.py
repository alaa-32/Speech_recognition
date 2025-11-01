import os
import io
import json
import time
import wave
import string
import numpy as np
import streamlit as st
import speech_recognition as sr
from pydub import AudioSegment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.stem import WordNetLemmatizer

# ---------- NLTK lazy setup ----------
def _ensure_nltk():
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")
    try:
        nltk.data.find("corpora/omw-1.4")
    except LookupError:
        nltk.download("omw-1.4")
    return nltk

nltk = _ensure_nltk()

# ---------- App config ----------
st.set_page_config(page_title="Improved Speech Recognition App", page_icon="🎙️", layout="centered")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    .stChatMessage { font-size: 1rem; line-height: 1.5; }
    .pill { display:inline-block; padding:6px 10px; border-radius:999px; border:1px solid #ddd; margin-right:6px; cursor:pointer; }
    .pill:hover { background:#f5f5f5; }
    .small-note { color:#777; font-size:0.9rem; }
    .warning-box { background:#fff7e6; padding:10px 12px; border-radius:8px; border:1px solid #ffd591;}
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Sidebar: settings ----------
st.sidebar.title("⚙️ Settings")

API_CHOICES = ["Google (free, online)"]
api_choice = st.sidebar.selectbox("Speech API", API_CHOICES, index=0)

speech_lang = st.sidebar.selectbox(
    "Language",
    ["en-US", "fr-FR", "ar-AR", "zh-CN", "de-DE", "es-ES"],
    index=0,
)

similarity_threshold = st.sidebar.slider("Answer confidence threshold", 0.0, 0.9, 0.2, 0.05)
st.sidebar.markdown("---")
if st.sidebar.button("🧹 Clear conversation"):
    st.session_state.clear()

# ---------- Helpers ----------
lemmatizer = WordNetLemmatizer()
punct_map = str.maketrans("", "", string.punctuation)
recognizer = sr.Recognizer()

def normalize_text(text: str) -> str:
    tokens = nltk.word_tokenize(text.lower().translate(punct_map))
    lemmas = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(lemmas)

def ensure_wav(audio_bytes: bytes, sample_width=2, channels=1, frame_rate=16000) -> bytes:
    """Convert any supported format (mp3/m4a/webm/wav) to 16k mono WAV."""
    audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
    audio = audio.set_frame_rate(frame_rate).set_channels(channels).set_sample_width(sample_width)
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    return buf.getvalue()

def _lang_to_short(lang: str) -> str:
    """Map BCP-47 to simple hints for local models."""
    low = lang.lower()
    if low.startswith("en"): return "en"
    if low.startswith("fr"): return "fr"
    if low.startswith("ar"): return "ar"
    if low.startswith("zh"): return "zh"
    if low.startswith("de"): return "de"
    if low.startswith("es"): return "es"
    return "en"

# ---------- Chatbot (same as before) ----------
def load_corpus(file_path="chat_corpus.txt"):
    if not os.path.exists(file_path):
        raw = (
            "Hello! I am a friendly chatbot. "
            "Ask me about deep learning, speech recognition, or Streamlit. "
            "Overfitting happens when models memorize noise; fix it with regularization or more data. "
            "Speech recognition turns voice into text using acoustic and language models. "
            "Streamlit helps you build data apps quickly."
        )
    else:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    sents = nltk.sent_tokenize(raw)
    return [s.strip() for s in sents if s.strip()]

class SimpleChatbot:
    def __init__(self, sents):
        self.original = sents
        self.norm = [normalize_text(s) for s in sents]
        self.vectorizer = TfidfVectorizer()
        self.X = self.vectorizer.fit_transform(self.norm)

    def respond(self, user_text: str, threshold: float = 0.2) -> str:
        if not user_text or not user_text.strip():
            return "Please say or type something 🙂"
        q = normalize_text(user_text)
        q_vec = self.vectorizer.transform([q])
        sims = cosine_similarity(q_vec, self.X).flatten()
        best_idx = int(np.argmax(sims))
        best = sims[best_idx]
        if best < threshold:
            return "I'm not sure yet 🤔 Could you rephrase or ask differently?"
        return self.original[best_idx]

@st.cache_resource
def get_bot():
    return SimpleChatbot(load_corpus("chat_corpus.txt"))

bot = get_bot()

# ---------- Transcription backends ----------
def transcribe_google(wav_bytes: bytes, language: str) -> str:
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio, language=language)
    except sr.UnknownValueError:
        raise RuntimeError("Google: I couldn't understand the audio (silence/noise/unclear speech).")
    except sr.RequestError as e:
        raise RuntimeError(f"Google: API/network error ({e}). Check internet or try again later.")

def transcribe_whisper(wav_bytes: bytes, language: str) -> str:
    try:
        from faster_whisper import WhisperModel
    except Exception as e:
        raise RuntimeError("Whisper backend not installed. Run: pip install faster-whisper") from e

    # Model selection — base is a good default on CPU
    model_name = os.environ.get("WHISPER_MODEL", "base")
    try:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
    except Exception as e:
        raise RuntimeError(f"Whisper: failed to load model '{model_name}'. Set WHISPER_MODEL or install CTranslate2.") from e

    lang_short = _lang_to_short(language)
    # faster-whisper expects raw audio or file path; we pass bytes via temp file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp.flush()
        path = tmp.name

    try:
        segments, info = model.transcribe(path, language=lang_short)
        text = " ".join([seg.text for seg in segments]).strip()
        return text
    except Exception as e:
        raise RuntimeError(f"Whisper: transcription failed ({e}).") from e
    finally:
        try:
            os.remove(path)
        except Exception:
            pass

def transcribe_vosk(wav_bytes: bytes, language: str) -> str:
    try:
        from vosk import Model, KaldiRecognizer
    except Exception as e:
        raise RuntimeError("Vosk backend not installed. Run: pip install vosk") from e

    # Expect a local model folder; you can set VOSK_MODEL or place under ./models/vosk-<lang>
    lang_short = _lang_to_short(language)
    model_dir = os.environ.get("VOSK_MODEL", f"models/vosk-{lang_short}")
    if not os.path.isdir(model_dir):
        raise RuntimeError(
            f"Vosk model not found at '{model_dir}'. "
            "Download a model from https://alphacephei.com/vosk/models and set VOSK_MODEL env var "
            "or create models/vosk-<lang>."
        )

    try:
        model = Model(model_dir)
        rec = KaldiRecognizer(model, 16000)
        # feed PCM chunks to Vosk
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getframerate() != 16000 or wf.getnchannels() != 1:
                raise RuntimeError("Vosk expects 16kHz mono WAV. (Internal converter should have ensured this.)")
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    part = json.loads(rec.Result())
                    if "text" in part:
                        results.append(part["text"])
            final = json.loads(rec.FinalResult()).get("text", "")
            if final:
                results.append(final)
            return " ".join([r for r in results if r]).strip()
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(f"Vosk: transcription failed ({e}).") from e

def transcribe_audio(wav_bytes: bytes, api_name: str, language: str) -> str:
    """
    Unified transcribe with strong, user-friendly error messages.
    """
    try:
        if api_name.startswith("Google"):
            return transcribe_google(wav_bytes, language)
        elif api_name.startswith("Whisper"):
            return transcribe_whisper(wav_bytes, language)
        elif api_name.startswith("Vosk"):
            return transcribe_vosk(wav_bytes, language)
        else:
            raise RuntimeError("Unknown API selected.")
    except RuntimeError as e:
        # Bubble up meaningful message
        raise
    except Exception as e:
        raise RuntimeError(f"Unexpected error: {e}")

# ---------- Session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hi! 👋 Choose an input method below to start."}]
if "transcript" not in st.session_state:
    st.session_state.transcript = ""  # cumulative transcript (for save)
if "segments" not in st.session_state:
    st.session_state.segments = []  # list of WAV bytes for Pause/Resume

# ---------- Header ----------
st.title("🎙️ Improved Speech Recognition App")
st.caption("Select API and language, upload or record audio, pause/resume via segments, and save your transcript.")

# ---------- Tabs ----------
tab_text, tab_upload, tab_record = st.tabs(["💬 Text chat", "📤 Voice (upload)", "🎙️ Voice (record: Pause/Resume)"])

# ---------- Show conversation ----------
for m in st.session_state.messages[-60:]:
    with st.chat_message(m["role"]):
        st.write(m["content"])

# ---------- Text tab (for chatbot completeness) ----------
with tab_text:
    user_text = st.chat_input("Type your message and press Enter…")
    if user_text:
        st.session_state.messages.append({"role": "user", "content": user_text})
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                reply = bot.respond(user_text, threshold=similarity_threshold)
                time.sleep(0.1)
                st.write(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})

# ---------- Upload tab ----------
with tab_upload:
    st.write("Upload an audio file (.wav/.mp3/.m4a/.webm). It will be normalized and transcribed.")
    af = st.file_uploader("Choose file", type=["wav", "mp3", "m4a", "webm"], accept_multiple_files=False, key="uploader")
    if af and st.button(f"Transcribe with {api_choice}", use_container_width=True):
        try:
            raw = af.read()
            wav = ensure_wav(raw)
            text = transcribe_audio(wav, api_choice, speech_lang)
            if not text:
                st.warning("No speech detected. Try speaking louder/closer or choose a different API/language.")
            else:
                st.success("Transcription complete.")
                st.write(f"**Transcript:** {text}")
                st.session_state.transcript += ((" " if st.session_state.transcript else "") + text).strip()
                # Chatbot reply (optional, keeps parity with previous checkpoint)
                reply = bot.respond(text, threshold=similarity_threshold)
                st.session_state.messages.append({"role": "user", "content": f"(voice upload) {text}"})
                st.session_state.messages.append({"role": "assistant", "content": reply})
        except RuntimeError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Unhandled error: {e}")

# ---------- Record tab (Pause/Resume via segments) ----------
with tab_record:
    st.write("Record short segments. Use **Save Segment (Pause)** to pause, then record another and **Save Segment** again. Finally, **Transcribe All Segments**.")
    try:
        from st_audiorec import st_audiorec  # optional; pip install streamlit-audiorec
        wav_raw = st_audiorec()  # returns wav bytes or None

        cols = st.columns(3)
        if cols[0].button("Save Segment (Pause)"):
            if wav_raw is None:
                st.warning("No audio captured yet. Click START to record a segment, then STOP.")
            else:
                segment_wav = ensure_wav(wav_raw if isinstance(wav_raw, (bytes, bytearray)) else bytes(wav_raw))
                st.session_state.segments.append(segment_wav)
                st.success(f"Saved segment #{len(st.session_state.segments)}")
        if cols[1].button("Clear Segments"):
            st.session_state.segments = []
            st.info("Cleared all segments.")
        if cols[2].button(f"Transcribe All Segments with {api_choice}"):
            if not st.session_state.segments:
                st.warning("No segments to transcribe. Record and Save Segment first.")
            else:
                try:
                    # concatenate all saved segments
                    merged = None
                    for i, seg in enumerate(st.session_state.segments):
                        a = AudioSegment.from_file(io.BytesIO(seg), format="wav")
                        merged = a if merged is None else (merged + a)
                    buf = io.BytesIO()
                    merged.export(buf, format="wav")
                    wav_all = buf.getvalue()
                    text = transcribe_audio(wav_all, api_choice, speech_lang)
                    if not text:
                        st.warning("No speech recognized in the merged audio.")
                    else:
                        st.success("Transcription complete.")
                        st.write(f"**Transcript:** {text}")
                        st.session_state.transcript += ((" " if st.session_state.transcript else "") + text).strip()
                        # Optional chatbot reply
                        reply = bot.respond(text, threshold=similarity_threshold)
                        st.session_state.messages.append({"role": "user", "content": f"(voice recorded) {text}"})
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                except RuntimeError as e:
                    st.error(str(e))
                except Exception as e:
                    st.error(f"Unhandled error: {e}")

    except Exception as e:
        st.info("Microphone recorder unavailable. To enable it: `pip install streamlit-audiorec`, then restart the app.")
        st.caption(f"Details: {e}")

# ---------- Save transcript ----------
st.markdown("---")
if st.session_state.transcript:
    st.subheader("💾 Save Your Transcript")
    fname = st.text_input("Filename", value="transcript.txt")
    st.download_button(
        "Download transcript",
        data=st.session_state.transcript,
        file_name=fname or "transcript.txt",
        mime="text/plain",
        use_container_width=True
    )
else:
    st.caption("No transcript yet. Transcribe something to enable download.")
