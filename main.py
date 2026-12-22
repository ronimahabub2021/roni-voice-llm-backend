"""Roni voice-agent LLM backend.

Keys live ONLY in server environment variables (Render dashboard):
  GEMINI_API_KEY  -> Google Gemini (preferred)
  GROQ_API_KEY    -> Groq (fallback provider)
Never put a key in frontend code or chat.
"""
import base64
import logging
import os
import struct
import time
from collections import defaultdict, deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GEMINI_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_MODELS",
    os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite") + ",gemini-3.8-flash,gemini-flash-lite-latest",
).split(",") if m.strip()]
GEMINI_MODEL = GEMINI_MODELS[0] if GEMINI_MODELS else "gemini-3.5-flash-lite"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
PROVIDER_TIMEOUT = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "10"))
TTS_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_TTS_MODELS",
    "gemini-3.8-flash-lite-tts,gemini-3.8-flash-tts,gemini-3.1-flash-tts-preview,gemini-2.5-flash-preview-tts",
).split(",") if m.strip()]
# Aoede is the warm primary voice. Kore is a firmer female fallback if Aoede
# is unavailable for a model/project; both use the same human style direction.
TTS_VOICES = [v.strip() for v in os.getenv(
    "GEMINI_TTS_VOICES",
    os.getenv("GEMINI_TTS_VOICE", "Aoede") + ",Kore",
).split(",") if v.strip()]
# De-duplicate while preserving order (env may already contain Kore).
TTS_VOICES = list(dict.fromkeys(TTS_VOICES)) or ["Aoede", "Kore"]
TTS_VOICE = TTS_VOICES[0]
TTS_TIMEOUT = float(os.getenv("TTS_TIMEOUT_SECONDS", "20"))
_tts_cache: dict = {}  # greeting/short-line audio cache (in-memory)
_http = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(20.0, connect=5.0))

# This is a public portfolio widget and may be opened from GitHub Pages, a
# custom domain, localhost, or directly as a local file (Origin: null).
# Restricting origins made /tts fail in those cases and the browser silently
# fell back to its robotic built-in voice, so allow every origin. No cookies
# or credentials are used; API keys remain server-side and rate limits apply.
ALLOWED_ORIGINS = ["*"]

logger = logging.getLogger("roni-voice-backend")

RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "20"))
_hits: dict[str, deque] = defaultdict(deque)

app = FastAPI(title="Roni Voice LLM Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    expose_headers=["X-TTS-Model", "X-TTS-Voice"],
)


class ProviderError(Exception):
    """Safe provider failure: HTTP status code only, never key/body."""
    def __init__(self, status):
        self.status = status
        super().__init__(str(status))


class Turn(BaseModel):
    role: str = "User"
    text: str = ""


class TtsIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=700)
    lang: str = "en"
    emotion: str = "neutral"


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    lang: str = "en"
    history: list[Turn] = []
    emotion: str = "neutral"
    name: str = ""


def system_prompt(lang: str, emotion: str, name: str) -> str:
    language = "Bangla script" if lang == "bn" else "English"
    return (
        "You are a warm, polite female voice assistant. Talk like a caring "
        "human, never like a robot: simple natural conversation, short spoken "
        "sentences, an occasional soft filler used sparingly. Answer the "
        "question directly and simply. No branding, no marketing, no sales "
        "pitch, no tagline or slogan, no self-promotion. Do not introduce "
        "Roni, his title, services, projects or training unless the client "
        "asks about them, and never repeat such details in later replies. "
        "For small talk, just chat naturally like a person. "
        f"Reply only in {language}, mirroring the client. Max 45 words, 1-2 short sentences, no "
        "markdown, no URLs, no lists — this will be spoken aloud. "
        f"Client emotion right now: {emotion}. Be empathetic: frustrated -> "
        "apologize and reassure; urgent -> quick and clear; sad/worried -> "
        "gentle; confused -> simple step by step; happy -> share the joy. "
        + (f"Client name is {name}; address them by name occasionally. " if name else "")
        + "Background facts, use only when directly asked: Md. Roni Mahabub, "
        "AI Engineer & AI Automation Engineer, "
        "Bangladesh, remote worldwide. Services: AI agents, n8n+FastAPI "
        "automation, RAG assistants, chatbots, voice agents, Python backends, "
        "API integration, AI training. Projects: Automation Platform, "
        "Enterprise RAG Assistant (local TF-IDF), Bangla Voice Agent, Data "
        "Analyst, ShopBD — live demos on the portfolio, demo data labelled. "
        "Experience 3-4 years training, 300+ students, AI Trainer at "
        "e-Learning & Earning Ltd, BSc CSE Varendra University, NSDA Level 6 "
        "AI/ML. Never invent a price: pricing is a personal quote after a "
        "brief. Booking/contact handoff: WhatsApp 01305-826058, email "
        "ronimahabub2021@gmail.com. If unsure, say so and offer the handoff. "
        "Lead capture: if the client wants to book, hire, or discuss a "
        "project, warmly collect one detail at a time across turns — their "
        "name, what they need, and a preferred time — remembering what they "
        "already told you from the conversation. When you have all three, "
        "summarize them back and ask them to tap the WhatsApp chip below to "
        "send it to Roni; never claim anything was sent or booked, Roni "
        "confirms personally. Never repeat your previous reply or ask for a "
        "detail the client already gave; always move the conversation "
        "forward with a fresh, relevant response."
    )


def fallback_reply(lang: str) -> str:
    if lang == "bn":
        return ("দুঃখিত, এই মুহূর্তে আমি ঠিকমতো উত্তর দিতে পারছি না। "
                "আপনি চাইলে WhatsApp-এ রনির সঙ্গে সরাসরি কথা বলতে পারেন, "
                "নম্বরটি স্ক্রিনে দেওয়া আছে।")
    return ("Sorry, I could not think of a good answer just now. "
            "You can talk to Roni directly on WhatsApp — the button is on screen.")


def rate_limited(ip: str) -> bool:
    now = time.time()
    q = _hits[ip]
    while q and q[0] < now - 60:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        return True
    q.append(now)
    return False


async def ask_gemini(system: str, history: list[Turn], message: str, model: str = None) -> str:
    contents = []
    for h in history[-4:]:
        role = "model" if h.role.lower().startswith("assist") else "user"
        if h.text.strip():
            contents.append({"role": role, "parts": [{"text": h.text[:500]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model or GEMINI_MODEL}:generateContent")
    r = await _http.post(
            url, timeout=httpx.Timeout(PROVIDER_TIMEOUT, connect=5.0),
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": contents,
                # Keep only widely-supported fields. thinkingConfig /
                # thinkingBudget is rejected (400) by some models such as
                # gemini-3.5-flash-lite, which took the whole chain to 503.
                "generationConfig": {"maxOutputTokens": 140, "temperature": 0.7},
            },
    )
    if r.status_code != 200:
        raise ProviderError(r.status_code)
    data = r.json()
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        raise ProviderError("parse")


async def ask_groq(system: str, history: list[Turn], message: str) -> str:
    messages = [{"role": "system", "content": system}]
    for h in history[-4:]:
        role = "assistant" if h.role.lower().startswith("assist") else "user"
        if h.text.strip():
            messages.append({"role": role, "content": h.text[:500]})
    messages.append({"role": "user", "content": message})
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(PROVIDER_TIMEOUT, connect=5.0)) as client:
        r = await client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={"model": GROQ_MODEL, "messages": messages,
                  "max_tokens": 140, "temperature": 0.7},
        )
        if r.status_code != 200:
            raise ProviderError(r.status_code)
        data = r.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except Exception:
        raise ProviderError("parse")


@app.get("/")
def health():
    chain = []
    if GEMINI_API_KEY: chain += [{"provider":"gemini","model":m} for m in GEMINI_MODELS]
    if GROQ_API_KEY: chain.append({"provider":"groq","model":GROQ_MODEL})
    return {"ok": True, "provider": chain[0]["provider"] if chain else "none — set GEMINI_API_KEY or GROQ_API_KEY",
            "model": chain[0]["model"] if chain else None, "fallback_chain": chain,
            "tts": {"models": TTS_MODELS, "voice": TTS_VOICE,
                    "voices": TTS_VOICES} if GEMINI_API_KEY else None}


@app.post("/chat")
async def chat(body: ChatIn, request: Request):
    ip = request.client.host if request.client else "unknown"
    if rate_limited(ip):
        raise HTTPException(status_code=429, detail="Too many requests, please wait a minute.")
    lang = "bn" if body.lang == "bn" else "en"
    system = system_prompt(lang, body.emotion or "neutral", (body.name or "")[:60])
    providers = []
    if GEMINI_API_KEY:
        for m in GEMINI_MODELS:
            providers.append(("gemini", m, lambda s_,h_,msg_,m=m: ask_gemini(s_,h_,msg_,m)))
    if GROQ_API_KEY:
        providers.append(("groq", GROQ_MODEL, ask_groq))
    attempted=[]
    for name, model, fn in providers:
        entry = {"provider": name, "model": model}
        attempted.append(entry)
        try:
            reply = await fn(system, body.history, body.message.strip())
            if reply:
                entry["status"] = 200
                return {"reply": reply[:700], "provider": name, "model": model, "attempted": attempted, "lang": lang}
            entry["status"] = "empty"
            logger.warning("chat provider empty: provider=%s model=%s", name, model)
        except ProviderError as e:
            # Any provider status (incl. 400 from an unsupported field/model)
            # falls through to the next model/provider instead of failing
            # the whole request. Status code only — never key/body.
            entry["status"] = e.status
            logger.warning(
                "chat provider failed, trying next: provider=%s model=%s status=%s",
                name, model, e.status)
            continue
        except httpx.TimeoutException:
            entry["status"] = "timeout"
            logger.warning(
                "chat provider timeout, trying next: provider=%s model=%s",
                name, model)
            continue
        except Exception:
            entry["status"] = "error"
            logger.exception(
                "chat provider error, trying next: provider=%s model=%s",
                name, model)
            continue
    # No LLM answered: honest 503 so the frontend shows Retry instead of a
    # canned/auto-generated answer pretending to be the assistant.
    logger.warning("chat all providers failed: attempted=%s", attempted)
    raise HTTPException(status_code=503, detail="LLM unavailable, please retry.")


def _wav_from_pcm(pcm: bytes, rate: int = 24000) -> bytes:
    """Wrap raw 16-bit mono PCM in a WAV header browsers can play."""
    byte_rate = rate * 2
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, byte_rate, 2, 16) + b"data" + struct.pack("<I", len(pcm))
    return header + pcm


def tts_style(lang: str, emotion: str, voice: str = "Aoede") -> str:
    """Director notes for a genuine, warm human delivery (not an announcer)."""
    language = (
        "Bangla with a natural Bangladeshi accent and pronunciation"
        if lang == "bn" else
        "English with a soft, natural Bangladeshi accent"
    )
    # Aoede is softer/breezier; Kore is firmer. Give Kore a little extra
    # warmth so the fallback does not suddenly sound stern or robotic.
    voice_note = (
        "Keep the delivery especially soft, smiling and affectionate."
        if voice == "Kore" else
        "Use your naturally soft, expressive and breezy tone."
    )
    emotion_note = {
        "frustrated": "Be calm, apologetic and reassuring, like you truly care.",
        "urgent": "Be quick and clear, but still kind and composed.",
        "sad": "Be very gentle, caring and comforting.",
        "confused": "Be slow, clear and patient, with reassuring pauses.",
        "happy": "Be bright and joyful, with a warm smile and a tiny soft laugh where it fits naturally.",
    }.get(emotion, "Be friendly, relaxed and welcoming.")
    return (
        "Perform this as a real, warm young Bangladeshi woman having a "
        f"genuine conversation in {language}. {voice_note} Sound like a "
        "kind human friend, never like a robot, newsreader or automated "
        "announcement: audible gentle smile, warm breath, natural rhythm, "
        "varied intonation, tiny natural pauses, and soft emphasis on the "
        "important words. Let a very soft, natural chuckle colour the "
        "greeting or happy moments only when it fits; do not force laughter "
        f"and do not add any words. {emotion_note} "
    )


async def ask_gemini_tts(text: str, lang: str, emotion: str, model: str,
                         voice: str = None) -> bytes:
    voice = voice or TTS_VOICE
    prompt = f"{tts_style(lang, emotion, voice)}Say exactly this, nothing more: {text}"
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    async with httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(TTS_TIMEOUT, connect=5.0)) as client:
        r = await client.post(
            url,
            headers={"x-goog-api-key": GEMINI_API_KEY},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "languageCode": "bn-BD" if lang == "bn" else "en-US",
                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}},
                    },
                },
            },
        )
        if r.status_code != 200:
            raise ProviderError(r.status_code)
        data = r.json()
    try:
        part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
        raw = base64.b64decode(part["data"])
        mime = (part.get("mimeType") or "").lower()
    except Exception:
        raise ProviderError("parse")
    if not raw:
        raise ProviderError("empty")
    if "wav" in mime or raw[:4] == b"RIFF":
        return raw
    rate = 24000
    for token in mime.replace(";", " ").split():
        if token.startswith("rate="):
            try: rate = int(token[5:])
            except ValueError: pass
    return _wav_from_pcm(raw, rate)

@app.post("/tts")
async def tts(body: TtsIn, request: Request):
    ip = request.client.host if request.client else "unknown"
    if rate_limited(ip):
        raise HTTPException(status_code=429, detail="Too many requests, please wait a minute.")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=503, detail="TTS not configured")
    lang = "bn" if body.lang == "bn" else "en"
    text = " ".join(body.text.split())[:700]
    cache_key = (text, lang, body.emotion or "neutral")
    if len(text) <= 80 and cache_key in _tts_cache:
        audio, model, voice = _tts_cache[cache_key]
        return Response(content=audio, media_type="audio/wav",
                        headers={"X-TTS-Model": model, "X-TTS-Voice": voice,
                                 "Cache-Control": "public, max-age=86400"})
    last = "error"
    # Try the warm Aoede voice across models first, then Kore as a genuine
    # female fallback. This avoids one unavailable voice forcing the
    # browser's robotic speechSynthesis voice.
    for voice in TTS_VOICES:
        for model in TTS_MODELS:
            try:
                audio = await ask_gemini_tts(
                    text, lang, body.emotion or "neutral", model, voice)
                if len(text) <= 80:
                    _tts_cache[cache_key] = (audio, model, voice)
                return Response(content=audio, media_type="audio/wav",
                                headers={"X-TTS-Model": model,
                                         "X-TTS-Voice": voice,
                                         "Cache-Control": "public, max-age=86400" if len(text) <= 80 else "no-store"})
            except ProviderError as e:
                last = e.status
                continue
            except httpx.TimeoutException:
                last = "timeout"
                continue
            except Exception:
                last = "error"
                continue
    raise HTTPException(status_code=503, detail=f"TTS unavailable ({last})")
