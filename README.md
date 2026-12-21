# Roni Voice Agent — Gemini / Groq LLM Backend

Voice agent-er LLM ekhon real model diye cholbe. **API key kokhonoi website-er
code-e ba chat-e diba na** — key shudhu Render-er Environment Variables-e thakbe.

## Step 1: Free API key nao (jekono ekta, ba duitai)

**Gemini (recommended):**
1. https://aistudio.google.com/apikey te jao, Google account diye login
2. "Create API key" → key copy koro (kothao chat-e paste koro na)

**Groq (backup):**
1. https://console.groq.com/keys te jao, login
2. "Create API Key" → copy koro

## Step 2: Render-e deploy (free)

1. Ei folder-ta GitHub-e ekta notun repo hishebe push koro
   (repo name: `roni-voice-llm-backend`)
2. https://render.com → New → Web Service → repo select koro
3. Render `render.yaml` pore nijei setup nibe (Free plan)
4. Environment tab-e giye add koro:
   - `GEMINI_API_KEY` = tomar Gemini key
   - `GROQ_API_KEY` = tomar Groq key (optional backup)
5. Deploy sesh hole URL paba, jemon:
   `https://roni-voice-llm-backend.onrender.com`
6. Browser-e URL khulle `{"ok":true,"provider":"gemini"}` dekhabe

> Free tier-e prothom request-e ~50 second ghum theke uthte pare. Voice agent
> tokhon fallback answer dibe, porer theke fast hobe.

## Step 3: Portfolio-te connect koro

Portfolio `index.html`-e `voice-agent.js` script-er **age** ei line bosao
(URL-ta tomar Render URL diye bodle nio):

```html
<script>window.VA_LLM_ENDPOINT = 'https://roni-voice-llm-backend.onrender.com/chat';</script>
```

Endpoint set na thakle voice agent ager free Pollinations + rule brain diyei
cholbe — kichu bhangbe na.

## API

`POST /chat`
```json
{"message":"Roni ki service den?","lang":"bn","history":[],"emotion":"neutral","name":""}
```
Response: `{"reply":"...","provider":"gemini","lang":"bn"}`

Rate limit: minute-e 20 request/IP. CORS: shudhu portfolio domain.
