---
title: Neural Android
emoji: 🤖
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: true
license: agpl-3.0
---

# 🤖 Neural Android

### A conversational 3D android with real-time face tracking, multilingual lip-sync, AI image generation, and long-term semantic memory.

> **Three.js (WebGL + GLSL) · FastAPI · Cascading LLMs · edge-tts · face-api.js · TensorFlow.js · SSE**

[![Live Demo](https://img.shields.io/badge/🤗-Live%20Demo-FFD21E)](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](https://www.gnu.org/licenses/agpl-3.0)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)]()
[![Three.js](https://img.shields.io/badge/Three.js-0.154-000000?logo=threedotjs&logoColor=white)]()

🔗 **Live demo:** [huggingface.co/spaces/DOM-CREATOR/androide-neural-v4](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)

---

## 🎯 Overview

A full-stack application that renders a **humanoid android in 3D, in real time**, capable of:

- 👁️ **Tracking the user's face via webcam** and following it with its eyes and head (face-api.js)
- 🗣️ **Speaking with real lip-sync** (viseme-based) across 4 languages, including a logographic language (Chinese)
- 🧠 **Conversing via LLM** with token-by-token streamed responses (Server-Sent Events)
- 🎨 **Generating and editing images** from natural-language prompts
- 💾 **Building long-term semantic memory** (recalls conversations by meaning, not keyword)
- 🎭 **Expressing 6 facial emotions** reactive to the response content
- 🌍 **Operating in 4 languages** (pt-BR · en-US · es-ES · zh-CN) with distinct neural voices

---

## 🏗️ Architecture

```
┌───────────────────────────── FRONTEND (Browser) ─────────────────────────────┐
│  Three.js (WebGL) ──► 3D render + GLSL shaders (fresnel / scanline / noise)   │
│  face-api.js ───────► Face detection (TinyFaceDetector) ──► gaze tracking     │
│  TensorFlow.js ─────► Embeddings (Universal Sentence Encoder) ──► kNN memory  │
│  Web Speech API ────► Voice input (live conversation mode)                    │
│  Dexie (IndexedDB) ─► Local memory persistence                                │
│  fetch/ReadableStream ► SSE consumption (token-by-token streaming)            │
└───────────────────────────────────────┬──────────────────────────────────────┘
                                         │ REST + SSE
┌──────────────────────────────── BACKEND (FastAPI) ────────────────────────────┐
│  LLM cascade: Groq → OpenRouter → HF Router (automatic failover)              │
│  Circuit breaker + model quarantine + retry with exponential backoff          │
│  edge-tts ─────────► In-memory voice synthesis (BytesIO, zero disk I/O)       │
│  Pollinations.ai ──► Image generation (FLUX, no API key)                      │
│  RSS + DuckDuckGo ─► Hybrid web search with TTL cache + circuit breaker       │
│  Rate limiting ────► Sliding window per IP                                    │
└───────────────────────────────────────────────────────────────────────────────┘
```

---

## ⚙️ Engineering highlights — Backend

- **Resilient multi-provider LLM cascade**: automatic failover across Groq → OpenRouter → Hugging Face. Each model has a **quarantine** mechanism (600s circuit breaker) and **retry with exponential backoff + jitter**. If one provider fails, the next takes over with no intervention.
- **SSE streaming**: the same cascade system operates in both synchronous **and** token-by-token streaming modes, with route fallback during the stream as well.
- **In-memory TTS**: synthesis via edge-tts with **streaming to `BytesIO`** (zero disk writes) and a **candidate voice chain** per profile (automatic fallback if a voice fails).
- **Hybrid web search**: aggregates Google News (RSS) + curated per-language sources + DuckDuckGo HTML scraping, with a **TTL cache (180s)**, **per-source circuit breaker**, and a background **feed warmer**.
- **End-to-end i18n**: system prompts, search directives, emotion detection, and suggestions — all localized across 4 languages.

## 🎨 Engineering highlights — Frontend

- **Procedural 3D head**: geometry generated via **vertex displacement** on a sphere (no external models) + a **custom GLSL shader** (fresnel, animated scanlines, noise).
- **Viseme-based lip-sync**: phoneme→viseme map (14 visemes) synchronized to real audio progress, with a **cyclic fallback for CJK characters** (Chinese).
- **Expression system**: 6 emotions + a "thinking" pulse, tweened with GSAP.
- **Procedural micro-animations**: breathing, blinking, and **saccadic eye movements** — all time-based, conveying a sense of presence.
- **Face tracking → gaze**: the detected face position (face-api) drives the android's eyes and head in real time.
- **Semantic memory**: embeddings (Universal Sentence Encoder) + **kNN search via cosine similarity** + consolidation, persisted in IndexedDB (Dexie).

---

## 🧠 Technical challenges solved

| Challenge | Solution |
|---|---|
| **Lip-sync in a logographic language (Chinese)** — no direct phoneme→viseme mapping | Phonemic map for Latin languages + **cyclic viseme fallback** for CJK, synced to audio progress |
| **LLM reliability on a free tier** — providers frequently fail / rate-limit | **Cascade with failover + per-model circuit breaker + retry with exponential backoff** |
| **Sense of "being alive"** — a static robot looks dead | Procedural animations (breathing, blinking, saccades) + real-time response streaming |
| **Memory that understands context, not keywords** | **Vector embeddings + kNN** (cosine similarity) instead of text search |
| **Avoiding disk I/O for TTS** (limited space on Spaces) | Synthesis streamed to **in-memory `BytesIO`** |
| **Keeping a free Space awake** | **Keep-alive ping** every 5 min + feed cache warmer |

---

## 🛠️ Tech stack

| Layer | Technology | Why |
|---|---|---|
| **3D rendering** | Three.js + GLSL | Real-time WebGL rendering with custom shaders |
| **Computer vision** | face-api.js (vladmandic) | Lightweight in-browser face detection |
| **Generative AI** | Groq / OpenRouter / HF Router | Cascading LLMs with failover |
| **Image generation** | Pollinations.ai (FLUX) | No API key, no cost |
| **Voice (TTS)** | edge-tts | Microsoft neural voices, free |
| **Voice (input)** | Web Speech API | Native browser speech recognition |
| **Memory** | TensorFlow.js (USE) + Dexie | Embeddings + IndexedDB persistence |
| **Backend** | FastAPI + httpx (async) | High-concurrency async API |
| **Animation** | GSAP | Smooth expression tweens |
| **Physics** | OIMO.js | Android drag interaction |
| **Deploy** | Hugging Face Spaces (Docker) | Free hosting |

---

## 🚀 How to use

1. Open the [live demo](https://huggingface.co/spaces/DOM-CREATOR/androide-neural-v4)
2. Chat via text or microphone 🎤
3. Enable the camera 📷 so the android follows you with its eyes
4. Ask for an image: *"draw a cyberpunk cat"*
5. Change the android's color with the 🎨 **COLOR** button
6. Switch language in the selector (4 languages)

---

## ⚖️ License

Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.

In short, you may **use, modify, and distribute** this project, provided that:

- ✅ You keep the **same license** (copyleft) on derivative works
- ✅ You **make the source code available** for any modified version you distribute — including when offered as a network service (the clause that distinguishes AGPL from GPL)

> 📦 Third-party libraries (Three.js, face-api.js, FastAPI, TensorFlow.js, GSAP, etc.) remain under their respective licenses (MIT / Apache-2.0).

See the [LICENSE](./LICENSE) file for the full license text.

---

## 👨‍💻 Author

**Caio Henrique Vasconcelos** — self-taught full-stack developer.

Built as a case study in **generative AI, real-time 3D graphics, computer vision, and voice processing**, entirely with free APIs.

🔗 [Hugging Face](https://huggingface.co/DOM-CREATOR) · [LinkedIn](https://www.linkedin.com/in/caio-henrique-vasconcelos-83b1b9221)