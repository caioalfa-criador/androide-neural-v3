"""
ANDROIDE NEURAL - BACKEND MAESTRO
FastAPI server that orchestrates all AI calls server-side.
No CORS issues. Token secured via HF Space Secret.
"""
import os, json, base64, asyncio, re
from pathlib import Path
from datetime import datetime
import httpx
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_API = "https://router.huggingface.co"
HF_INFERENCE = "https://api-inference.huggingface.co"
MODELS = {
    "chat": "Qwen/Qwen3-4B",
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    "image": "black-forest-labs/FLUX.1-schnell",
}

app = FastAPI(title="Androide Neural Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"


@app.get("/")
async def serve_index():
    p = static_dir / "index.html"
    return FileResponse(str(p)) if p.exists() else JSONResponse({"error": "index.html not found"}, 404)


@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "token_set": bool(HF_TOKEN),
        "models": MODELS,
        "time": datetime.now().isoformat(),
    }


async def hf_chat(messages, model=None, max_tokens=2048, temperature=0.7):
    url = f"{HF_API}/v1/chat/completions"
    payload = {
        "model": model or MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        for attempt in range(3):
            resp = await client.post(
                url, json=payload,
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
            )
            if resp.status_code == 503:
                wait = resp.json().get("estimated_time", 10)
                print(f"[HF] Model loading, waiting {wait}s...")
                await asyncio.sleep(wait)
                continue
            if resp.status_code == 429:
                await asyncio.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content:
                return content
            raise ValueError(f"Empty response: {data}")
    raise RuntimeError("Max retries exceeded")


def extract_json(text):
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    m = re.search(r'\{[\s\S]*\}', text)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"text": text, "emotion": "neutral", "suggested_prompts": []}


# === 1. CHAT ===
@app.post("/api/chat")
async def api_chat(request: Request):
    try:
        body = await request.json()
        text = body.get("text", "")
        history = body.get("history", [])
        mode = body.get("mode", "chat")
        modo = (
            "Respostas EXTREMAMENTE curtas. Sem markdown."
            if mode == "live_conversation"
            else "Use Markdown quando apropriado."
        )
        now = datetime.now().strftime("%A, %d de %B de %Y as %H:%M:%S")
        sys_prompt = (
            f"Voce e um androide neural avancado. Data: {now}. "
            f"Personalidade: analitica, precisa, formal. {modo}\n"
            'Responda em JSON puro: '
            '{"text":"resposta","emotion":"neutral","suggested_prompts":["p1","p2"]}\n'
            'Emocoes: neutral,happy,sad,angry,surprised,thinking'
        )
        messages = [{"role": "system", "content": sys_prompt}]
        for msg in history[-10:]:
            role = "assistant" if msg.get("role") == "model" else "user"
            messages.append({"role": role, "content": msg.get("content", "")})
        messages.append({"role": "user", "content": text})
        raw = await hf_chat(messages, temperature=0.7)
        parsed = extract_json(raw)
        return {
            "text": parsed.get("text", raw),
            "emotion": parsed.get("emotion", "neutral"),
            "suggested_prompts": parsed.get("suggested_prompts", []),
        }
    except Exception as e:
        print(f"[CHAT ERROR] {e}")
        return JSONResponse({"text": f"Erro: {e}", "emotion": "sad", "suggested_prompts": []}, 500)


# === 2. SEARCH (DuckDuckGo + AI) ===
@app.post("/api/search")
async def api_search(request: Request):
    try:
        body = await request.json()
        query = body.get("query", "")
        search_context, sources = "", []
        async with httpx.AsyncClient(timeout=15.0) as client:
            try:
                resp = await client.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_redirect": "1"},
                )
                data = resp.json()
                if data.get("Abstract"):
                    search_context = data["Abstract"]
                    sources.append({"uri": data.get("AbstractURL", ""), "title": data.get("AbstractSource", "Fonte")})
                for t in (data.get("RelatedTopics") or [])[:5]:
                    if isinstance(t, dict) and t.get("Text"):
                        search_context += f"\n{t['Text']}"
                        if t.get("FirstURL"):
                            sources.append({"uri": t["FirstURL"], "title": t["Text"][:60]})
            except Exception as e:
                print(f"[DDG] {e}")
        now = datetime.now().strftime("%A, %d de %B de %Y as %H:%M:%S")
        sys = (
            f"Assistente de pesquisa. Contexto web:\n{search_context}\nResponda factualmente."
            if search_context
            else "Assistente de pesquisa. Responda factualmente."
        )
        text = await hf_chat(
            [{"role": "system", "content": sys}, {"role": "user", "content": f"Data: {now}\n\n{query}"}],
            temperature=0.3,
        )
        return {"text": text, "sources": sources}
    except Exception as e:
        return JSONResponse({"text": f"Erro: {e}", "sources": []}, 500)


# === 3. IMAGE GENERATE (FLUX) ===
@app.post("/api/image/generate")
async def api_image_generate(request: Request):
    try:
        body = await request.json()
        prompt = body.get("prompt", "")
        url = f"{HF_INFERENCE}/models/{MODELS['image']}"
        async with httpx.AsyncClient(timeout=120.0) as client:
            for attempt in range(3):
                resp = await client.post(
                    url, json={"inputs": prompt},
                    headers={"Authorization": f"Bearer {HF_TOKEN}"},
                )
                if resp.status_code == 503:
                    await asyncio.sleep(resp.json().get("estimated_time", 15))
                    continue
                resp.raise_for_status()
                return {"image": f"data:image/png;base64,{base64.b64encode(resp.content).decode()}"}
        raise RuntimeError("Max retries")
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


# === 4. VISION ===
@app.post("/api/image/vision")
async def api_image_vision(request: Request):
    try:
        body = await request.json()
        prompt = body.get("prompt", "Descreva esta imagem em portugues.")
        image_b64 = body.get("image", "")
        if "," in image_b64:
            image_b64 = image_b64.split(",")[1]
        url = f"{HF_INFERENCE}/models/{MODELS['vision']}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                url,
                json={"inputs": {"image": image_b64, "question": prompt}},
                headers={"Authorization": f"Bearer {HF_TOKEN}"},
            )
            if resp.status_code == 503:
                return JSONResponse({"text": "Modelo de visao carregando. Tente em 30s."}, 503)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, str):
                return {"text": data}
            if isinstance(data, list) and data:
                return {"text": data[0].get("generated_text") or data[0].get("answer", str(data))}
            if isinstance(data, dict):
                return {"text": data.get("generated_text", str(data))}
            return {"text": str(data)[:500]}
    except Exception as e:
        return JSONResponse({"text": f"Erro visao: {e}"}, 500)


# === 5. GENERATE (simple text) ===
@app.post("/api/generate")
async def api_generate(request: Request):
    try:
        body = await request.json()
        text = await hf_chat([{"role": "user", "content": body.get("prompt", "")}], temperature=0.7)
        return {"text": text}
    except Exception as e:
        return JSONResponse({"text": f"Erro: {e}"}, 500)


# === 6. SYNTHESIZE PROMPT ===
@app.post("/api/synthesize-prompt")
async def api_synthesize_prompt(request: Request):
    try:
        body = await request.json()
        text = body.get("text", "")
        history = body.get("history", [])
        hist = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        messages = [
            {"role": "system", "content": 'Create a concise image prompt in English from context. JSON only: {"prompt":"..."}'},
            {"role": "user", "content": f'History:\n{hist}\n\nRequest: "{text}"'},
        ]
        raw = await hf_chat(messages, temperature=0.7)
        parsed = extract_json(raw)
        return {"prompt": parsed.get("prompt", text)}
    except Exception as e:
        return JSONResponse({"prompt": text}, 500)


# === 7. VIDEO SEARCH ===
@app.post("/api/video-search")
async def api_video_search(request: Request):
    try:
        body = await request.json()
        messages = [
            {"role": "system", "content": 'Encontre video no YouTube. JSON: {"videoId":"ID","title":"T","summary":"S"}'},
            {"role": "user", "content": body.get("text", "")},
        ]
        raw = await hf_chat(messages, temperature=0.5)
        return extract_json(raw)
    except Exception as e:
        return JSONResponse({"error": str(e)}, 500)


# Mount static AFTER API routes
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
