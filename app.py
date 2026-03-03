import os
import json
import base64
import asyncio
import re
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --- CONFIGURAÇÃO E LOGGING ---
logging.basicConfig(level=logging.INFO, format="%(asctime)s - [%(levelname)s] - %(message)s")
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_API = "[https://router.huggingface.co](https://router.huggingface.co)"
HF_INFERENCE = "[https://api-inference.huggingface.co](https://api-inference.huggingface.co)"

MODELS = {
    "chat": "Qwen/Qwen3-4B", 
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    "image": "black-forest-labs/FLUX.1-schnell",
}

# --- LIFESPAN E CONNECTION POOLING ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia o ciclo de vida do pool de conexões HTTPX."""
    limits = httpx.Limits(max_keepalive_connections=50, max_connections=100)
    app.state.http_client = httpx.AsyncClient(timeout=120.0, limits=limits)
    logger.info("HTTPX AsyncClient pool inicializado.")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTPX AsyncClient pool encerrado.")

app = FastAPI(title="Androide Neural Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"

# --- MODELOS PYDANTIC (VALIDAÇÃO ESTRITA) ---
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1)
    history: List[Message] = Field(default_factory=list)
    mode: str = "chat"

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)

class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class ImageVisionRequest(BaseModel):
    prompt: str = "Descreva esta imagem em português."
    image: str = Field(..., description="Base64 da imagem")

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class SynthesizePromptRequest(BaseModel):
    text: str = Field(..., min_length=1)
    history: List[Message] = Field(default_factory=list)

class VideoSearchRequest(BaseModel):
    text: str = Field(..., min_length=1)

# --- FUNÇÕES CORE ---
def get_client() -> httpx.AsyncClient:
    return app.state.http_client

async def hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], model: Optional[str] = None, max_tokens: int = 2048, temperature: float = 0.7) -> str:
    """Comunica com a API da Hugging Face com tratamento de erros e retentativas."""
    url = f"{HF_API}/v1/chat/completions"
    payload = {
        "model": model or MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    
    for attempt in range(3):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            
            if resp.status_code == 503:
                wait = resp.json().get("estimated_time", 10)
                logger.warning(f"[HF CHAT] Model loading, waiting {wait}s...")
                await asyncio.sleep(wait)
                continue
            if resp.status_code == 429:
                logger.warning(f"[HF CHAT] Rate limit, backing off...")
                await asyncio.sleep(2 ** attempt)
                continue
            
            if resp.status_code == 400:
                logger.error(f"[HF CHAT] 400 Bad Request. Payload: {payload}, Response: {resp.text}")
                raise HTTPException(status_code=400, detail=f"Hugging Face rejeitou o payload: {resp.text}")
                
            resp.raise_for_status()
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content:
                return content
            raise ValueError(f"Resposta vazia da API: {data}")
            
        except httpx.RequestError as exc:
            logger.error(f"[HF CHAT] Erro de rede na tentativa {attempt + 1}: {exc}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="Falha de comunicação com Hugging Face.")
                
    raise HTTPException(status_code=504, detail="Timeout/Max retries excedido aguardando o modelo.")

def extract_json(text: str) -> dict:
    """Extrai blocos JSON de uma resposta de texto de forma robusta."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Correção Aplicada: Utilização de `{3}` em vez de crases literais para evitar falha no parse.
    m_code_block = re.search(r'`{3}(?:json)?\s*([\s\S]*?)`{3}', text)
    if m_code_block:
        try:
            return json.loads(m_code_block.group(1).strip())
        except json.JSONDecodeError:
            pass
            
    m_braces = re.search(r'\{[\s\S]*\}', text)
    if m_braces:
        try:
            return json.loads(m_braces.group(0))
        except json.JSONDecodeError:
            pass
            
    return {"text": text, "emotion": "neutral", "suggested_prompts": []}

# --- ROTAS DA API ---
@app.get("/")
async def serve_index():
    p = static_dir / "index.html"
    if p.exists():
        return FileResponse(str(p))
    return JSONResponse({"error": "index.html not found"}, status_code=404)

@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "token_set": bool(HF_TOKEN),
        "models": MODELS,
        "time": datetime.now().isoformat(),
    }

@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    client = get_client()
    modo = (
        "Respostas EXTREMAMENTE curtas. Sem markdown."
        if req.mode == "live_conversation"
        else "Use Markdown quando apropriado."
    )
    now = datetime.now().strftime("%A, %d de %B de %Y às %H:%M:%S")
    sys_prompt = (
        f"Você é um androide neural avançado. Data: {now}. "
        f"Personalidade: analítica, precisa, formal. {modo}\n"
        'Responda em JSON puro: {"text":"resposta","emotion":"neutral","suggested_prompts":["p1","p2"]}\n'
        'Emoções suportadas: neutral, happy, sad, angry, surprised, thinking'
    )
    
    messages = [{"role": "system", "content": sys_prompt}]
    for msg in req.history[-10:]:
        role = "assistant" if msg.role == "model" else "user"
        messages.append({"role": role, "content": msg.content})
    messages.append({"role": "user", "content": req.text})
    
    try:
        raw = await hf_chat(client, messages, temperature=0.7)
        parsed = extract_json(raw)
        return {
            "text": parsed.get("text", raw),
            "emotion": parsed.get("emotion", "neutral"),
            "suggested_prompts": parsed.get("suggested_prompts", []),
        }
    except Exception as e:
        logger.error(f"[CHAT ERROR] {str(e)}")
        return JSONResponse(
            content={"text": "Erro interno de processamento.", "emotion": "sad", "suggested_prompts": []}, 
            status_code=500
        )

@app.post("/api/search")
async def api_search(req: SearchRequest):
    client = get_client()
    search_context, sources = "", []
    
    try:
        resp = await client.get("[https://api.duckduckgo.com/](https://api.duckduckgo.com/)", params={"q": req.query, "format": "json", "no_redirect": "1"}, timeout=15.0)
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
        logger.error(f"[DDG ERROR] {e}")

    now = datetime.now().strftime("%A, %d de %B de %Y às %H:%M:%S")
    sys_prompt = (
        f"Assistente de pesquisa. Contexto web:\n{search_context}\nResponda factualmente."
        if search_context
        else "Assistente de pesquisa. Responda factualmente."
    )
    
    try:
        text = await hf_chat(client, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Data: {now}\n\n{req.query}"}], temperature=0.3)
        return {"text": text, "sources": sources}
    except Exception as e:
        logger.error(f"[SEARCH ERROR] {str(e)}")
        return JSONResponse(
            content={"text": "Falha na síntese da pesquisa.", "sources": sources}, 
            status_code=500
        )

@app.post("/api/image/generate")
async def api_image_generate(req: ImageGenerateRequest):
    client = get_client()
    url = f"{HF_INFERENCE}/models/{MODELS['image']}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    
    for attempt in range(3):
        try:
            resp = await client.post(url, json={"inputs": req.prompt}, headers=headers)
            if resp.status_code == 503:
                wait = resp.json().get("estimated_time", 15)
                await asyncio.sleep(wait)
                continue
            resp.raise_for_status()
            b64_img = base64.b64encode(resp.content).decode()
            return {"image": f"data:image/png;base64,{b64_img}"}
        except Exception as e:
            logger.error(f"[IMAGE GEN ERROR] Tentativa {attempt+1}: {e}")
            if attempt == 2:
                raise HTTPException(status_code=500, detail="Falha ao gerar imagem.")

@app.post("/api/image/vision")
async def api_image_vision(req: ImageVisionRequest):
    client = get_client()
    image_b64 = req.image.split(",")[1] if "," in req.image else req.image
    url = f"{HF_INFERENCE}/models/{MODELS['vision']}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    
    try:
        resp = await client.post(url, json={"inputs": {"image": image_b64, "question": req.prompt}}, headers=headers)
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail="Modelo de visão carregando. Tente em 30s.")
        resp.raise_for_status()
        data = resp.json()
        
        if isinstance(data, str):
            text_result = data
        elif isinstance(data, list) and data:
            text_result = data[0].get("generated_text") or data[0].get("answer", str(data))
        elif isinstance(data, dict):
            text_result = data.get("generated_text", str(data))
        else:
            text_result = str(data)[:500]
            
        return {"text": text_result}
    except Exception as e:
        logger.error(f"[VISION ERROR] {e}")
        raise HTTPException(status_code=500, detail="Falha no processamento de visão.")

@app.post("/api/generate")
async def api_generate(req: GenerateRequest):
    client = get_client()
    try:
        text = await hf_chat(client, [{"role": "user", "content": req.prompt}], temperature=0.7)
        return {"text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/synthesize-prompt")
async def api_synthesize_prompt(req: SynthesizePromptRequest):
    client = get_client()
    hist = "\n".join(f"{m.role}: {m.content}" for m in req.history[-6:])
    messages = [
        {"role": "system", "content": 'Create a concise image prompt in English from context. JSON only: {"prompt":"..."}'},
        {"role": "user", "content": f'History:\n{hist}\n\nRequest: "{req.text}"'},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.7)
        parsed = extract_json(raw)
        return {"prompt": parsed.get("prompt", req.text)}
    except Exception:
        return {"prompt": req.text}

@app.post("/api/video-search")
async def api_video_search(req: VideoSearchRequest):
    client = get_client()
    messages = [
        {"role": "system", "content": 'Encontre vídeo no YouTube. Responda APENAS em JSON estrito: {"videoId":"ID","title":"T","summary":"S"}'},
        {"role": "user", "content": req.text},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.5)
        return extract_json(raw)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")

