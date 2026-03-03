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
HF_API = "https://router.huggingface.co"
HF_INFERENCE = "https://api-inference.huggingface.co"

MODELS = {
    "chat": "Qwen/Qwen3-4B", # Mantido conforme seu design, certifique-se que o roteador HF suporta este ID exato.
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    "image": "black-forest-labs/FLUX.1-schnell",
}

# --- LIFESPAN E CONNECTION POOLING ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Instancia um cliente global com pool de conexões otimizado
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
    prompt: str = "Descreva esta imagem em portugues."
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
            
            # Captura erros estruturais (ex: 400) imediatamente e não tenta novamente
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
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    m_code_block = re.search(r'
http://googleusercontent.com/immersive_entry_chip/0

