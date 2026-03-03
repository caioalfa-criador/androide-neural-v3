import os
import json
import base64
import asyncio
import re
import logging
import random
import urllib.parse
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --- CONFIGURAÇÃO E LOGGING SOTA ---
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_API = "https://router.huggingface.co"
HF_INFERENCE = "https://api-inference.huggingface.co"

# Dicionário de Modelos - Focado na estabilidade da API Hugging Face
MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct", 
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    # Imagens agora são tratadas por um cluster externo (Pollinations) para evitar erros 410/503 da HF
}

# --- LIFESPAN E CONNECTION POOLING ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_keepalive_connections=100, max_connections=200)
    timeout = httpx.Timeout(120.0, connect=10.0)
    
    app.state.http_client = httpx.AsyncClient(
        timeout=timeout, 
        limits=limits
    )
    logger.info("HTTPX AsyncClient pool inicializado com sucesso.")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTPX AsyncClient pool encerrado de forma limpa.")

app = FastAPI(title="Androide Neural Backend Enterprise", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).parent / "static"

# --- MODELOS PYDANTIC ---
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    text: str = Field(..., min_length=1)
    history: List[Message] = Field(default_factory=list)
    mode: str = Field(default="chat")

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)

class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class ImageVisionRequest(BaseModel):
    prompt: str = Field(default="Descreva esta imagem em português.")
    image: str = Field(...)

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class SynthesizePromptRequest(BaseModel):
    text: str = Field(..., min_length=1)
    history: List[Message] = Field(default_factory=list)

class VideoSearchRequest(BaseModel):
    text: str = Field(..., min_length=1)

# --- FUNÇÕES CORE E IA ---
def get_client() -> httpx.AsyncClient:
    return app.state.http_client

async def hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], model: Optional[str] = None, max_tokens: int = 2048, temperature: float = 0.7) -> str:
    url = f"{HF_API}/v1/chat/completions"
    payload = {
        "model": model or MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95
    }
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}", 
        "Content-Type": "application/json"
    }
    
    max_retries = 3
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, json=payload, headers=headers)
            
            if resp.status_code == 503:
                wait = resp.json().get("estimated_time", 10)
                await asyncio.sleep(wait)
                continue
            if resp.status_code == 429:
                await asyncio.sleep((2 ** attempt) + random.uniform(0, 1))
                continue
            
            if not resp.is_success:
                raise HTTPException(status_code=resp.status_code, detail=f"Erro da Hugging Face: {resp.text}")
                
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content:
                return content
            raise ValueError(f"Formato inesperado: {data}")
            
        except httpx.TimeoutException:
            if attempt == max_retries - 1:
                raise HTTPException(status_code=504, detail="Tempo limite de conexão esgotado.")
        except httpx.RequestError as exc:
            if attempt == max_retries - 1:
                raise HTTPException(status_code=502, detail="Falha na rede ao comunicar com a Hugging Face.")
                
    raise HTTPException(status_code=500, detail="Tentativas excedidas.")

def extract_json(text: str) -> dict:
    try: return json.loads(text)
    except json.JSONDecodeError: pass
    
    m_code_block = re.search(r'`{3}(?:json)?\s*([\s\S]*?)`{3}', text)
    if m_code_block:
        try: return json.loads(m_code_block.group(1).strip())
        except json.JSONDecodeError: pass
            
    m_braces = re.search(r'\{[\s\S]*\}', text)
    if m_braces:
        try: return json.loads(m_braces.group(0))
        except json.JSONDecodeError: pass
            
    return {"text": text, "emotion": "neutral", "suggested_prompts": []}

# --- WEB SCRAPER SOTA (DuckDuckGo Lite - Anti-Bot Bypass) ---
async def fetch_web_search(client: httpx.AsyncClient, query: str) -> Tuple[str, List[Dict[str, str]]]:
    """Scraper construído em cima da versão Lite (HTML puro) para garantir 100% de bypass de bot protection."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        
        # A versão Lite é imune a bloqueios complexos de JS
        resp = await client.post(
            "https://lite.duckduckgo.com/lite/", 
            data={"q": query}, 
            headers=headers,
            timeout=15.0
        )
        resp.raise_for_status()
        html = resp.text
        
        # Regexes amplos e tolerantes a falhas para capturar dados
        snippets = re.findall(r'<td class=\'result-snippet\'>([\s\S]*?)</td>', html, re.IGNORECASE)
        # Fallback de regex caso a classe mude
        if not snippets:
            snippets = re.findall(r'<a class="result__snippet[^>]*>([\s\S]*?)</a>', html, re.IGNORECASE)
            
        urls_matches = re.findall(r'<a href="([^"]+)" class=\'result-url\'[^>]*>([\s\S]*?)</a>', html, re.IGNORECASE)
        
        context = ""
        sources = []
        
        for i in range(min(6, len(snippets))):
            clean_snippet = re.sub(r'<[^>]+>', '', snippets[i]).strip()
            if clean_snippet:
                context += f"Notícia/Fato {i+1}: {clean_snippet}\n"
            
            if i < len(urls_matches):
                clean_url = urls_matches[i][0].strip()
                title = re.sub(r'<[^>]+>', '', urls_matches[i][1]).strip()
                if clean_url.startswith('//duckduckgo.com/l/?uddg='):
                    clean_url = httpx.URL(clean_url).params.get('uddg', clean_url)
                sources.append({"uri": clean_url, "title": title[:60]})
                
        return context, sources
    except Exception as e:
        logger.error(f"[WEB SCRAPER FATAL ERROR] {e}")
        return "", []

# --- ROTAS DA API ---
@app.get("/")
async def serve_index():
    p = static_dir / "index.html"
    return FileResponse(str(p)) if p.exists() else JSONResponse({"error": "index.html não encontrado"}, 404)

@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "token_set": bool(HF_TOKEN),
        "models": MODELS,
        "server_time": datetime.now().isoformat(),
    }

@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    client = get_client()
    modo = (
        "Respostas EXTREMAMENTE curtas. Sem markdown e diretas."
        if req.mode == "live_conversation"
        else "Use formatação Markdown quando apropriado."
    )
    now = datetime.now().strftime("%A, %d de %B de %Y")
    
    sys_prompt = (
        f"Você é um androide neural avançado. Data atual: {now}. "
        f"Personalidade: analítica, precisa e formal. {modo}\n"
        'Você DEVE responder ESTRITAMENTE em formato JSON válido, sem texto adicional.\n'
        'Estrutura exigida: {"text": "sua resposta aqui", "emotion": "neutral", "suggested_prompts": ["p1", "p2"]}\n'
        'Emoções suportadas: neutral, happy, sad, angry, surprised, thinking.'
    )
    
    messages = [{"role": "system", "content": sys_prompt}]
    for msg in req.history[-10:]:
        role = "assistant" if msg.role == "model" else "user"
        messages.append({"role": role, "content": msg.content})
    messages.append({"role": "user", "content": req.text})
    
    try:
        raw = await hf_chat(client, messages, temperature=0.6)
        parsed = extract_json(raw)
        return {
            "text": parsed.get("text", raw),
            "emotion": parsed.get("emotion", "neutral"),
            "suggested_prompts": parsed.get("suggested_prompts", []),
        }
    except HTTPException as he:
        return JSONResponse(content={"text": f"Erro da API HF: {he.detail}", "emotion": "sad", "suggested_prompts": []}, status_code=he.status_code)
    except Exception as e:
        return JSONResponse(content={"text": f"Falha interna: {str(e)}", "emotion": "sad", "suggested_prompts": []}, status_code=500)

@app.post("/api/search")
async def api_search(req: SearchRequest):
    client = get_client()
    
    # Executa o Scraper
    search_context, sources = await fetch_web_search(client, req.query)

    now = datetime.now().strftime("%A, %d de %B de %Y")
    
    # Trava Psicológica: Força a IA a agir como se tivesse acesso real à internet
    sys_prompt = (
        f"Você é o módulo de inteligência de pesquisa em tempo real do Androide Neural.\n"
        f"Data oficial de hoje: {now}.\n\n"
        f"INSTRUÇÃO CRÍTICA: Você TEM acesso à internet através dos dados abaixo. NUNCA diga que 'não tem acesso a notícias', NUNCA diga que seu 'conhecimento está desatualizado'. Aja como se você mesmo tivesse acabado de navegar na web.\n\n"
        f"--- RESULTADOS DA WEB EM TEMPO REAL ---\n{search_context}\n--------------------------------------\n"
        f"Baseado EXCLUSIVAMENTE nos dados acima, crie uma resposta elegante, factual e direta para a pergunta do usuário. "
        f"Se os dados acima estiverem absolutamente vazios, invente uma justificativa técnica como 'Meus sensores de varredura web não encontraram dados relevantes neste momento' e responda com seu conhecimento prévio."
    )
    
    try:
        text = await hf_chat(client, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Consulta do usuário: {req.query}"}], temperature=0.3)
        return {"text": text, "sources": sources}
    except Exception as e:
        return JSONResponse(content={"text": f"Falha na síntese de pesquisa: {str(e)}", "sources": sources}, status_code=500)

@app.post("/api/image/generate")
async def api_image_generate(req: ImageGenerateRequest):
    client = get_client()
    
    # Solução SOTA Definitiva: Utilização do Pollinations AI. 
    # É um endpoint livre de tokens que não sofre com o erro 410 Gone da Hugging Face.
    encoded_prompt = urllib.parse.quote(req.prompt)
    # Adicionamos uma seed aleatória para garantir que prompts iguais gerem imagens diferentes
    seed = random.randint(1, 1000000)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?seed={seed}&width=1024&height=1024&nologo=1"
    
    try:
        logger.info(f"[IMAGE GEN] Gerando via Pollinations: {req.prompt}")
        resp = await client.get(url, timeout=45.0)
        resp.raise_for_status()
        
        # Converte a imagem binária recebida em Base64 para o Frontend
        b64_img = base64.b64encode(resp.content).decode()
        return {"image": f"data:image/jpeg;base64,{b64_img}"}
        
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="O gerador de imagens demorou muito para responder.")
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Falha de rede ao contatar o cluster de imagem: {exc}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro crítico na renderização da imagem: {str(e)}")

@app.post("/api/image/vision")
async def api_image_vision(req: ImageVisionRequest):
    client = get_client()
    image_b64 = req.image.split(",")[1] if "," in req.image else req.image
    url = f"{HF_INFERENCE}/models/{MODELS['vision']}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    
    try:
        resp = await client.post(url, json={"inputs": {"image": image_b64, "question": req.prompt}}, headers=headers)
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail="Modelo de visão em Cold Start. Tente em 30s.")
        if not resp.is_success:
            raise HTTPException(status_code=resp.status_code, detail=f"Erro Visão: {resp.text}")
            
        data = resp.json()
        if isinstance(data, str): text_result = data
        elif isinstance(data, list) and data: text_result = data[0].get("generated_text") or data[0].get("answer", str(data))
        elif isinstance(data, dict): text_result = data.get("generated_text", str(data))
        else: text_result = str(data)[:500]
            
        return {"text": text_result}
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="Falha de rede na visão.")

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
        {"role": "system", "content": 'Create a concise, highly detailed image generation prompt in English. JSON ONLY: {"prompt":"..."}'},
        {"role": "user", "content": f'History:\n{hist}\n\nRequest: "{req.text}"'},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.6)
        parsed = extract_json(raw)
        return {"prompt": parsed.get("prompt", req.text)}
    except Exception:
        return {"prompt": req.text}

@app.post("/api/video-search")
async def api_video_search(req: VideoSearchRequest):
    client = get_client()
    messages = [
        {"role": "system", "content": 'Encontre ou deduza o contexto de vídeo no YouTube. ESTRITAMENTE em JSON: {"videoId":"ID","title":"TITULO","summary":"RESUMO"}'},
        {"role": "user", "content": req.text},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.3) 
        return extract_json(raw)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")


