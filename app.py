import os
import json
import asyncio
import logging
import urllib.parse
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --- CONFIGURAÇÃO E LOGGING SOTA ---
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "")

# --- ESTRATÉGIA DE MODELOS DE ALTA DISPONIBILIDADE ---
MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct",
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
    logger.info("HTTPX AsyncClient pool inicializado com sucesso (Estado da Arte).")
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

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

# --- FUNÇÕES CORE DA IA ---
async def call_hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
    """Chama a API de Inferência da Hugging Face - URL CORRIGIDA PARA EVITAR 404."""
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")
        
    # URL Restaurada e garantida para compatibilidade OpenAI no Hugging Face
    url = f"https://api-inference.huggingface.co/models/{MODELS['chat']}/v1/chat/completions"
    
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
    }
    
    for attempt in range(3):
        try:
            response = await client.post(url, headers=headers, json=payload, timeout=30.0)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 503:
                logger.warning(f"Modelo LLM carregando (503). Retentativa {attempt + 1}/3 em {2 ** attempt}s...")
                await asyncio.sleep(2 ** attempt)
            else:
                logger.error(f"Erro HTTP {e.response.status_code} na API HF Chat: {e.response.text}")
                raise e
        except Exception as e:
            logger.error(f"Falha inesperada no HF Chat: {str(e)}")
            raise e
            
    raise Exception("Falha após múltiplas retentativas (Modelo demorou muito para iniciar).")

async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    """Scraper Restaurado e Blindado (Double-Layer Fallback)."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    sources = []
    snippets_text = []

    # Camada 1: DuckDuckGo HTML (Regex Original Restaurado)
    try:
        ddg_url = "https://html.duckduckgo.com/html/"
        response = await client.post(ddg_url, headers=headers, data={"q": query}, timeout=10.0)
        
        if response.status_code == 200:
            html = response.text
            blocks = re.findall(r'<div class="result results_links_deep highlight_d.*?>(.*?)</div>\s*</td>', html, re.DOTALL | re.IGNORECASE)
            
            for block in blocks[:5]:
                title_match = re.search(r'<a class="result__url" href="[^"]*">(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
                link_match = re.search(r'<a class="result__url" href="([^"]*)">', block, re.IGNORECASE)
                snippet_match = re.search(r'<a class="result__snippet[^"]*"[^>]*>(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
                
                if link_match and title_match:
                    raw_title = re.sub(r'<[^>]+>', '', title_match.group(1)).strip()
                    raw_link = link_match.group(1)
                    
                    if 'uddg=' in raw_link:
                        parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_link).query)
                        if 'uddg' in parsed:
                            raw_link = parsed['uddg'][0]
                    
                    snippet = ""
                    if snippet_match:
                        snippet = re.sub(r'<[^>]+>', '', snippet_match.group(1)).strip()
                        
                    sources.append({"title": raw_title, "uri": raw_link, "snippet": snippet})
                    snippets_text.append(f"[{raw_title}]: {snippet}")
    except Exception as e:
        logger.warning(f"DuckDuckGo falhou ou foi bloqueado: {str(e)}")

    # Camada 2 (SOTA): Fallback para Wikipedia API se o DDG bloquear o IP do Space
    if not sources:
        logger.info("Iniciando Fallback da Wikipedia API (Anti-Bot Bypass)...")
        try:
            wiki_url = f"https://pt.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(query)}&utf8=&format=json"
            wiki_res = await client.get(wiki_url, headers=headers, timeout=10.0)
            
            if wiki_res.status_code == 200:
                results = wiki_res.json().get("query", {}).get("search", [])
                for r in results[:5]:
                    title = r.get("title", "")
                    snippet = re.sub(r'<[^>]+>', '', r.get("snippet", "")) 
                    link = f"https://pt.wikipedia.org/wiki/{urllib.parse.quote(title)}"
                    
                    sources.append({"title": title, "uri": link, "snippet": snippet})
                    snippets_text.append(f"[{title}]: {snippet}")
        except Exception as e:
            logger.error(f"Fallback da Wikipedia falhou: {str(e)}")

    if not sources:
        return {"text": "Os provedores de busca bloquearam a requisição do servidor. Nenhuma informação foi extraída.", "sources": []}
        
    combined_text = "Resumo dos resultados obtidos:\n" + "\n".join(snippets_text)
    return {"text": combined_text, "sources": sources}

# --- ENDPOINTS DA API E ROTAS ---

@app.get("/")
async def serve_frontend():
    """Serve a interface principal (index.html) diretamente da pasta static."""
    static_dir = Path(__file__).parent / "static"
    index_path = static_dir / "index.html"
    
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(
        content="<h1>Interface Não Encontrada</h1><p>Certifique-se de que o ficheiro <code>index.html</code> está na pasta <code>static/</code>.</p>", 
        status_code=404
    )

static_dir_path = Path(__file__).parent / "static"
if static_dir_path.exists():
    app.mount("/static", StaticFiles(directory=static_dir_path), name="static")

@app.get("/api/health")
async def health_check():
    return {"status": "online", "models": MODELS}

@app.post("/api/chat")
async def api_chat(request: Request, body: ChatRequest):
    client = request.app.state.http_client
    
    formatted_messages = [
        {"role": "system", "content": "Você é um Androide Neural avançado altamente inteligente, conciso e sério. Você não usa emojis em excesso e responde de forma objetiva, científica e precisa. Você foi desenvolvido em um ecossistema Enterprise State of the Art."}
    ]
    
    for msg in body.history:
        role = "assistant" if msg.role == "model" else "user"
        formatted_messages.append({"role": role, "content": msg.content})
        
    formatted_messages.append({"role": "user", "content": body.text})
    
    try:
        response_text = await call_hf_chat(client, formatted_messages)
        
        emotion = "neutral"
        lower_resp = response_text.lower()
        if any(w in lower_resp for w in ["infelizmente", "desculpe", "erro"]): emotion = "sad"
        elif any(w in lower_resp for w in ["excelente", "sucesso", "concluído", "feliz"]): emotion = "happy"
        elif any(w in lower_resp for w in ["analisando", "calculando", "processando"]): emotion = "thinking"
            
        suggestions = []
        if "?" in response_text:
            suggestions.append("Pode explicar com mais detalhes?")
        suggestions.append("Continue a elaboração.")
            
        return JSONResponse(content={
            "text": response_text,
            "emotion": emotion,
            "suggested_prompts": suggestions
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate")
async def api_generate(request: Request, body: GenerateRequest):
    client = request.app.state.http_client
    messages = [{"role": "user", "content": body.prompt}]
    try:
        response_text = await call_hf_chat(client, messages)
        return JSONResponse(content={"text": response_text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def api_search(request: Request, body: SearchRequest):
    client = request.app.state.http_client
    try:
        search_data = await robust_web_search(client, body.query)
        return JSONResponse(content=search_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, log_level="info", reload=True)


