import os
import json
import base64
import asyncio
import re
import logging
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

# Chave da Hugging Face exportada no ambiente
HF_TOKEN = os.environ.get("HF_TOKEN", "")

# --- ESTRATÉGIA DE MODELOS DE ALTA DISPONIBILIDADE (2026) ---
MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct",
}

# Cadeia de resiliência: Se um modelo for removido do tier gratuito (410 Gone), o sistema assume o próximo.
IMAGE_MODELS_FALLBACK_CHAIN = [
    "ByteDance/SDXL-Lightning",       # SOTA atual para serverless rápido (2026)
    "prompthero/openjourney",         # Modelo consolidado e estável
    "runwayml/stable-diffusion-v1-5"  # Fallback absoluto (nunca removido da HF)
]

# --- LIFESPAN E CONNECTION POOLING ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Configuração de pool de conexões HTTP de alta performance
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

app = FastAPI(title="Androide Neural Backend Enterprise v5.8.2", lifespan=lifespan)

# CORS para permitir chamadas do frontend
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

class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    model: str = Field(default="auto")

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

# --- FUNÇÕES CORE (LLM e GERAÇÃO DE IMAGEM) ---
async def call_hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
    """Chama a API de Inferência da Hugging Face usando o novo roteador SOTA (Evita 410 Gone)."""
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")
        
    # ATUALIZAÇÃO SOTA 2026: Migração para o novo endpoint router.huggingface.co
    url = "https://router.huggingface.co/hf-inference/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
        "x-use-cache": "false" 
    }
    payload = {
        "model": MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
    }
    
    # Retry com Exponential Backoff
    for attempt in range(3):
        try:
            response = await client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 503:
                logger.warning(f"Modelo LLM carregando (503). Retentativa {attempt + 1}/3 em {2 ** attempt}s...")
                await asyncio.sleep(2 ** attempt)
            else:
                logger.error(f"Erro na API HF Chat: {e.response.text}")
                raise e
        except Exception as e:
            logger.error(f"Falha inesperada no HF Chat: {str(e)}")
            raise e
            
    raise Exception("Falha após múltiplas retentativas (Modelo demorou muito para iniciar).")

async def call_hf_image_generation(client: httpx.AsyncClient, prompt: str) -> str:
    """Gera imagem com sistema Enterprise de Fallback em Cadeia para proteção contra 410 Gone."""
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")
        
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Accept": "image/png"
    }
    payload = {"inputs": prompt}
    last_error_detail = "Erro desconhecido"

    # Percorre a cadeia de modelos. Se um der 410/404, assume o próximo imediatamente.
    for model_id in IMAGE_MODELS_FALLBACK_CHAIN:
        url = f"https://api-inference.huggingface.co/models/{model_id}"
        logger.info(f"Tentando geração de imagem via: {model_id}")
        
        for attempt in range(2): # 2 tentativas de cold-start por modelo
            try:
                response = await client.post(url, headers=headers, json=payload)
                
                # Defesa contra remoção de tier gratuito (410 Gone) ou inatividade (404)
                if response.status_code in (410, 404):
                    logger.warning(f"Modelo {model_id} rejeitado (Erro {response.status_code}). Acionando fallback...")
                    last_error_detail = f"Erro {response.status_code} no modelo {model_id}"
                    break # Interrompe as tentativas deste modelo e vai para o próximo na lista
                    
                response.raise_for_status()
                
                # Sucesso: Retorna Base64 limpo
                b64_encoded = base64.b64encode(response.content).decode("utf-8")
                logger.info(f"Imagem gerada com sucesso pelo modelo: {model_id}")
                return f"data:image/jpeg;base64,{b64_encoded}"
                
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 503:
                    logger.warning(f"Cold-start no {model_id} (503). Retentativa {attempt + 1}/2...")
                    await asyncio.sleep(3)
                else:
                    logger.error(f"Erro HTTP {e.response.status_code} no modelo {model_id}: {e.response.text}")
                    last_error_detail = e.response.text
                    break # Erros como 401 ou 429 barram o modelo atual, vai para o fallback
            except Exception as e:
                logger.error(f"Exceção no modelo {model_id}: {str(e)}")
                last_error_detail = str(e)
                break
                
    # Se o loop terminar sem retornar o base64, todos os modelos da cadeia falharam.
    raise Exception(f"Esgotamento da cadeia de fallback de imagens. Detalhe do último erro: {last_error_detail}")

async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    """Scraper assíncrono do DuckDuckGo Lite com headers antifraude de nível de produção."""
    url = "https://html.duckduckgo.com/html/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://duckduckgo.com/",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "same-origin"
    }
    data = {"q": query}
    
    try:
        response = await client.post(url, headers=headers, data=data)
        response.raise_for_status()
        html = response.text
        
        results = []
        snippets_text = []
        blocks = re.findall(r'<div class="result results_links_deep highlight_d.*?>(.*?)</div>\s*</td>', html, re.DOTALL | re.IGNORECASE)
        
        for block in blocks[:5]:
            title_match = re.search(r'<a class="result__url" href="[^"]*">(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
            link_match = re.search(r'<a class="result__url" href="([^"]*)">', block, re.IGNORECASE)
            snippet_match = re.search(r'<a class="result__snippet[^"]*"[^>]*>(.*?)</a>', block, re.IGNORECASE | re.DOTALL)
            
            if link_match and title_match:
                raw_title = re.sub(r'<[^>]+>', '', title_match.group(1)).strip()
                raw_link = link_match.group(1)
                
                if 'uddg=' in raw_link:
                    import urllib.parse
                    parsed = urllib.parse.parse_qs(urllib.parse.urlparse(raw_link).query)
                    if 'uddg' in parsed:
                        raw_link = parsed['uddg'][0]
                
                snippet = ""
                if snippet_match:
                    snippet = re.sub(r'<[^>]+>', '', snippet_match.group(1)).strip()
                    snippets_text.append(f"[{raw_title}]: {snippet}")
                    
                results.append({"title": raw_title, "uri": raw_link, "snippet": snippet})
        
        if not results:
            return {"text": "A pesquisa não retornou resultados específicos.", "sources": []}
            
        combined_text = "Resumo dos resultados obtidos:\n" + "\n".join(snippets_text)
        return {"text": combined_text, "sources": results}
        
    except Exception as e:
        logger.error(f"Falha na busca web profunda: {str(e)}")
        return {"text": f"Ocorreu uma falha no sistema de busca neural. Erro: {str(e)}", "sources": []}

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
    """Endpoint de aferição de link SOTA chamado pelo frontend."""
    return {"status": "online", "models": MODELS}

@app.post("/api/chat")
async def api_chat(request: Request, body: ChatRequest):
    """Lida com as requisições de conversação primária."""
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
    """Endpoint de geração bruta para pesquisas profundas e sínteses."""
    client = request.app.state.http_client
    messages = [{"role": "user", "content": body.prompt}]
    try:
        response_text = await call_hf_chat(client, messages)
        return JSONResponse(content={"text": response_text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def api_search(request: Request, body: SearchRequest):
    """Endpoint unificado de pesquisa para modo Live Web e requisições de Vídeo."""
    client = request.app.state.http_client
    try:
        search_data = await robust_web_search(client, body.query)
        return JSONResponse(content=search_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/image/generate")
async def api_image_generate(request: Request, body: ImageGenerateRequest):
    """Endpoint que gera design visual usando fallback enterprise de modelos."""
    client = request.app.state.http_client
    try:
        logger.info(f"Processando pipeline de imagem para prompt: {body.prompt}")
        image_b64_url = await call_hf_image_generation(client, body.prompt)
        return JSONResponse(content={"image": image_b64_url})
    except Exception as e:
        logger.error(f"Image Pipeline Erro Crítico: {str(e)}")
        raise HTTPException(status_code=500, detail=f"O pipeline de geração visual falhou: {str(e)}")

# Fallback final de Inicialização via CLI (para quem usa `python app.py`)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, log_level="info", reload=True)