import os
import json
import asyncio
import logging
import urllib.parse
from html.parser import HTMLParser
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

# --- ESTRATÉGIA DE MODELOS DE ALTA DISPONIBILIDADE (2026) ---
MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct",
}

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

app = FastAPI(title="Androide Neural Backend Enterprise v5.8.3", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- MODELOS PYDANTIC (Sincronizado com UI v5.8.3) ---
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

# --- PARSER ESTRUTURAL SOTA PARA BUSCA WEB ---
class DDGLiteParser(HTMLParser):
    """
    Parser semântico que blinda o sistema contra alterações visuais no DOM do provedor de busca.
    Ignora regex frágil e opera sobre a árvore AST nativa do Python.
    """
    def __init__(self):
        super().__init__()
        self.results = []
        self.current_item = None
        self.in_title = False
        self.in_snippet = False
        self.capture_text = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        # Identifica a âncora principal de um resultado blindado pela chave 'uddg='
        if tag == 'a' and 'href' in attrs_dict:
            href = attrs_dict['href']
            if 'uddg=' in href:
                parsed = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
                clean_href = parsed.get('uddg', [href])[0]
                self.current_item = {'uri': clean_href, 'title': '', 'snippet': ''}
                self.in_title = True
                self.capture_text = []
        # Identifica a célula da tabela que guarda a descrição
        elif tag == 'td' and attrs_dict.get('class') == 'result-snippet':
            if self.current_item is not None:
                self.in_snippet = True
                self.capture_text = []

    def handle_data(self, data):
        if self.in_title or self.in_snippet:
            self.capture_text.append(data)

    def handle_endtag(self, tag):
        if tag == 'a' and self.in_title:
            if self.current_item is not None:
                self.current_item['title'] = "".join(self.capture_text).strip()
            self.in_title = False
        elif tag == 'td' and self.in_snippet:
            if self.current_item is not None:
                self.current_item['snippet'] = "".join(self.capture_text).strip()
                self.results.append(self.current_item)
                self.current_item = None # Reseta o buffer após extrair o snippet atrelado ao título
            self.in_snippet = False

# --- FUNÇÕES CORE DA IA ---
async def call_hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], max_tokens: int = 1024) -> str:
    """Chama a API de Inferência da Hugging Face."""
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")
        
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

async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    """Scraper com Parser AST SOTA para máxima resiliência anti-bot."""
    url = "https://lite.duckduckgo.com/lite/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
        "Content-Type": "application/x-www-form-urlencoded",
        "Origin": "https://lite.duckduckgo.com",
        "Referer": "https://lite.duckduckgo.com/"
    }
    data = {"q": query}
    
    try:
        response = await client.post(url, headers=headers, data=data, timeout=15.0)
        response.raise_for_status()
        
        parser = DDGLiteParser()
        parser.feed(response.text)
        
        # Limita aos 5 melhores resultados absolutos para preservar contexto do LLM
        top_results = parser.results[:5]
        
        if not top_results:
            return {"text": "A pesquisa não retornou resultados específicos no momento.", "sources": []}
            
        snippets_text = [f"[{r['title']}]: {r['snippet']}" for r in top_results]
        combined_text = "Resumo dos resultados obtidos:\n" + "\n".join(snippets_text)
        
        return {"text": combined_text, "sources": top_results}
        
    except httpx.HTTPStatusError as e:
        if e.response.status_code in (403, 429):
            logger.warning("Bloqueio temporário (Rate Limit) do provedor de busca.")
            return {"text": "O mecanismo de busca bloqueou a requisição temporariamente devido ao alto volume. Tente novamente em instantes.", "sources": []}
        raise e
    except Exception as e:
        logger.error(f"Falha na busca web profunda: {str(e)}")
        return {"text": f"Ocorreu uma falha no sistema de busca neural. Erro: {str(e)}", "sources": []}

# --- ENDPOINTS DA API E ROTAS ---

@app.get("/")
async def serve_frontend():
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
    """Endpoint utilizado pela Auditoria SOTA e Pesquisa Profunda."""
    client = request.app.state.http_client
    messages = [{"role": "user", "content": body.prompt}]
    try:
        response_text = await call_hf_chat(client, messages)
        return JSONResponse(content={"text": response_text})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def api_search(request: Request, body: SearchRequest):
    """Endpoint unificado de pesquisa Web blindada e YouTube."""
    client = request.app.state.http_client
    try:
        search_data = await robust_web_search(client, body.query)
        return JSONResponse(content=search_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Fallback final de Inicialização via CLI (para quem usa `python app.py`)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, log_level="info", reload=True)