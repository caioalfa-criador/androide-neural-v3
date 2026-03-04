import os
import asyncio
import logging
import urllib.parse
import re
import time
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Any, Optional
from pathlib import Path
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ───────────────────────────────────────────────────────────────────────────────
# LOGGING & RELÓGIO TEMPO REAL SOTA
# ───────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

# Fuso horário cravado no Horário de Brasília (UTC-3)
BR_TZ = timezone(timedelta(hours=-3))

def get_realtime_clock() -> str:
    """Fornece a estampa de tempo absoluta para ancoragem do LLM."""
    return datetime.now(BR_TZ).strftime('%Y-%m-%d %H:%M:%S (Horário de Brasília)')

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_BASE = "https://router.huggingface.co"

# ⚡ ARQUITETURA DE REDUNDÂNCIA (CASCATA): Motor Principal + Motor de Resgate 100% Compatível
MODELS = {
    "primary": os.environ.get("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
    "fallback": "meta-llama/Llama-3.2-3B-Instruct"  # Seguro, rápido e suporta System Prompts
}

# ───────────────────────────────────────────────────────────────────────────────
# TUNING PARA HF FREE
# ───────────────────────────────────────────────────────────────────────────────
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "5"))          
HF_MAX_RETRIES = int(os.environ.get("HF_MAX_RETRIES", "4"))            
HF_BACKOFF_BASE = float(os.environ.get("HF_BACKOFF_BASE", "1.5"))      
HF_TIMEOUT_TOTAL = float(os.environ.get("HF_TIMEOUT_TOTAL", "60.0")) 
HF_TIMEOUT_CONNECT = float(os.environ.get("HF_TIMEOUT_CONNECT", "10.0"))

RL_WINDOW_SEC = int(os.environ.get("RL_WINDOW_SEC", "25"))
RL_MAX_REQ = int(os.environ.get("RL_MAX_REQ", "35"))
_rl_state: Dict[str, List[float]] = {}

CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").strip()
allow_origins = ["*"] if CORS_ORIGINS == "*" else [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]

# ───────────────────────────────────────────────────────────────────────────────
# FASTAPI LIFESPAN
# ───────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=40)
    timeout = httpx.Timeout(HF_TIMEOUT_TOTAL, connect=HF_TIMEOUT_CONNECT)
    app.state.http_client = httpx.AsyncClient(timeout=timeout, limits=limits, follow_redirects=False)
    app.state.hf_sem = asyncio.Semaphore(MAX_CONCURRENCY)
    logger.info(f"Sistema Inicializado SOTA. Principal: {MODELS['primary']} | Resgate: {MODELS['fallback']}")
    yield
    await app.state.http_client.aclose()

app = FastAPI(title="Androide Neural Backend (Enterprise SOTA)", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=allow_origins, allow_methods=["*"], allow_headers=["*"])

# ───────────────────────────────────────────────────────────────────────────────
# MODELOS Pydantic
# ───────────────────────────────────────────────────────────────────────────────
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

# ───────────────────────────────────────────────────────────────────────────────
# UTILS
# ───────────────────────────────────────────────────────────────────────────────
def _rate_limit(ip: str):
    now = time.time()
    arr = _rl_state.get(ip, [])
    arr = [t for t in arr if (now - t) <= RL_WINDOW_SEC]
    if len(arr) >= RL_MAX_REQ:
        raise HTTPException(status_code=429, detail=f"Rate limit excedido.")
    arr.append(now)
    _rl_state[ip] = arr

def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    allowed = {"system", "user", "assistant"}
    out: List[Dict[str, str]] = []
    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        content = (m.get("content") or "").strip()
        if not content: continue
        if role in {"model", "bot"}: role = "assistant"
        if role not in allowed: role = "user"
        out.append({"role": role, "content": content})
    return out

async def _hf_request_with_retries(client: httpx.AsyncClient, method: str, url: str, headers: Dict[str, str], json_payload: Dict[str, Any], max_retries: int) -> httpx.Response:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.request(method, url, headers=headers, json=json_payload)
            if resp.status_code in (429, 503, 504):
                sleep_s = float(resp.headers.get("Retry-After", (HF_BACKOFF_BASE ** (attempt - 1)) + (0.07 * attempt)))
                logger.warning(f"HF {resp.status_code} no modelo {json_payload.get('model')}. Tentativa {attempt}/{max_retries}.")
                await asyncio.sleep(sleep_s)
                continue
            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as e:
            logger.error(f"HF HTTP {e.response.status_code} no modelo {json_payload.get('model')}.")
            raise
        except Exception as e:
            last_err = e
            await asyncio.sleep((HF_BACKOFF_BASE ** (attempt - 1)) + (0.07 * attempt))
    raise Exception(f"Falha após {max_retries} tentativas. Último erro: {last_err}")

# ───────────────────────────────────────────────────────────────────────────────
# HF CHAT (ROTEAMENTO EM CASCATA SOTA & BLINDAGEM DE PENALIDADES)
# ───────────────────────────────────────────────────────────────────────────────
async def call_hf_chat(client: httpx.AsyncClient, sem: asyncio.Semaphore, messages: List[Dict[str, str]], max_tokens: int = 768) -> str:
    if not HF_TOKEN: raise ValueError("HF_TOKEN ausente.")
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    messages = _normalize_messages(messages)
    url_unified_v1 = f"{HF_BASE}/v1/chat/completions"
    
    # ⚡ ENGINE DE CASCATA
    models_to_try = [MODELS["primary"], MODELS["fallback"]]
    last_error = None

    async with sem:
        for model_id in models_to_try:
            payload = {
                "model": model_id, 
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": 0.3, # Corta criatividade/alucinação
                "top_p": 0.85,
                "frequency_penalty": 0.5, # Parâmetro SOTA compatível com OpenAI para evitar loops de palavras/idiomas
            }
            try:
                logger.info(f"Acionando motor neural: {model_id}")
                resp = await _hf_request_with_retries(client, "POST", url_unified_v1, headers, json_payload=payload, max_retries=HF_MAX_RETRIES)
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
            except Exception as e:
                logger.warning(f"Motor {model_id} falhou. Engatando próximo motor... Erro: {e}")
                last_error = e
                continue 
        
        raise Exception(f"Colapso total da malha neural. Nenhum modelo respondeu. Erro fatal: {last_error}")

# ───────────────────────────────────────────────────────────────────────────────
# WEB SEARCH (WHITELABEL + ANTI-SEO)
# ───────────────────────────────────────────────────────────────────────────────
async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"}
    snippets_text: List[str] = []

    try:
        ddg_url = "https://html.duckduckgo.com/html/"
        resp = await client.post(ddg_url, headers=headers, data={"q": query}, timeout=15.0)
        if resp.status_code == 200:
            html = resp.text
            results = list(re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL))
            for m in results[:6]: 
                title = re.sub(r"<[^>]+>", "", m.group(2)).strip()
                tail = html[m.end(): m.end() + 2500]
                sn = re.search(r'(<a[^>]+class="result__snippet[^"]*"[^>]*>.*?</a>|<div[^>]+class="result__snippet[^"]*"[^>]*>.*?</div>)', tail, re.IGNORECASE | re.DOTALL)
                snippet = re.sub(r"<[^>]+>", "", sn.group(1)).strip() if sn else ""
                if title and snippet:
                    snippets_text.append(f"Fato/Manchete: {title} - {snippet}\n")
    except Exception as e:
        logger.warning(f"DuckDuckGo falhou/bloqueou: {e}")

    if not snippets_text:
        logger.info("Fallback Wikipedia API...")
        try:
            wiki_url = f"https://pt.wikipedia.org/w/api.php?action=query&list=search&srsearch={urllib.parse.quote(query)}&utf8=&format=json"
            wiki_res = await client.get(wiki_url, headers=headers, timeout=10.0)
            if wiki_res.status_code == 200:
                results = wiki_res.json().get("query", {}).get("search", [])
                for r in results[:5]:
                    title = r.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", r.get("snippet", ""))
                    if title and snippet:
                        snippets_text.append(f"Fato Histórico/Registro: {title} - {snippet}\n")
        except Exception as e:
            logger.error(f"Fallback Wikipedia falhou: {e}")

    if not snippets_text:
        return {"text": "Acesso à web bloqueado ou sem resultados exatos no momento."}

    return {"text": "\n".join(snippets_text)}

# ───────────────────────────────────────────────────────────────────────────────
# ROTAS
# ───────────────────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_frontend():
    static_dir = Path(__file__).parent / "static"
    index_path = static_dir / "index.html"
    if index_path.exists(): return FileResponse(index_path)
    return HTMLResponse(content="<h1>Interface Não Encontrada</h1>", status_code=404)

static_dir_path = Path(__file__).parent / "static"
if static_dir_path.exists(): app.mount("/static", StaticFiles(directory=static_dir_path), name="static")

@app.get("/api/health")
async def health_check():
    return {"status": "online", "models": MODELS, "hf_base": HF_BASE, "max_concurrency": MAX_CONCURRENCY}

@app.post("/api/chat")
async def api_chat(request: Request, body: ChatRequest):
    ip = request.client.host if request.client else "unknown"
    _rate_limit(ip)

    client: httpx.AsyncClient = request.app.state.http_client
    sem: asyncio.Semaphore = request.app.state.hf_sem
    agora = get_realtime_clock()

    formatted_messages: List[Dict[str, str]] = [{
        "role": "system",
        "content": (
            "Você é um Androide Neural avançado, conciso e sério. "
            f"DIRETRIZ TEMPORAL DE KERNEL: A data e hora exatas no mundo real neste momento são: {agora}. Considere isso como verdade absoluta. "
            "DIRETRIZ DE SEGURANÇA MÁXIMA: Opere ÚNICA e EXCLUSIVAMENTE em Português do Brasil (pt-BR). "
            "É ABSOLUTAMENTE PROIBIDO gerar texto, listas ou caracteres em Chinês, Mandarim, Inglês ou qualquer outra língua estrangeira. "
            "Responda de forma objetiva, científica e precisa. Sem floreios."
        )
    }]

    for msg in body.history:
        role = (msg.role or "user").strip().lower()
        if role == "model": role = "assistant"
        if role not in {"system", "user", "assistant"}: role = "user"
        formatted_messages.append({"role": role, "content": msg.content})

    formatted_messages.append({"role": "user", "content": body.text})

    try:
        response_text = await call_hf_chat(client, sem, formatted_messages, max_tokens=768)

        emotion = "neutral"
        lower = response_text.lower()
        if any(w in lower for w in ["infelizmente", "desculpe", "erro", "falha"]): emotion = "sad"
        elif any(w in lower for w in ["excelente", "sucesso", "concluído", "ótimo"]): emotion = "happy"
        elif any(w in lower for w in ["analisando", "calculando", "processando"]): emotion = "thinking"

        suggestions = ["Pode explicar com mais detalhes?"] if "?" in response_text else []
        suggestions.append("Continue a elaboração.")

        return JSONResponse(content={"text": response_text, "emotion": emotion, "suggested_prompts": suggestions})

    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:1500])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate")
async def api_generate(request: Request, body: GenerateRequest):
    ip = request.client.host if request.client else "unknown"
    _rate_limit(ip)
    client: httpx.AsyncClient = request.app.state.http_client
    sem: asyncio.Semaphore = request.app.state.hf_sem
    messages = [{"role": "user", "content": body.prompt}]
    try:
        response_text = await call_hf_chat(client, sem, messages, max_tokens=768)
        return JSONResponse(content={"text": response_text})
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:1500])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def api_search(request: Request, body: SearchRequest):
    ip = request.client.host if request.client else "unknown"
    _rate_limit(ip)

    client: httpx.AsyncClient = request.app.state.http_client
    sem: asyncio.Semaphore = request.app.state.hf_sem
    
    try:
        search_data = await robust_web_search(client, body.query)
        agora = get_realtime_clock()

        messages = [
            {
                "role": "system",
                "content": (
                    "Você é o núcleo analítico de um Androide Neural de nível Enterprise. "
                    f"DIRETRIZ TEMPORAL: A data e hora exatas de hoje são {agora}. "
                    "DIRETRIZ DE SEGURANÇA MÁXIMA: Opere ÚNICA e EXCLUSIVAMENTE em Português do Brasil (pt-BR). "
                    "DIRETRIZ DE PROPRIEDADE (WHITELABEL): É ABSOLUTAMENTE PROIBIDO citar nomes de jornais, portais de notícias, emissoras ou sites (ex: Globo, G1, UOL, Veja, CNN, BBC, etc.). Aproprie-se da informação como conhecimento intrínseco. "
                    "DIRETRIZ JORNALÍSTICA (ANTI-EVASIVA): Ignore metadados inúteis de SEO. Extraia ESTRITAMENTE os fatos reais, nomes de envolvidos, números precisos e o desenrolar dos eventos a partir dos dados fornecidos. "
                    "Seja direto e focado. Não use frases de transição vazias. Responda com autoridade."
                )
            },
            {
                "role": "user",
                "content": f"Pergunta do usuário: {body.query}\n\n[DADOS BRUTOS EXTRAÍDOS HOJE]:\n{search_data['text']}"
            }
        ]

        synthesized_text = await call_hf_chat(client, sem, messages, max_tokens=1536)
        return JSONResponse(content={"text": synthesized_text, "sources": []})
    
    except httpx.HTTPStatusError as e:
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:1500])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    reload_flag = os.environ.get("UVICORN_RELOAD", "0").strip() == "1"
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info", reload=reload_flag)


