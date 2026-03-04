import os
import asyncio
import logging
import urllib.parse
import re
import time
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
# LOGGING
# ───────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_BASE = "https://router.huggingface.co"  # ✅ NOVO ENDPOINT OFICIAL

MODELS = {
    "chat": os.environ.get("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
}

# ───────────────────────────────────────────────────────────────────────────────
# TUNING PARA HF FREE
# ───────────────────────────────────────────────────────────────────────────────
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "5"))          # 4~6 é o sweet spot no free
HF_MAX_RETRIES = int(os.environ.get("HF_MAX_RETRIES", "7"))            # segura cold start e rate limit
HF_BACKOFF_BASE = float(os.environ.get("HF_BACKOFF_BASE", "1.6"))      # exponencial “lento” (free)
HF_TIMEOUT_TOTAL = float(os.environ.get("HF_TIMEOUT_TOTAL", "140.0"))  # Qwen 7B pode demorar
HF_TIMEOUT_CONNECT = float(os.environ.get("HF_TIMEOUT_CONNECT", "10.0"))

# Rate limit simples em memória (por IP)
RL_WINDOW_SEC = int(os.environ.get("RL_WINDOW_SEC", "25"))
RL_MAX_REQ = int(os.environ.get("RL_MAX_REQ", "35"))
_rl_state: Dict[str, List[float]] = {}

# CORS configurável
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").strip()
if CORS_ORIGINS == "*":
    allow_origins = ["*"]
else:
    allow_origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]

# ───────────────────────────────────────────────────────────────────────────────
# FASTAPI LIFESPAN
# ───────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=40)
    timeout = httpx.Timeout(HF_TIMEOUT_TOTAL, connect=HF_TIMEOUT_CONNECT)
    app.state.http_client = httpx.AsyncClient(timeout=timeout, limits=limits)
    app.state.hf_sem = asyncio.Semaphore(MAX_CONCURRENCY)
    logger.info("HTTPX AsyncClient + Semáforo inicializados.")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTPX AsyncClient encerrado com sucesso.")

app = FastAPI(title="Androide Neural Backend (Enterprise SOTA)", lifespan=lifespan)

app.add_middleware(
    CORSMIDDLEWARE := CORSMiddleware,
    allow_origins=allow_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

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
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit excedido. Tente novamente em alguns segundos. (janela={RL_WINDOW_SEC}s)"
        )
    arr.append(now)
    _rl_state[ip] = arr

def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    allowed = {"system", "user", "assistant"}
    out: List[Dict[str, str]] = []
    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role in {"model", "bot"}:
            role = "assistant"
        if role not in allowed:
            role = "user"
        out.append({"role": role, "content": content})
    return out

def _messages_to_prompt(messages: List[Dict[str, str]]) -> str:
    # Prompt universal pro HF classic
    parts = []
    for m in messages:
        r = m["role"]
        c = m["content"]
        if r == "system":
            parts.append(f"[SYSTEM]\n{c}")
        elif r == "user":
            parts.append(f"[USER]\n{c}")
        else:
            parts.append(f"[ASSISTANT]\n{c}")
    return "\n\n".join(parts) + "\n\n[ASSISTANT]\n"

async def _hf_request_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: Dict[str, str],
    json_payload: Optional[Dict[str, Any]] = None,
    data_payload: Any = None,
    max_retries: int = HF_MAX_RETRIES,
) -> httpx.Response:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.request(method, url, headers=headers, json=json_payload, data=data_payload)

            # Retentáveis típicos no HF free:
            if resp.status_code in (429, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        sleep_s = float(retry_after)
                    except Exception:
                        sleep_s = (HF_BACKOFF_BASE ** (attempt - 1)) + (0.07 * attempt)
                else:
                    sleep_s = (HF_BACKOFF_BASE ** (attempt - 1)) + (0.07 * attempt)

                logger.warning(f"HF temporário {resp.status_code} | tentativa {attempt}/{max_retries} | sleep {sleep_s:.2f}s")
                await asyncio.sleep(sleep_s)
                continue

            # Erros permanentes (400/401/403/404 etc)
            resp.raise_for_status()
            return resp

        except httpx.HTTPStatusError as e:
            # 4xx/5xx não retentável (exceto já tratado acima)
            body = ""
            try:
                body = e.response.text[:1200]
            except Exception:
                body = "<no-body>"
            logger.error(f"HF HTTP {e.response.status_code}: {body}")
            raise

        except Exception as e:
            last_err = e
            sleep_s = (HF_BACKOFF_BASE ** (attempt - 1)) + (0.07 * attempt)
            logger.warning(f"HF falha de rede/inesperada: {e} | tentativa {attempt}/{max_retries} | sleep {sleep_s:.2f}s")
            await asyncio.sleep(sleep_s)

    raise Exception(f"Falha após {max_retries} tentativas. Último erro: {last_err}")

# ───────────────────────────────────────────────────────────────────────────────
# HF CHAT (OpenAI-like + fallback HF classic)
# ───────────────────────────────────────────────────────────────────────────────
async def call_hf_chat(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    messages: List[Dict[str, str]],
    max_tokens: int = 768
) -> str:
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }

    messages = _normalize_messages(messages)

    # A) OpenAI-like (quando suportado via router)
    url_openai_like = f"{HF_BASE}/models/{MODELS['chat']}/v1/chat/completions"
    payload_openai_like = {
        # NÃO mandar "model" aqui evita 400 em alguns gateways
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
    }

    # B) HF classic (compatibilidade máxima)
    url_hf_classic = f"{HF_BASE}/models/{MODELS['chat']}"
    prompt = _messages_to_prompt(messages)
    payload_hf_classic = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            "return_full_text": False,
        },
        "options": {
            "wait_for_model": True
        }
    }

    async with sem:
        # 1) tenta OpenAI-like
        try:
            resp = await _hf_request_with_retries(
                client, "POST", url_openai_like, headers, json_payload=payload_openai_like
            )
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"OpenAI-like falhou, fallback para HF classic. Motivo: {e}")

        # 2) fallback classic
        resp2 = await _hf_request_with_retries(
            client, "POST", url_hf_classic, headers, json_payload=payload_hf_classic
        )
        data2 = resp2.json()

        # formatos comuns do HF classic
        if isinstance(data2, list) and data2 and isinstance(data2[0], dict):
            return str(data2[0].get("generated_text", "")).strip()
        if isinstance(data2, dict) and "generated_text" in data2:
            return str(data2["generated_text"]).strip()

        # fallback final
        return str(data2).strip()

# ───────────────────────────────────────────────────────────────────────────────
# WEB SEARCH (DDG + Wikipedia fallback)
# ───────────────────────────────────────────────────────────────────────────────
async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120 Safari/537.36"
        )
    }

    sources: List[Dict[str, str]] = []
    snippets_text: List[str] = []

    # Camada 1: DDG HTML (pode bloquear no HF)
    try:
        ddg_url = "https://html.duckduckgo.com/html/"
        resp = await client.post(ddg_url, headers=headers, data={"q": query}, timeout=10.0)
        if resp.status_code == 200:
            html = resp.text

            # Title/Link
            results = list(re.finditer(
                r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                html, re.IGNORECASE | re.DOTALL
            ))

            for m in results[:5]:
                link = m.group(1)
                title = re.sub(r"<[^>]+>", "", m.group(2)).strip()

                # snippet próximo do resultado
                tail = html[m.end(): m.end() + 2000]
                sn = re.search(
                    r'(<a[^>]+class="result__snippet[^"]*"[^>]*>.*?</a>|<div[^>]+class="result__snippet[^"]*"[^>]*>.*?</div>)',
                    tail, re.IGNORECASE | re.DOTALL
                )
                snippet = re.sub(r"<[^>]+>", "", sn.group(1)).strip() if sn else ""

                sources.append({"title": title, "uri": link, "snippet": snippet})
                snippets_text.append(f"[{title}]: {snippet}")
    except Exception as e:
        logger.warning(f"DuckDuckGo falhou/bloqueou: {e}")

    # Camada 2: Wikipedia (estável)
    if not sources:
        logger.info("Fallback Wikipedia API...")
        try:
            wiki_url = (
                "https://pt.wikipedia.org/w/api.php?"
                f"action=query&list=search&srsearch={urllib.parse.quote(query)}&utf8=&format=json"
            )
            wiki_res = await client.get(wiki_url, headers=headers, timeout=10.0)
            if wiki_res.status_code == 200:
                results = wiki_res.json().get("query", {}).get("search", [])
                for r in results[:5]:
                    title = r.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", r.get("snippet", ""))
                    link = f"https://pt.wikipedia.org/wiki/{urllib.parse.quote(title)}"
                    sources.append({"title": title, "uri": link, "snippet": snippet})
                    snippets_text.append(f"[{title}]: {snippet}")
        except Exception as e:
            logger.error(f"Fallback Wikipedia falhou: {e}")

    if not sources:
        return {"text": "Nenhuma fonte retornou resultados (bloqueio/rede).", "sources": []}

    combined_text = "Resumo dos resultados obtidos:\n" + "\n".join(snippets_text)
    return {"text": combined_text, "sources": sources}

# ───────────────────────────────────────────────────────────────────────────────
# ROTAS
# ───────────────────────────────────────────────────────────────────────────────
@app.get("/")
async def serve_frontend():
    static_dir = Path(__file__).parent / "static"
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(
        content="<h1>Interface Não Encontrada</h1><p>Coloque <code>index.html</code> em <code>static/</code>.</p>",
        status_code=404
    )

static_dir_path = Path(__file__).parent / "static"
if static_dir_path.exists():
    app.mount("/static", StaticFiles(directory=static_dir_path), name="static")

@app.get("/api/health")
async def health_check():
    return {
        "status": "online",
        "models": MODELS,
        "hf_base": HF_BASE,
        "max_concurrency": MAX_CONCURRENCY,
        "rate_limit": {"window_sec": RL_WINDOW_SEC, "max_req": RL_MAX_REQ},
        "cors": allow_origins,
    }

@app.post("/api/chat")
async def api_chat(request: Request, body: ChatRequest):
    ip = request.client.host if request.client else "unknown"
    _rate_limit(ip)

    client: httpx.AsyncClient = request.app.state.http_client
    sem: asyncio.Semaphore = request.app.state.hf_sem

    formatted_messages: List[Dict[str, str]] = [{
        "role": "system",
        "content": (
            "Você é um Androide Neural avançado, conciso e sério. "
            "Responda de forma objetiva, científica e precisa. "
            "Sem floreios e sem emojis em excesso."
        )
    }]

    for msg in body.history:
        role = (msg.role or "user").strip().lower()
        if role == "model":
            role = "assistant"
        if role not in {"system", "user", "assistant"}:
            role = "user"
        formatted_messages.append({"role": role, "content": msg.content})

    formatted_messages.append({"role": "user", "content": body.text})

    try:
        response_text = await call_hf_chat(client, sem, formatted_messages, max_tokens=768)

        # heurística simples de emoção (mantive do seu estilo)
        emotion = "neutral"
        lower = response_text.lower()
        if any(w in lower for w in ["infelizmente", "desculpe", "erro", "falha"]):
            emotion = "sad"
        elif any(w in lower for w in ["excelente", "sucesso", "concluído", "ótimo"]):
            emotion = "happy"
        elif any(w in lower for w in ["analisando", "calculando", "processando", "avaliando"]):
            emotion = "thinking"

        suggestions = []
        if "?" in response_text:
            suggestions.append("Pode explicar com mais detalhes?")
        suggestions.append("Continue a elaboração.")

        return JSONResponse(content={
            "text": response_text,
            "emotion": emotion,
            "suggested_prompts": suggestions
        })

    except httpx.HTTPStatusError as e:
        # devolve status real + corpo pra UI mostrar (teu HTML captura)
        body_text = ""
        try:
            body_text = e.response.text
        except Exception:
            body_text = ""
        raise HTTPException(status_code=e.response.status_code, detail=body_text[:1500] or "Erro HTTP na Hugging Face Router")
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
        body_text = ""
        try:
            body_text = e.response.text
        except Exception:
            body_text = ""
        raise HTTPException(status_code=e.response.status_code, detail=body_text[:1500] or "Erro HTTP na Hugging Face Router")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/search")
async def api_search(request: Request, body: SearchRequest):
    ip = request.client.host if request.client else "unknown"
    _rate_limit(ip)

    client: httpx.AsyncClient = request.app.state.http_client
    try:
        search_data = await robust_web_search(client, body.query)
        return JSONResponse(content=search_data)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    reload_flag = os.environ.get("UVICORN_RELOAD", "0").strip() == "1"
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info", reload=reload_flag)