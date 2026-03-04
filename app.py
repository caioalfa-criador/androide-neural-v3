import os
import asyncio
import logging
import urllib.parse
import re
import time
from typing import List, Dict, Any
from pathlib import Path
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# --- CONFIGURAÇÃO E LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

# --- MODELOS ---
MODELS = {
    "chat": os.environ.get("HF_CHAT_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
}

# --- CORS (evita ficar 100% aberto por padrão) ---
# Para permitir tudo: CORS_ORIGINS="*"
# Para permitir lista: CORS_ORIGINS="https://site1.com,https://site2.com"
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").strip()
if CORS_ORIGINS == "*":
    allow_origins = ["*"]
else:
    allow_origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]

# --- LIMITES PARA HF GRÁTIS ---
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "6"))  # seguro no grátis
HF_MAX_RETRIES = int(os.environ.get("HF_MAX_RETRIES", "6"))
HF_BASE_BACKOFF = float(os.environ.get("HF_BASE_BACKOFF", "1.5"))
HF_TIMEOUT_TOTAL = float(os.environ.get("HF_TIMEOUT_TOTAL", "120.0"))
HF_TIMEOUT_CONNECT = float(os.environ.get("HF_TIMEOUT_CONNECT", "10.0"))

# --- Rate limit simples (em memória) para evitar abuso ---
# Regras por IP: N req por janela
RL_WINDOW_SEC = int(os.environ.get("RL_WINDOW_SEC", "20"))
RL_MAX_REQ = int(os.environ.get("RL_MAX_REQ", "30"))
_rl_state: Dict[str, List[float]] = {}  # ip -> timestamps


def _rate_limit(ip: str):
    now = time.time()
    arr = _rl_state.get(ip, [])
    # remove fora da janela
    arr = [t for t in arr if (now - t) <= RL_WINDOW_SEC]
    if len(arr) >= RL_MAX_REQ:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit excedido. Tente novamente em alguns segundos. (janela={RL_WINDOW_SEC}s)"
        )
    arr.append(now)
    _rl_state[ip] = arr


# --- LIFESPAN E CONNECTION POOLING ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    # No grátis, não vale exagerar em conexões
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=40)
    timeout = httpx.Timeout(HF_TIMEOUT_TOTAL, connect=HF_TIMEOUT_CONNECT)
    app.state.http_client = httpx.AsyncClient(timeout=timeout, limits=limits)
    app.state.hf_sem = asyncio.Semaphore(MAX_CONCURRENCY)
    logger.info("HTTPX AsyncClient + Semáforo inicializados.")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTPX AsyncClient pool encerrado com sucesso.")


app = FastAPI(title="Androide Neural Backend Enterprise", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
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


# --- HELPERS HF ---
def _normalize_messages(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Normaliza roles para um conjunto compatível com OpenAI-like."""
    allowed = {"system", "user", "assistant"}
    out = []
    for m in messages:
        role = (m.get("role") or "user").strip().lower()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role not in allowed:
            # muita UI manda "model"; outras mandam "bot"
            if role in {"model", "bot"}:
                role = "assistant"
            else:
                role = "user"
        out.append({"role": role, "content": content})
    return out


async def _hf_request_with_retries(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    headers: Dict[str, str],
    json_payload: Dict[str, Any] | None = None,
    data_payload: Any | None = None,
    max_retries: int = HF_MAX_RETRIES,
):
    """
    Retry robusto p/ HF grátis: 503/504/429 comuns.
    Respeita Retry-After quando presente.
    """
    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = await client.request(method, url, headers=headers, json=json_payload, data=data_payload)
            # Alguns 5xx/429 devem retentar
            if resp.status_code in (429, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    sleep_s = float(retry_after)
                else:
                    # backoff exponencial com jitter simples
                    sleep_s = (HF_BASE_BACKOFF ** (attempt - 1)) + (0.05 * attempt)
                logger.warning(f"HF temporário {resp.status_code}. Tentativa {attempt}/{max_retries}. Sleep {sleep_s:.2f}s")
                await asyncio.sleep(sleep_s)
                continue

            resp.raise_for_status()
            return resp
        except httpx.HTTPStatusError as e:
            last_exc = e
            logger.error(f"HF HTTPStatusError {e.response.status_code}: {e.response.text[:500]}")
            raise
        except Exception as e:
            last_exc = e
            sleep_s = (HF_BASE_BACKOFF ** (attempt - 1)) + (0.05 * attempt)
            logger.warning(f"HF falha de rede/inesperada: {e}. Tentativa {attempt}/{max_retries}. Sleep {sleep_s:.2f}s")
            await asyncio.sleep(sleep_s)

    raise Exception(f"Falha após {max_retries} tentativas. Último erro: {last_exc}")


async def call_hf_chat(client: httpx.AsyncClient, sem: asyncio.Semaphore, messages: List[Dict[str, str]], max_tokens: int = 512) -> str:
    """
    Estratégia dupla:
    A) Tenta OpenAI-like: /v1/chat/completions
    B) Fallback HF classic: /models/{id} com inputs + parameters

    Isso cobre a maioria dos casos no modo gratuito.
    """
    if not HF_TOKEN:
        raise ValueError("HF_TOKEN não configurado no ambiente.")

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }

    messages = _normalize_messages(messages)

    # A) OpenAI-like (quando disponível)
    url_openai_like = f"https://api-inference.huggingface.co/models/{MODELS['chat']}/v1/chat/completions"
    payload_openai_like = {
        # Em alguns gateways, mandar "model" dá ruim; aqui deixamos só se você quiser forçar:
        # "model": MODELS["chat"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.9,
    }

    # B) HF classic
    url_hf_classic = f"https://api-inference.huggingface.co/models/{MODELS['chat']}"
    # Converte messages em prompt simples (compatibilidade universal)
    prompt_lines = []
    for m in messages:
        r = m["role"]
        c = m["content"]
        if r == "system":
            prompt_lines.append(f"[SYSTEM]\n{c}")
        elif r == "user":
            prompt_lines.append(f"[USER]\n{c}")
        else:
            prompt_lines.append(f"[ASSISTANT]\n{c}")
    prompt = "\n\n".join(prompt_lines) + "\n\n[ASSISTANT]\n"

    payload_hf_classic = {
        "inputs": prompt,
        "parameters": {
            # HF classic usa max_new_tokens
            "max_new_tokens": max_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            "return_full_text": False,
        },
        "options": {
            # reduz 503 de cold start, mas no grátis ainda pode ocorrer
            "wait_for_model": True
        }
    }

    async with sem:
        # 1) tenta OpenAI-like
        try:
            resp = await _hf_request_with_retries(client, "POST", url_openai_like, headers, json_payload=payload_openai_like)
            data = resp.json()
            # formato OpenAI-like
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"OpenAI-like falhou, usando fallback HF classic. Motivo: {e}")

        # 2) fallback HF classic
        resp2 = await _hf_request_with_retries(client, "POST", url_hf_classic, headers, json_payload=payload_hf_classic)
        data2 = resp2.json()

        # HF classic pode retornar:
        # - list[{"generated_text": "..."}]
        # - {"generated_text": "..."} (varia)
        if isinstance(data2, list) and data2 and isinstance(data2[0], dict):
            gen = data2[0].get("generated_text", "")
            return str(gen).strip()
        if isinstance(data2, dict) and "generated_text" in data2:
            return str(data2["generated_text"]).strip()

        # Alguns modelos retornam outra estrutura
        return str(data2).strip()


# --- BUSCA WEB ROBUSTA ---
async def robust_web_search(client: httpx.AsyncClient, query: str) -> Dict[str, Any]:
    """
    No HF grátis, DDG costuma bloquear. Mantemos:
    - Tentativa DDG (com parser ajustado)
    - Fallback Wikipedia (muito mais estável)
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
    }

    sources = []
    snippets_text = []

    # Camada 1: DuckDuckGo HTML
    try:
        ddg_url = "https://html.duckduckgo.com/html/"
        resp = await client.post(ddg_url, headers=headers, data={"q": query})
        if resp.status_code == 200:
            html = resp.text

            # cada resultado costuma ter <a class="result__a" href="...">TITLE</a>
            for m in re.finditer(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL):
                link = m.group(1)
                title_html = m.group(2)
                title = re.sub(r"<[^>]+>", "", title_html).strip()

                # snippet: <a class="result__snippet"...> ou <div class="result__snippet"...>
                snippet = ""
                sn = re.search(
                    r'(<a[^>]+class="result__snippet[^"]*"[^>]*>.*?</a>|<div[^>]+class="result__snippet[^"]*"[^>]*>.*?</div>)',
                    html[m.end(): m.end() + 2000],
                    re.IGNORECASE | re.DOTALL
                )
                if sn:
                    snippet = re.sub(r"<[^>]+>", "", sn.group(1)).strip()

                sources.append({"title": title, "uri": link, "snippet": snippet})
                snippets_text.append(f"[{title}]: {snippet}")

                if len(sources) >= 5:
                    break
        else:
            logger.warning(f"DDG retornou status {resp.status_code}")
    except Exception as e:
        logger.warning(f"DuckDuckGo falhou/bloqueou: {e}")

    # Camada 2: Wikipedia fallback
    if not sources:
        logger.info("Fallback Wikipedia API...")
        try:
            wiki_url = (
                "https://pt.wikipedia.org/w/api.php?"
                f"action=query&list=search&srsearch={urllib.parse.quote(query)}&utf8=&format=json"
            )
            wiki_res = await client.get(wiki_url, headers=headers)
            if wiki_res.status_code == 200:
                results = wiki_res.json().get("query", {}).get("search", [])
                for r in results[:5]:
                    title = r.get("title", "")
                    snippet = re.sub(r"<[^>]+>", "", r.get("snippet", ""))  # remove tags
                    link = f"https://pt.wikipedia.org/wiki/{urllib.parse.quote(title)}"
                    sources.append({"title": title, "uri": link, "snippet": snippet})
                    snippets_text.append(f"[{title}]: {snippet}")
        except Exception as e:
            logger.error(f"Wikipedia fallback falhou: {e}")

    if not sources:
        return {
            "text": "Nenhuma fonte retornou resultados (possível bloqueio/rede).",
            "sources": []
        }

    combined_text = "Resumo dos resultados obtidos:\n" + "\n".join(snippets_text)
    return {"text": combined_text, "sources": sources}


# --- ENDPOINTS ---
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

    formatted_messages = [{
        "role": "system",
        "content": (
            "Você é um Androide Neural avançado, conciso e sério. "
            "Responda de forma objetiva, científica e precisa."
        )
    }]

    # preserva roles quando possível
    for msg in body.history:
        role = (msg.role or "").strip().lower()
        if role == "model":
            role = "assistant"
        if role not in {"system", "user", "assistant"}:
            # fallback seguro
            role = "user"
        formatted_messages.append({"role": role, "content": msg.content})

    formatted_messages.append({"role": "user", "content": body.text})

    try:
        response_text = await call_hf_chat(client, sem, formatted_messages, max_tokens=768)

        # emoção (simples)
        emotion = "neutral"
        lower_resp = response_text.lower()
        if any(w in lower_resp for w in ["infelizmente", "desculpe", "erro"]):
            emotion = "sad"
        elif any(w in lower_resp for w in ["excelente", "sucesso", "concluído"]):
            emotion = "happy"
        elif any(w in lower_resp for w in ["analisando", "calculando", "processando"]):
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
        # devolve status real e um trecho do body pra depurar
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:1000])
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
        raise HTTPException(status_code=e.response.status_code, detail=e.response.text[:1000])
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
    # Em Spaces, geralmente roda sem reload
    reload_flag = os.environ.get("UVICORN_RELOAD", "0").strip() == "1"
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="info", reload=reload_flag)