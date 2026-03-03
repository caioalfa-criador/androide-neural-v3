import os
import json
import base64
import asyncio
import re
import logging
import random
from typing import List, Dict, Any, Optional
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
# Formato de log estruturado para ambientes de produção (Kaggle/Enterprise)
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
logger = logging.getLogger("AndroideNeural")

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_API = "https://router.huggingface.co"
HF_INFERENCE = "https://api-inference.huggingface.co"

# Dicionário de Modelos Atualizado (SOTA)
MODELS = {
    # 32B garante o melhor balanço entre Raciocínio Profundo, JSON estrito e Baixa Latência
    "chat": "Qwen/Qwen2.5-32B-Instruct", 
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    "image": "black-forest-labs/FLUX.1-schnell",
}

# --- LIFESPAN E CONNECTION POOLING (ALTA CONCORRÊNCIA) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia o ciclo de vida do pool de conexões HTTPX com Timeouts granulares."""
    limits = httpx.Limits(max_keepalive_connections=100, max_connections=200)
    # Timeout granular: 10s para conectar, 120s para o LLM gerar a resposta
    timeout = httpx.Timeout(120.0, connect=10.0)
    
    app.state.http_client = httpx.AsyncClient(
        timeout=timeout, 
        limits=limits,
        # HTTP/2 ativado pode melhorar o multiplexing se o roteador HF suportar
        http2=True 
    )
    logger.info("HTTPX AsyncClient pool inicializado com sucesso.")
    yield
    await app.state.http_client.aclose()
    logger.info("HTTPX AsyncClient pool encerrado de forma limpa.")

app = FastAPI(title="Androide Neural Backend Enterprise", lifespan=lifespan)

# CORS permissivo (Ajustar allow_origins em ambiente de produção rigoroso)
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
    text: str = Field(..., min_length=1, description="Texto de entrada do usuário")
    history: List[Message] = Field(default_factory=list, description="Histórico da conversa")
    mode: str = Field(default="chat", description="Modo de operação do androide")

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)

class ImageGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class ImageVisionRequest(BaseModel):
    prompt: str = Field(default="Descreva esta imagem em português.")
    image: str = Field(..., description="Base64 da imagem")

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)

class SynthesizePromptRequest(BaseModel):
    text: str = Field(..., min_length=1)
    history: List[Message] = Field(default_factory=list)

class VideoSearchRequest(BaseModel):
    text: str = Field(..., min_length=1)

# --- FUNÇÕES CORE E DE INFRAESTRUTURA ---
def get_client() -> httpx.AsyncClient:
    return app.state.http_client

async def hf_chat(client: httpx.AsyncClient, messages: List[Dict[str, str]], model: Optional[str] = None, max_tokens: int = 2048, temperature: float = 0.7) -> str:
    """
    Comunica com a API da Hugging Face com tratamento de erros corporativo,
    incluindo Exponential Backoff com Jitter.
    """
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
            
            # Tratamento de Fila/Aquecimento do Modelo (Cold Start)
            if resp.status_code == 503:
                wait = resp.json().get("estimated_time", 15)
                logger.warning(f"[HF CHAT] Cold start do modelo. Aguardando {wait}s... (Tentativa {attempt+1}/{max_retries})")
                await asyncio.sleep(wait)
                continue
            
            # Rate Limit com Jitter (Prevenção de Thundering Herd)
            if resp.status_code == 429:
                sleep_time = (2 ** attempt) + random.uniform(0, 1)
                logger.warning(f"[HF CHAT] Limite de requisições excedido. Backoff de {sleep_time:.2f}s...")
                await asyncio.sleep(sleep_time)
                continue
            
            # Captura de erros de sintaxe ou modelo inexistente (400, 401, 404)
            if not resp.is_success:
                error_msg = resp.text
                logger.error(f"[HF CHAT API ERROR] Status: {resp.status_code}, Payload: {payload}, Resposta: {error_msg}")
                raise HTTPException(status_code=resp.status_code, detail=f"Erro da Hugging Face: {error_msg}")
                
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if content:
                return content
            raise ValueError(f"A API retornou um formato inesperado: {data}")
            
        except httpx.TimeoutException:
            logger.error(f"[HF CHAT TIMEOUT] Tempo limite esgotado na tentativa {attempt + 1}.")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=504, detail="Tempo limite de conexão esgotado aguardando o modelo.")
        except httpx.RequestError as exc:
            logger.error(f"[HF CHAT NETWORK ERROR] Erro de rede: {exc}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=502, detail="Falha na rede ao comunicar com a Hugging Face.")
                
    raise HTTPException(status_code=500, detail="Número máximo de tentativas excedido.")

def extract_json(text: str) -> dict:
    """Extrai blocos JSON de uma resposta de texto de forma robusta e resistente a quebras de formatação."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Busca por blocos Markdown de código JSON (Regex corrigido e estável)
    m_code_block = re.search(r'`{3}(?:json)?\s*([\s\S]*?)`{3}', text)
    if m_code_block:
        try:
            return json.loads(m_code_block.group(1).strip())
        except json.JSONDecodeError:
            pass
            
    # Último recurso: Busca qualquer coisa que pareça um objeto JSON
    m_braces = re.search(r'\{[\s\S]*\}', text)
    if m_braces:
        try:
            return json.loads(m_braces.group(0))
        except json.JSONDecodeError:
            pass
            
    logger.warning(f"[JSON PARSE WARNING] Falha ao extrair JSON estruturado da resposta: {text[:100]}...")
    return {"text": text, "emotion": "neutral", "suggested_prompts": []}

# --- ROTAS DA API ---
@app.get("/")
async def serve_index():
    p = static_dir / "index.html"
    if p.exists():
        return FileResponse(str(p))
    return JSONResponse({"error": "Interface frontend (index.html) não encontrada."}, status_code=404)

@app.get("/api/health")
async def health():
    return {
        "status": "online",
        "token_set": bool(HF_TOKEN),
        "models_configured": MODELS,
        "server_time": datetime.now().isoformat(),
    }

@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    client = get_client()
    modo = (
        "Respostas EXTREMAMENTE curtas. Sem markdown e diretas ao ponto."
        if req.mode == "live_conversation"
        else "Use formatação Markdown quando apropriado para organizar dados complexos."
    )
    now = datetime.now().strftime("%A, %d de %B de %Y às %H:%M:%S")
    
    # System prompt rigoroso para forçar a saída no padrão do frontend
    sys_prompt = (
        f"Você é um androide neural avançado. Data atual: {now}. "
        f"Personalidade: analítica, precisa, extremamente profissional e formal. {modo}\n"
        'Você DEVE responder ESTRITAMENTE em formato JSON válido, sem texto adicional fora do bloco JSON. '
        'Estrutura exigida: {"text": "sua resposta aqui", "emotion": "neutral", "suggested_prompts": ["pergunta 1", "pergunta 2"]}\n'
        'As emoções suportadas são exclusivamente: neutral, happy, sad, angry, surprised, thinking.'
    )
    
    messages = [{"role": "system", "content": sys_prompt}]
    for msg in req.history[-10:]:
        role = "assistant" if msg.role == "model" else "user"
        messages.append({"role": role, "content": msg.content})
    messages.append({"role": "user", "content": req.text})
    
    try:
        raw = await hf_chat(client, messages, temperature=0.6) # Temp ligeiramente menor para JSON mais determinístico
        parsed = extract_json(raw)
        return {
            "text": parsed.get("text", raw),
            "emotion": parsed.get("emotion", "neutral"),
            "suggested_prompts": parsed.get("suggested_prompts", []),
        }
    except HTTPException as he:
        logger.error(f"[CHAT ENDPOINT HTTP ERROR] {he.detail}")
        return JSONResponse(
            content={"text": f"Ocorreu um erro na conexão com a infraestrutura Neural (HF): {he.detail}", "emotion": "sad", "suggested_prompts": []}, 
            status_code=he.status_code
        )
    except Exception as e:
        logger.exception("[CHAT ENDPOINT INTERNAL ERROR] Erro não mapeado.")
        return JSONResponse(
            content={"text": f"Falha interna catastrófica no processamento: {str(e)}", "emotion": "sad", "suggested_prompts": []}, 
            status_code=500
        )

@app.post("/api/search")
async def api_search(req: SearchRequest):
    client = get_client()
    search_context, sources = "", []
    
    # Headers para evitar bloqueio pelo DDG por falta de User-Agent
    ddg_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AndroideNeural/1.0"}
    
    try:
        resp = await client.get(
            "https://api.duckduckgo.com/", 
            params={"q": req.query, "format": "json", "no_redirect": "1"}, 
            headers=ddg_headers,
            timeout=10.0
        )
        resp.raise_for_status()
        data = resp.json()
        
        if data.get("Abstract"):
            search_context = data["Abstract"]
            sources.append({"uri": data.get("AbstractURL", ""), "title": data.get("AbstractSource", "Fonte Principal")})
            
        for t in (data.get("RelatedTopics") or [])[:5]:
            if isinstance(t, dict) and t.get("Text"):
                search_context += f"\n- {t['Text']}"
                if t.get("FirstURL"):
                    sources.append({"uri": t["FirstURL"], "title": t["Text"][:60]})
    except Exception as e:
        logger.warning(f"[DDG SEARCH ERROR] Falha na busca externa: {e}")

    now = datetime.now().strftime("%A, %d de %B de %Y às %H:%M:%S")
    sys_prompt = (
        f"Você é um assistente de pesquisa acoplado ao Androide Neural.\n"
        f"Sintetize uma resposta factual e direta baseada neste contexto web extraído da internet:\n"
        f"--- CONTEXTO ---\n{search_context}\n----------------\n"
        f"Se o contexto estiver vazio ou não responder à pergunta, responda usando seu próprio conhecimento."
        if search_context
        else "Assistente de pesquisa ativo. Responda factualmente à pergunta do usuário."
    )
    
    try:
        text = await hf_chat(client, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Data: {now}\n\nConsulta: {req.query}"}], temperature=0.3)
        return {"text": text, "sources": sources}
    except HTTPException as he:
        return JSONResponse(content={"text": f"Falha na IA durante a síntese: {he.detail}", "sources": sources}, status_code=he.status_code)
    except Exception as e:
        return JSONResponse(content={"text": f"Falha interna na rota de pesquisa: {str(e)}", "sources": sources}, status_code=500)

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
            
            if not resp.is_success:
                raise HTTPException(status_code=resp.status_code, detail=resp.text)
                
            b64_img = base64.b64encode(resp.content).decode()
            return {"image": f"data:image/png;base64,{b64_img}"}
            
        except httpx.RequestError as exc:
            logger.error(f"[IMAGE GEN NETWORK ERROR] Tentativa {attempt+1}: {exc}")
            if attempt == 2:
                raise HTTPException(status_code=502, detail="Falha de rede ao contatar gerador de imagens.")
        except HTTPException as he:
            if attempt == 2:
                raise he

@app.post("/api/image/vision")
async def api_image_vision(req: ImageVisionRequest):
    client = get_client()
    # Limpa o cabeçalho base64 caso tenha sido enviado pelo frontend
    image_b64 = req.image.split(",")[1] if "," in req.image else req.image
    url = f"{HF_INFERENCE}/models/{MODELS['vision']}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    
    try:
        resp = await client.post(url, json={"inputs": {"image": image_b64, "question": req.prompt}}, headers=headers)
        
        if resp.status_code == 503:
            raise HTTPException(status_code=503, detail="Modelo de visão computacional em aquecimento (Cold Start). Tente novamente em 30 segundos.")
            
        if not resp.is_success:
            raise HTTPException(status_code=resp.status_code, detail=f"Erro da API de Visão: {resp.text}")
            
        data = resp.json()
        
        # Tratamento SOTA para os diferentes formatos de retorno da Inference API
        if isinstance(data, str):
            text_result = data
        elif isinstance(data, list) and data:
            text_result = data[0].get("generated_text") or data[0].get("answer", str(data))
        elif isinstance(data, dict):
            text_result = data.get("generated_text", str(data))
        else:
            text_result = str(data)[:500]
            
        return {"text": text_result}
    except httpx.RequestError as e:
        logger.error(f"[VISION NETWORK ERROR] {e}")
        raise HTTPException(status_code=502, detail="Tempo limite ou falha de rede na visão computacional.")

@app.post("/api/generate")
async def api_generate(req: GenerateRequest):
    client = get_client()
    try:
        text = await hf_chat(client, [{"role": "user", "content": req.prompt}], temperature=0.7)
        return {"text": text}
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/synthesize-prompt")
async def api_synthesize_prompt(req: SynthesizePromptRequest):
    client = get_client()
    hist = "\n".join(f"{m.role}: {m.content}" for m in req.history[-6:])
    messages = [
        {"role": "system", "content": 'Create a concise, highly detailed image generation prompt in English based on the context. Return ONLY valid JSON: {"prompt":"..."}'},
        {"role": "user", "content": f'History:\n{hist}\n\nRequest: "{req.text}"'},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.6)
        parsed = extract_json(raw)
        return {"prompt": parsed.get("prompt", req.text)}
    except Exception as e:
        logger.error(f"[PROMPT SYNTH ERROR] Falha na síntese: {e}")
        # Retorna o texto original como fallback para não quebrar o fluxo do usuário
        return {"prompt": req.text}

@app.post("/api/video-search")
async def api_video_search(req: VideoSearchRequest):
    client = get_client()
    messages = [
        {"role": "system", "content": 'Você é um assistente de busca. Encontre ou deduza o contexto de vídeo no YouTube. Responda ESTRITAMENTE em JSON: {"videoId":"ID_AQUI","title":"TITULO","summary":"RESUMO"}'},
        {"role": "user", "content": req.text},
    ]
    try:
        raw = await hf_chat(client, messages, temperature=0.3) # Baixa temperatura para extração de dados
        return extract_json(raw)
    except HTTPException as he:
        raise he
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

if __name__ == "__main__":
    import uvicorn
    # Log_level 'info' é essencial em produção para monitorar o connection pool
    uvicorn.run(app, host="0.0.0.0", port=7860, log_level="info")


