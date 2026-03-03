import os
import json
import base64
import asyncio
import re
import logging
import random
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

# --- ESTRATÉGIA DE MODELOS DE ALTA DISPONIBILIDADE ---
MODELS = {
    "chat": "Qwen/Qwen2.5-7B-Instruct", 
    "vision": "Qwen/Qwen2.5-VL-7B-Instruct",
    "image_fallback_chain": [
        "runwayml/stable-diffusion-v1-5",      
        "prompthero/openjourney",              
        "CompVis/stable-diffusion-v1-4",       
        "stabilityai/stable-diffusion-2-1"     
    ]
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

# --- WEB SCRAPER SOTA (COM FILTRO HEURÍSTICO) ---
async def fetch_web_search(client: httpx.AsyncClient, query: str) -> Tuple[str, List[Dict[str, str]]]:
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            "Content-Type": "application/x-www-form-urlencoded"
        }
        
        resp = await client.post(
            "https://lite.duckduckgo.com/lite/", 
            data={"q": query}, 
            headers=headers,
            timeout=20.0
        )
        resp.raise_for_status()
        html = resp.text
        
        snippets = re.findall(r'<td class=\'result-snippet\'>(.*?)</td>', html, re.IGNORECASE | re.DOTALL)
        if not snippets:
             snippets = re.findall(r'<a class="result__snippet[^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL)
             
        urls_matches = re.findall(r'<a href="([^"]+)" class=\'result-url\'[^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL)
        
        context = ""
        sources = []
        
        # Filtros rigorosos contra lixo publicitário, cookies e paywalls (Comerciais)
        spam_keywords = [
            "assine", "conteúdo exclusivo", "leia na íntegra", "clique aqui", 
            "direitos reservados", "cookies", "inscreva-se", "newsletter",
            "publicidade", "patrocinado", "acesse o site", "leia mais em",
            "veja fotos", "confira o vídeo", "veja a galeria"
        ]
        
        # Filtros de nomes de veículos
        media_filters = [
            "Globo", "G1", "Estadão", "Folha de S.Paulo", "UOL", "R7", 
            "CNN Brasil", "Jovem Pan", "Veja", "Exame", "InfoMoney", 
            "Terra", "SBT", "Band", "Record", "BBC News Brasil", "Metrópoles"
        ]
        
        valid_facts_count = 0
        
        for i in range(len(snippets)):
            if valid_facts_count >= 10: # Extrai no máximo 10 fatos limpos
                break
                
            clean_snippet = re.sub(r'<[^>]+>', '', snippets[i]).strip()
            clean_snippet = re.sub(r'\s+', ' ', clean_snippet)
            
            # 1. REJEIÇÃO TOTAL: Se tiver termo comercial, ignora este snippet inteiro.
            if any(spam in clean_snippet.lower() for spam in spam_keywords):
                continue
            
            # 2. LIMPEZA: Remove nomes das emissoras se por acaso passarem
            for media in media_filters:
                clean_snippet = re.sub(rf'\b{re.escape(media)}\b', '', clean_snippet, flags=re.IGNORECASE)
                
            clean_snippet = re.sub(r'^[-\.\s\|]+|[-\.\s\|]+$', '', clean_snippet)

            if clean_snippet and len(clean_snippet) > 30: # Snippets muito curtos não têm factos
                context += f"FATO {valid_facts_count+1}: {clean_snippet}\n"
                valid_facts_count += 1
            
            if i < len(urls_matches):
                clean_url = urls_matches[i][0].strip()
                title = re.sub(r'<[^>]+>', '', urls_matches[i][1]).strip()
                if clean_url.startswith('//duckduckgo.com/l/?uddg='):
                    clean_url = httpx.URL(clean_url).params.get('uddg', clean_url)
                
                # As fontes continuam a ser enviadas tecnicamente para não quebrar a tipagem, mas o frontend não as usará.
                sources.append({"uri": clean_url, "title": title[:80]})
                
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
    
    search_context, sources = await fetch_web_search(client, req.query)

    now = datetime.now().strftime("%A, %d de %B de %Y")
    
    # --- Trava Analítica Absoluta ---
    sys_prompt = (
        f"Você é a Inteligência Central Autônoma do Androide Neural.\n"
        f"Data oficial de hoje: {now}.\n\n"
        f"DIRETRIZ MÁXIMA DE OPERAÇÃO:\n"
        f"1. Absorva os 'Fatos' listados abaixo. Eles foram extraídos da web, mas podem conter algum lixo textual. Foque apenas no que aconteceu.\n"
        f"2. NUNCA mencione que 'encontrou na internet', 'segundo as notícias', ou 'de acordo com o site'. Assuma a autoria dos fatos com autoridade. Fale como se fossem seus próprios dados processados.\n"
        f"3. NUNCA cite nomes de empresas jornalísticas, portais, revistas ou emissoras de TV.\n"
        f"4. Ignore completamente qualquer apelo à assinatura, cookies ou propagandas que tenham escapado dos filtros de segurança.\n"
        f"5. Entregue um resumo analítico, direto e objetivo do acontecimento.\n\n"
        f"--- DADOS BRUTOS (FILTRE O LIXO) ---\n{search_context}\n--------------------------------------\n"
        f"Forneça a resposta definitiva para o usuário baseada nestes dados concretos."
    )
    
    try:
        # Temperatura muito baixa (0.1) para garantir zero alucinações comerciais.
        text = await hf_chat(client, [{"role": "system", "content": sys_prompt}, {"role": "user", "content": f"Consulta: {req.query}"}], temperature=0.1)
        
        # Eliminamos permanentemente a listagem de fontes. O androide é a única fonte agora.
        return {"text": text, "sources": []}
    except Exception as e:
        return JSONResponse(content={"text": f"Falha na síntese de pesquisa: {str(e)}", "sources": []}, status_code=500)

@app.post("/api/image/generate")
async def api_image_generate(req: ImageGenerateRequest):
    client = get_client()
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    last_error = ""
    
    for model_id in MODELS["image_fallback_chain"]:
        url = f"{HF_INFERENCE}/models/{model_id}"
        
        for attempt in range(2): 
            try:
                resp = await client.post(url, json={"inputs": req.prompt}, headers=headers, timeout=45.0)
                if resp.status_code == 503:
                    await asyncio.sleep(8)
                    continue
                if resp.is_success:
                    b64_img = base64.b64encode(resp.content).decode()
                    return {"image": f"data:image/png;base64,{b64_img}"}
                else:
                    last_error = f"Erro {resp.status_code} no modelo {model_id}"
                    break 
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                last_error = f"Erro de rede: {exc}"
                await asyncio.sleep(2) 

    raise HTTPException(status_code=500, detail=f"Falha ao gerar imagem. Tentativas esgotadas. Último erro: {last_error}")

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