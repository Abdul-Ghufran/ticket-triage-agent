import json
import os
from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import FileResponse
from app.config import ROOT, settings
from app.models import ArenaRequest, ArenaResponse, ChatRequest
from app.arena import execute
from app.agent import MODEL_PROVIDERS, PROVIDER_KEYS
router = APIRouter()
DEFAULT_ARENA_MODEL = 'openai/gpt-oss-120b'
@router.get('/')
def index(): return FileResponse(ROOT / 'app/static/index.html')
@router.get('/health')
def health(): return {'status': 'ok', 'implementation': 'TicketTriage'}
@router.get('/arena/manifest')
def manifest(): return json.loads((ROOT / 'arena_manifest.json').read_text())
@router.get('/models')
def models():
    # Only expose models whose provider credentials are present.
    available = []
    for model, provider in MODEL_PROVIDERS.items():
        key_names = PROVIDER_KEYS[provider]
        if isinstance(key_names, str):
            key_names = (key_names,)
        if any(os.getenv(name) for name in key_names):
            available.append(model)
    return {'models': available}
@router.post('/arena/run', response_model=ArenaResponse)
async def arena_run(payload: ArenaRequest):
    available_models = models()['models']
    model = settings.model_name if settings.model_name in available_models else None
    if model is None:
        groq_models = [name for name in available_models if MODEL_PROVIDERS.get(name) == 'groq']
        if DEFAULT_ARENA_MODEL in groq_models:
            model = DEFAULT_ARENA_MODEL
        elif groq_models:
            model = groq_models[0]
    if model is None:
        raise HTTPException(503, 'No configured default model is available for /arena/run')
    return await execute(payload, model=model)
@router.post('/chat', response_model=ArenaResponse)
async def chat(payload: ChatRequest, request: Request):
    if payload.model not in models()['models']:
        raise HTTPException(400, 'Model is not enabled')
    busy = request.app.state.busy
    if payload.session_id in busy: raise HTTPException(409, 'This chat is already running')
    busy.add(payload.session_id)
    memory = request.app.state.memory
    try:
        result = await execute(payload, memory.get(payload.session_id), payload.model)
        memory.add(payload.session_id, payload.task, result.final_response)
        return result
    finally:
        busy.discard(payload.session_id)
@router.delete('/chat/{session_id}')
def reset(session_id: str, request: Request):
    if session_id in request.app.state.busy: raise HTTPException(409, 'Chat is running')
    request.app.state.memory.clear(session_id)
    return {'status': 'cleared'}
