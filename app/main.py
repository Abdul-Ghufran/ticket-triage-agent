from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api import router
from app.config import ROOT
from app.memory import Memory
@asynccontextmanager
async def lifespan(app):
    app.state.memory = Memory()
    app.state.busy = set()
    yield
app = FastAPI(title='Agent Arena Student Starter', lifespan=lifespan)
app.include_router(router)
app.mount('/static', StaticFiles(directory=ROOT / 'app/static'), name='static')
from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi import Request, HTTPException

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # Basic rate limiting stub
    client_ip = request.client.host
    if hasattr(app.state, 'request_counts'):
        app.state.request_counts[client_ip] = app.state.request_counts.get(client_ip, 0) + 1
        if app.state.request_counts[client_ip] > 100:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
    
    response = await call_next(request)
    return response
