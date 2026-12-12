import asyncio
import logging
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from . import core
from .core import ChatRequest, ChatResponse, Message
from .engines import get_engine

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")
app = FastAPI(title="SHL Assessment Recommender")
respond = get_engine()
# Hard ceiling for one /chat call (the contract allows 30 s). Past it we answer from keyword search alone.
CHAT_DEADLINE_S, MAX_MESSAGES, MAX_CONTENT_CHARS = 24.0, 60, 20000


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    # The request shape is validated by pydantic (malformed bodies get 422).
    t0 = time.time()
    messages = [Message(role=m.role, content=m.content[:MAX_CONTENT_CHARS]) for m in req.messages[-MAX_MESSAGES:]]
    try:
        resp = await asyncio.wait_for(run_in_threadpool(respond, messages), timeout=CHAT_DEADLINE_S)
    except Exception as e:  # deadline hit or unexpected error
        log.warning("engine failed (%r), using keyword fallback", e)
        resp = core.fallback(messages)
    log.info("chat turn=%d recs=%d %.1fs", core.user_turns(messages), len(resp.recommendations), time.time() - t0)
    return resp


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")
