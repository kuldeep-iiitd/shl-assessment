import asyncio
import logging
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse

from . import core
from .engines import get_engine
from .engines.common import fallback
from .schemas import ChatRequest, ChatResponse, Message

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")

app = FastAPI(title="SHL Assessment Recommender")
STATIC_DIR = Path(__file__).parent / "static"
engine = get_engine()

# Hard ceiling for one /chat call. The contract allows 30 s; keep a margin for
# network and serialisation. If the engine is not done by then, answer from
# keyword search alone (no LLM) so the call never times out.
CHAT_DEADLINE_S = 24.0
MAX_MESSAGES = 60
MAX_CONTENT_CHARS = 20000


def trim(messages: list[Message]) -> list[Message]:
    """Bound the work per request: last MAX_MESSAGES messages, each at most MAX_CONTENT_CHARS."""
    return [Message(role=m.role, content=m.content[:MAX_CONTENT_CHARS]) for m in messages[-MAX_MESSAGES:]]


def respond_json(resp: ChatResponse) -> JSONResponse:
    return JSONResponse(resp.model_dump())


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    # The request shape is validated by pydantic (malformed bodies get 422).
    t0 = time.time()
    messages = trim(req.messages)
    try:
        resp = await asyncio.wait_for(run_in_threadpool(engine.respond, messages), timeout=CHAT_DEADLINE_S)
    except asyncio.TimeoutError:
        log.warning("engine exceeded %.0fs deadline, using keyword fallback", CHAT_DEADLINE_S)
        resp = fallback(messages)
    except Exception:
        log.exception("chat failed")
        try:
            resp = fallback(messages)
        except Exception:
            resp = core.build_response("clarify", "Sorry, something went wrong. Could you rephrase your request?", [], False, [])
    log.info("chat turn=%d recs=%d %.1fs", core.user_turns(messages), len(resp.recommendations), time.time() - t0)
    return respond_json(resp)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")
