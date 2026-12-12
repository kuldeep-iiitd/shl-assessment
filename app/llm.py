"""Thin client for the OpenAI-compatible endpoint, plus JSON parsing and usage counters."""
import json
import os
import re
import threading

from openai import OpenAI

from .config import CHAT_MODEL, EMBED_DIM, EMBED_MODEL, LLM_TIMEOUT_S

_client = None
_lock = threading.Lock()
USAGE = {"chat_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "embed_tokens": 0}


def client() -> OpenAI:
    global _client
    with _lock:
        if _client is None:
            _client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY", "missing"),
                base_url=os.environ.get("OPENAI_BASE_URL") or None,
                timeout=LLM_TIMEOUT_S,
                max_retries=0,
            )
        return _client


def chat(system: str, user: str, max_tokens: int = 3000, timeout: float | None = None) -> str:
    # max_tokens includes the model's hidden reasoning tokens, so keep it generous.
    resp = client().with_options(timeout=timeout or LLM_TIMEOUT_S).chat.completions.create(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=0,
    )
    u = resp.usage
    if u:
        USAGE["chat_calls"] += 1
        USAGE["prompt_tokens"] += u.prompt_tokens or 0
        USAGE["completion_tokens"] += u.completion_tokens or 0
        d = getattr(u, "prompt_tokens_details", None)
        USAGE["cached_tokens"] += (getattr(d, "cached_tokens", 0) or 0) if d else 0
    return resp.choices[0].message.content or ""


def embed(texts: list[str]) -> list[list[float]]:
    resp = client().embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIM)
    if resp.usage:
        USAGE["embed_tokens"] += resp.usage.prompt_tokens or 0
    return [d.embedding for d in resp.data]


def parse_json(text: str) -> dict:
    """Parse the first JSON object in an LLM reply (tolerates code fences and chatter)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"no JSON object in LLM reply: {text[:300]!r}")
