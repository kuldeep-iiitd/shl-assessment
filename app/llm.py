"""Thin client for the OpenAI-compatible endpoint, plus JSON parsing and usage counters."""
import json
import os
import re
from functools import lru_cache

from openai import OpenAI

from .config import CHAT_MODEL, EMBED_DIM, EMBED_MODEL, LLM_TIMEOUT_S

USAGE = {"chat_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "embed_tokens": 0}


@lru_cache(maxsize=1)
def client() -> OpenAI:
    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "missing"), base_url=os.environ.get("OPENAI_BASE_URL") or None,
                  timeout=LLM_TIMEOUT_S, max_retries=0)


def chat(system: str, user: str, max_tokens: int = 3000, timeout: float | None = None) -> str:
    # max_tokens includes the model's hidden reasoning tokens, so keep it generous.
    r = client().with_options(timeout=timeout or LLM_TIMEOUT_S).chat.completions.create(
        model=CHAT_MODEL, max_tokens=max_tokens, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    if u := r.usage:
        USAGE["chat_calls"] += 1
        USAGE["prompt_tokens"] += u.prompt_tokens or 0
        USAGE["completion_tokens"] += u.completion_tokens or 0
        USAGE["cached_tokens"] += getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0
    return r.choices[0].message.content or ""


def embed(texts: list[str]) -> list[list[float]]:
    r = client().embeddings.create(model=EMBED_MODEL, input=texts, dimensions=EMBED_DIM)
    USAGE["embed_tokens"] += r.usage.prompt_tokens if r.usage else 0
    return [d.embedding for d in r.data]


def parse_json(text: str) -> dict:
    """Parse the first JSON object in an LLM reply (tolerates code fences and chatter)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"no JSON object in LLM reply: {text[:300]!r}")
    return json.loads(text[start : end + 1])
