"""Settings. Only OPENAI_API_KEY, OPENAI_BASE_URL and PORT come from the environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if (ROOT / ".env").exists():  # local development only; .env is never copied into the image
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

CATALOG_PATH, INDEX_DIR, COLLECTION = ROOT / "data" / "shl_product_catalog.json", ROOT / "index", "shl_catalog"
CHAT_MODEL, EMBED_MODEL, EMBED_DIM = "claude-haiku-5.5", "text-embedding-3-small", 1536
DEFAULT_ENGINE = "full"  # hardcoded: the grader passes only the three contract variables ("full" or "hybrid")
# The PDF caps a conversation at 8 turns counting both sides (4 user messages); CONTRACT.md says 8 user turns.
# Plan for the stricter reading: never still be clarifying on the 3rd user message.
MAX_USER_TURNS, FORCE_RECOMMEND_AT_TURN = 8, 3
LLM_TIMEOUT_S = 20.0  # per call; engines pass tighter timeouts so a /chat stays under 30 s
