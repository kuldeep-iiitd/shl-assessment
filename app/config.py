"""Settings. Only OPENAI_API_KEY, OPENAI_BASE_URL and PORT come from the environment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    # Local development convenience only; .env is never copied into the image.
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


_load_dotenv()

CATALOG_PATH = ROOT / "data" / "shl_product_catalog.json"
INDEX_DIR = ROOT / "index"
COLLECTION = "shl_catalog"

CHAT_MODEL = "claude-haiku-5.5"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536

# Engine used by the service. Hardcoded on purpose: the grader only passes the
# three contract variables. Change this one line to switch engines.
DEFAULT_ENGINE = "full"

MAX_USER_TURNS = 8
LLM_TIMEOUT_S = 20.0  # per call; engines pass tighter timeouts so a /chat stays under 30 s
