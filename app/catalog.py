"""Catalog loading and lookups. All names, URLs and test types come from here."""
import json
import re
from functools import lru_cache

from .config import CATALOG_PATH

KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

LEVEL_SHORT = {
    "Entry-Level": "Entry",
    "Graduate": "Grad",
    "Mid-Professional": "Mid",
    "Professional Individual Contributor": "IC",
    "Front Line Manager": "FLM",
    "Supervisor": "Sup",
    "Manager": "Mgr",
    "Director": "Dir",
    "Executive": "Exec",
    "General Population": "Gen",
}


def test_type(item: dict) -> str:
    codes = sorted({KEY_TO_CODE[k] for k in item.get("keys", []) if k in KEY_TO_CODE})
    return ", ".join(codes)


@lru_cache(maxsize=1)
def items() -> list[dict]:
    with open(CATALOG_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def by_id() -> dict[str, dict]:
    return {it["entity_id"]: it for it in items()}


@lru_cache(maxsize=1)
def by_url() -> dict[str, dict]:
    return {it["link"].rstrip("/"): it for it in items()}


def compact_line(item: dict, desc_chars: int = 180) -> str:
    """One short line per item for LLM prompts."""
    levels = ",".join(LEVEL_SHORT.get(l, l) for l in item.get("job_levels", []))
    desc = re.sub(r"\s+", " ", item.get("description", "")).strip()
    if len(desc) > desc_chars:
        desc = desc[:desc_chars].rsplit(" ", 1)[0] + "…"
    dur = item.get("duration") or "-"
    return f"{item['entity_id']} | {item['name']} | {test_type(item)} | {levels or '-'} | {dur} | {desc}"


def full_line(item: dict) -> str:
    """Richer line used for comparisons (full description, languages)."""
    langs = item.get("languages", [])
    lang = ", ".join(langs[:6]) + (f" (+{len(langs) - 6} more)" if len(langs) > 6 else "")
    return (
        f"{item['entity_id']} | {item['name']} | keys: {', '.join(item.get('keys', []))} | "
        f"levels: {', '.join(item.get('job_levels', [])) or '-'} | duration: {item.get('duration') or '-'} | "
        f"remote: {item.get('remote')} | adaptive: {item.get('adaptive')} | languages: {lang or '-'} | "
        f"{re.sub(r'\s+', ' ', item.get('description', '')).strip()}"
    )


def embed_text(item: dict) -> str:
    """The exact text embedded for each item (stored as the Chroma document)."""
    return (
        f"{item['name']}\n"
        f"Test types: {', '.join(item.get('keys', []))}\n"
        f"Job levels: {', '.join(item.get('job_levels', []))}\n"
        f"Duration: {item.get('duration') or 'n/a'}\n"
        f"{item.get('description', '')}"
    )


URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[^\s)>\]|]+")


def ids_in_text(text: str) -> list[str]:
    """Catalog ids for every catalog URL found in text, in order, de-duplicated."""
    out, seen = [], set()
    for m in URL_RE.findall(text or ""):
        it = by_url().get(m.rstrip("/").rstrip(".,"))
        if it and it["entity_id"] not in seen:
            seen.add(it["entity_id"])
            out.append(it["entity_id"])
    return out
