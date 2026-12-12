"""Catalog loading and lookups. All names, URLs and test types come from here."""
import json
import re
from functools import lru_cache

from .config import CATALOG_PATH

KEY_TO_CODE = {"Ability & Aptitude": "A", "Biodata & Situational Judgment": "B", "Competencies": "C",
               "Development & 360": "D", "Assessment Exercises": "E", "Knowledge & Skills": "K",
               "Personality & Behavior": "P", "Simulations": "S"}
LEVEL_SHORT = {"Entry-Level": "Entry", "Graduate": "Grad", "Mid-Professional": "Mid", "Supervisor": "Sup",
               "Professional Individual Contributor": "IC", "Front Line Manager": "FLM", "Manager": "Mgr",
               "Director": "Dir", "Executive": "Exec", "General Population": "Gen"}
URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[^\s)>\]|]+")


@lru_cache(maxsize=1)
def items() -> list[dict]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def by_id() -> dict[str, dict]:
    return {it["entity_id"]: it for it in items()}


@lru_cache(maxsize=1)
def by_url() -> dict[str, dict]:
    return {it["link"].rstrip("/"): it for it in items()}


def test_type(it: dict) -> str:
    return ", ".join(sorted({KEY_TO_CODE[k] for k in it.get("keys", []) if k in KEY_TO_CODE}))


def _desc(it: dict) -> str:
    return re.sub(r"\s+", " ", it.get("description", "")).strip()


def compact_line(it: dict, n: int = 180) -> str:
    """One short line per item for LLM prompts."""
    levels = ",".join(LEVEL_SHORT.get(l, l) for l in it.get("job_levels", [])) or "-"
    d = _desc(it)
    d = d[:n].rsplit(" ", 1)[0] + "…" if len(d) > n else d
    return f"{it['entity_id']} | {it['name']} | {test_type(it)} | {levels} | {it.get('duration') or '-'} | {d}"


def full_line(it: dict) -> str:
    """Richer line used for comparisons (full description, languages)."""
    ls = it.get("languages", [])
    lang = ", ".join(ls[:6]) + (f" (+{len(ls) - 6} more)" if len(ls) > 6 else "")
    return (f"{it['entity_id']} | {it['name']} | keys: {', '.join(it.get('keys', []))} | "
            f"levels: {', '.join(it.get('job_levels', [])) or '-'} | duration: {it.get('duration') or '-'} | "
            f"remote: {it.get('remote')} | adaptive: {it.get('adaptive')} | languages: {lang or '-'} | {_desc(it)}")


def embed_text(it: dict) -> str:
    """The exact text embedded for each item (stored as the Chroma document)."""
    return (f"{it['name']}\nTest types: {', '.join(it.get('keys', []))}\nJob levels: {', '.join(it.get('job_levels', []))}\n"
            f"Duration: {it.get('duration') or 'n/a'}\n{it.get('description', '')}")


def ids_in_text(text: str) -> list[str]:
    """Catalog ids for every catalog URL in text, in order, de-duplicated."""
    found = (by_url().get(m.rstrip("/").rstrip(".,")) for m in URL_RE.findall(text or ""))
    return list(dict.fromkeys(it["entity_id"] for it in found if it))
