"""Hybrid retrieval: BM25 keyword search + Chroma vector search, fused with reciprocal rank fusion."""
import logging
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from . import catalog, llm
from .config import COLLECTION, INDEX_DIR

log = logging.getLogger(__name__)
STAPLES = ["Occupational Personality Questionnaire OPQ32r", "SHL Verify Interactive G+", "Graduate Scenarios"]
_STOP = set(
    "a an and are as at be by for from has have in is it of on or our the their they this to we with who will "
    "i me my you your us need needs want looking hire hiring hired recruit recruiting screen screening candidate candidates "
    "role roles position job people staff team assessment assessments test tests solution solutions recommend suggest "
    "what which should could would can do use some good also please help about around years year experience".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9][a-z0-9+#]*", (text or "").lower()) if t not in _STOP]


@lru_cache(maxsize=1)
def _bm25():
    its = catalog.items()
    docs = [tokenize(f"{it['name']} {it['name']} {' '.join(it['keys'])} {' '.join(it['job_levels'])} {it['description']}") for it in its]
    # also index the letter prefix of mixed tokens so "OPQ" matches "OPQ32r" and "G" stays out
    docs = [d + [m.group(1) for t in d if (m := re.match(r"([a-z]{2,})\d", t))] for d in docs]
    return BM25Okapi(docs), [it["entity_id"] for it in its]


def bm25_search(query: str, k: int = 20) -> list[str]:
    bm, ids = _bm25()
    if not (toks := tokenize(query)):
        return []
    scores = bm.get_scores(toks)
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])[:k] if scores[i] > 0]


@lru_cache(maxsize=1)
def _collection():
    try:
        import chromadb
        from chromadb.config import Settings
        return chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False)).get_collection(COLLECTION)
    except Exception as e:  # missing index or chroma problem: BM25 only
        log.warning("vector index unavailable: %s", e)


def vector_search(queries: list[str], k: int = 20) -> list[list[str]]:
    try:
        col = _collection()
        return col.query(query_embeddings=llm.embed(queries), n_results=k, include=[])["ids"] if col and queries else []
    except Exception as e:
        log.warning("vector search failed: %s", e)
        return []


def staple_ids() -> list[str]:
    names = {it["name"]: it["entity_id"] for it in catalog.items()}
    return [names[n] for n in STAPLES if n in names]


def hybrid_search(queries: list[str], top_n: int = 40, k: int = 60) -> list[str]:
    """Reciprocal rank fusion over BM25 and vector results for every query."""
    queries = [q.strip() for q in queries if q and q.strip()][:8]
    scores: dict[str, float] = {}
    for lst in [bm25_search(q) for q in queries] + vector_search(queries):
        for r, cid in enumerate(lst):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=lambda c: -scores[c])[:top_n]
