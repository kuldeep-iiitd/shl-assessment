"""Hybrid retrieval: BM25 keyword search + Chroma vector search, fused with reciprocal rank fusion."""
import logging
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from . import catalog, llm
from .config import COLLECTION, INDEX_DIR

log = logging.getLogger(__name__)

STAPLE_NAMES = [
    "Occupational Personality Questionnaire OPQ32r",
    "SHL Verify Interactive G+",
    "Graduate Scenarios",
]

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#]*")
_STOP = set(
    "a an and are as at be by for from has have in is it of on or our the their they this to we with who will "
    "i me my you your us need needs want looking hire hiring hired recruit recruiting screen screening candidate candidates "
    "role roles position job people staff team assessment assessments test tests solution solutions recommend suggest "
    "what which should could would can do use some good also please help about around years year experience".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOP]


@lru_cache(maxsize=1)
def _bm25():
    its = catalog.items()
    docs = [
        tokenize(f"{it['name']} {it['name']} {' '.join(it['keys'])} {' '.join(it['job_levels'])} {it['description']}")
        for it in its
    ]
    return BM25Okapi(docs), [it["entity_id"] for it in its]


def bm25_search(query: str, k: int = 20) -> list[str]:
    bm, ids = _bm25()
    toks = tokenize(query)
    if not toks:
        return []
    scores = bm.get_scores(toks)
    order = sorted(range(len(ids)), key=lambda i: -scores[i])
    return [ids[i] for i in order[:k] if scores[i] > 0]


@lru_cache(maxsize=1)
def _collection():
    try:
        import chromadb
        from chromadb.config import Settings

        client = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False))
        return client.get_collection(COLLECTION)
    except Exception as e:  # missing index or chroma problem: BM25 only
        log.warning("vector index unavailable: %s", e)
        return None


def vector_search(queries: list[str], k: int = 20) -> list[list[str]]:
    col = _collection()
    if col is None or not queries:
        return []
    try:
        embs = llm.embed(queries)
        res = col.query(query_embeddings=embs, n_results=k, include=[])
        return res["ids"]
    except Exception as e:
        log.warning("vector search failed: %s", e)
        return []


def rrf(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for lst in rank_lists:
        for r, cid in enumerate(lst):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=lambda c: -scores[c])


def staple_ids() -> list[str]:
    names = {it["name"]: it["entity_id"] for it in catalog.items()}
    return [names[n] for n in STAPLE_NAMES if n in names]


def hybrid_search(queries: list[str], top_n: int = 40) -> list[str]:
    queries = [q.strip() for q in queries if q and q.strip()][:8]
    lists = [bm25_search(q) for q in queries]
    lists += vector_search(queries)
    return rrf(lists)[:top_n]
