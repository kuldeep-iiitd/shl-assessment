"""Rebuild the committed Chroma index from data/shl_product_catalog.json.

Needs only OPENAI_API_KEY and OPENAI_BASE_URL. Run from the repo root:
    python scripts/build_index.py
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402

from app import catalog, llm  # noqa: E402
from app.config import COLLECTION, EMBED_DIM, EMBED_MODEL, INDEX_DIR  # noqa: E402


def main() -> None:
    items = catalog.items()
    ids = [it["entity_id"] for it in items]
    docs = [catalog.embed_text(it) for it in items]
    embs: list[list[float]] = []
    for i in range(0, len(docs), 100):
        embs += llm.embed(docs[i : i + 100])
    print(f"embedded {len(embs)} items ({llm.USAGE['embed_tokens']} tokens)")

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    client = chromadb.PersistentClient(path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False))
    col = client.create_collection(
        COLLECTION,
        metadata={"embedding_model": EMBED_MODEL, "embedding_dimensions": EMBED_DIM},
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    col.add(ids=ids, embeddings=embs, documents=docs, metadatas=[{"name": it["name"]} for it in items])
    print(f"wrote {col.count()} records to {INDEX_DIR}")


if __name__ == "__main__":
    main()
