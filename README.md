# SHL Assessment Recommender

A conversational agent that turns a vague hiring need into a shortlist of SHL Individual Test Solutions from the catalog. The service exposes `GET /health` and `POST /chat` exactly as defined in [CONTRACT.md](CONTRACT.md). How it works and why is in [APPROACH.md](APPROACH.md).

## Layout

```
app/
  main.py               FastAPI app: /health, /chat (with a hard 24 s deadline), / (test chat page)
  core.py               Shared prompt rules, guard, response building (names/URLs only from the catalog)
  catalog.py            Catalog loading, test-type codes, compact item lines
  llm.py                OpenAI-compatible client (OPENAI_BASE_URL), JSON parsing, usage counters
  retrieval.py          BM25 + Chroma vector search fused with reciprocal rank fusion
  engines/full_context.py   Default engine: one LLM call with the whole compacted catalog
  engines/hybrid.py         Alternative engine: query understanding -> hybrid retrieval -> LLM rerank
  static/index.html     Minimal chat page for manual testing
index/                  Committed Chroma index (text-embedding-3-small, 1536 dims)
scripts/build_index.py  Rebuilds index/ from data/shl_product_catalog.json
scripts/eval.py         Recall@5 on sample_cases/ for either engine
scripts/stress.py       Contract, latency, failure and behaviour edge-case tests over HTTP
```

The engine is chosen by `DEFAULT_ENGINE` in `app/config.py` (`"full"`). No extra environment variables are used.

## Run locally

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in OPENAI_API_KEY and OPENAI_BASE_URL
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 for the test chat page.

## Docker

```bash
docker build -t shl-recommender .
docker run --rm -p 8000:8000 -e PORT=8000 -e OPENAI_API_KEY=... -e OPENAI_BASE_URL=... shl-recommender
```

## Evaluate

```bash
.venv/bin/python scripts/eval.py --engine full          # Recall@5 at the first shortlist, C1-C10
.venv/bin/python scripts/eval.py --engine hybrid --all  # replay every scripted turn
.venv/bin/python scripts/stress.py --url http://localhost:8000 --suite all
./scripts/validate_submission.sh
```

`scripts/build_index.py` needs only `OPENAI_API_KEY` and `OPENAI_BASE_URL`.
