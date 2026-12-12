"""Local eval: replay the user turns of sample_cases/C*.md through an engine and score Recall@5.

The expected shortlist is the last recommendation table in each case. Replay stops at the first
turn where the agent returns recommendations (the grader's simulated user ends the conversation
as soon as it gets a shortlist), unless --all is given, which replays every scripted user turn.

    python scripts/eval.py --engine hybrid --cases C1 C2
    python scripts/eval.py --engine full --all
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import catalog, llm  # noqa: E402
from app.engines import get_engine  # noqa: E402
from app.schemas import Message  # noqa: E402


def parse_case(path: Path):
    text = path.read_text(encoding="utf-8")
    turns = re.split(r"^### Turn \d+", text, flags=re.M)[1:]
    users, expected = [], []
    for t in turns:
        user_part = t.split("**Agent**")[0]
        lines = [l[1:].strip() if l.startswith(">") else None for l in user_part.splitlines()]
        users.append("\n".join(l for l in lines if l is not None).strip())
        urls = catalog.ids_in_text(t.split("**Agent**")[1] if "**Agent**" in t else "")
        if urls:
            expected = urls
    return users, expected


def recall_at_5(got: list[str], expected: list[str]) -> float:
    return len(set(got[:5]) & set(expected)) / len(expected) if expected else 0.0


def spend() -> float | None:
    try:
        req = urllib.request.Request(
            os.environ["OPENAI_BASE_URL"].rstrip("/") + "/key/info",
            headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        )
        d = json.load(urllib.request.urlopen(req, timeout=10))
        return float(d.get("info", d).get("spend", 0))
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="hybrid", choices=["hybrid", "full"])
    ap.add_argument("--cases", nargs="*", default=None, help="e.g. C1 C2 (default: all)")
    ap.add_argument("--all", action="store_true", help="replay every scripted user turn")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    eng = get_engine(args.engine)
    paths = sorted((ROOT / "sample_cases").glob("C*.md"), key=lambda p: int(p.stem[1:]))
    if args.cases:
        paths = [p for p in paths if p.stem in args.cases]

    s0 = spend()
    first_scores, final_scores, rows = [], [], []
    for p in paths:
        users, expected = parse_case(p)
        msgs: list[Message] = []
        first = None
        last_ids: list[str] = []
        latencies = []
        for i, u in enumerate(users, 1):
            msgs.append(Message(role="user", content=u))
            t = time.time()
            r = eng.respond(msgs)
            latencies.append(time.time() - t)
            msgs.append(Message(role="assistant", content=r.reply))
            ids = [catalog.by_url()[x.url.rstrip("/")]["entity_id"] for x in r.recommendations]
            assert all(x.url.rstrip("/") in catalog.by_url() for x in r.recommendations)
            if args.verbose:
                print(f"  [{p.stem} t{i}] USER: {u[:100]!r}\n           AGENT: {r.reply.splitlines()[0][:160]!r} recs={len(ids)} end={r.end_of_conversation}")
                for x in r.recommendations: print("             -", x.name)
            if ids:
                last_ids = ids
                if first is None:
                    first = (i, recall_at_5(ids, expected), ids)
                    if not args.all:
                        break
            if r.end_of_conversation:
                break
        f_turn, f_rec, f_ids = first or (None, 0.0, [])
        first_scores.append(f_rec)
        final_scores.append(recall_at_5(last_ids, expected))
        missed = [catalog.by_id()[c]["name"] for c in expected if c not in f_ids[:5]]
        rows.append((p.stem, f_turn, f_rec, final_scores[-1], max(latencies), missed))

    print(f"\nengine={args.engine}  mode={'all turns' if args.all else 'stop at first shortlist'}")
    print(f"{'case':5} {'turn':>4} {'R@5 first':>9} {'R@5 last':>8} {'max s':>6}  missed at first shortlist")
    for c, t, f, l, lat, miss in rows:
        print(f"{c:5} {str(t):>4} {f:9.2f} {l:8.2f} {lat:6.1f}  {'; '.join(miss)}")
    n = len(rows)
    print(f"{'mean':5} {'':>4} {sum(first_scores)/n:9.3f} {sum(final_scores)/n:8.3f}")
    print(f"usage: {llm.USAGE}")
    s1 = spend()
    if s0 is not None and s1 is not None:
        print(f"spend this run: ${s1 - s0:.4f}  (total ${s1:.4f} of budget)")


if __name__ == "__main__":
    main()
