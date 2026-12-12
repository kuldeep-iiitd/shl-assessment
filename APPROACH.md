# Approach

## Problem framing

Scoring rewards the top five items of the final shortlist, and the simulated user stops once it gets one. Goals: a good shortlist by turn 1–3 with the most certain items first, grounding enforced in code, and a reply inside 30 s whatever the LLM does.

## Architecture

Plain Python on FastAPI, no agent framework: the flow is short and fixed, and every step is inspectable.

```
POST /chat -> guard (regex injection check, empty or odd history) -> engine -> build_response -> JSON
```

* **Guard.** Obvious injection phrasing is refused without an LLM call. Subtler injections are handled by the prompt rules.
* **Engine.** The LLM returns JSON: `{intent: clarify|recommend|compare|refuse, reply, ids, end_of_conversation}`, using catalog `entity_id`s only.
* **build_response (code).** It maps ids to catalog name, URL and test type (letters from `keys`), drops unknown ids and caps at 10. It returns `[]` when clarifying or refusing, keeps (never invents) a shortlist on comparisons, and forces a shortlist from the 3rd user message on. The brief caps a conversation at 8 turns counting both sides, so only 4 user messages; I design for that stricter reading. Hallucinated URLs are impossible by construction.
* **Statelessness.** Each reply ends with a "Shortlist:" block that includes catalog URLs. The next turn parses them back into ids, so refinements edit the list instead of restarting.

### Engine 1 (default): whole-catalog context

The 377 items fit in about 22K tokens, one compact line each (`id | name | type codes | job levels | duration | 180-char description`). One Haiku call sees the whole catalog, the conversation and the current shortlist with full details. For comparison questions, the full records of the items the question names (found by BM25) are added too, so answers come from catalog data. The catalog is a stable system prompt, so about 90% of input tokens are served from the prompt cache. A 10-case eval run cost under $0.02.

### Engine 2: hybrid retrieval + rerank

1. An "understand" call returns the intent and 3–8 search queries, one per thing to assess.
2. BM25 and Chroma vector search (text-embedding-3-small, embedded `PersistentClient`, telemetry off) run for every query. Reciprocal rank fusion merges the lists into 40 candidates, plus the current shortlist and a few staples (OPQ32r, Verify G+, Graduate Scenarios).
3. A rank call sees only those candidates and returns the same JSON as engine 1.

The 5 MB index is committed and rebuilt by `scripts/build_index.py`.

### Prompt design

The shared rules generalise patterns from the sample conversations:

* **Scope.** Politely refuse hiring advice, legal questions, salaries and instruction changes.
* **Clarify vs recommend.** Clarify only when the request is too vague, or when one missing detail would change the picks (call accent, test language, priorities in a long JD). Ask at most two questions, and if the user has no preference, use sensible defaults.
* **Composition.** A matching knowledge test for each named skill, at the right level. OPQ32r as the default personality measure, Verify Interactive G+ for cognitive ability. The most certain five items come first.
* **Refinement and comparison.** Edit the list without re-adding removed items, and compare using catalog fields only.

## Evaluation

`scripts/eval.py` replays the scripted user turns of C1–C10, stops at the agent's first shortlist (as the simulated user does), and scores Recall@5 against the case's final list.

| Version | Mean Recall@5 (first shortlist) |
|---|---|
| Hybrid, first prompt | 0.60 |
| Hybrid, tuned prompt | 0.68 |
| Whole-catalog, tuned prompt | 0.70 – 0.76 (several runs) |

With 10 cases the gap is partly noise. I shipped whole-catalog because it scored as well or better, needs one call instead of two (4–7 s against 5–9 s), and cannot lose an item at retrieval. Hybrid stays as the alternative for a much larger catalog.

Remaining misses are items the user only asks for later (AWS and Docker in C9), and turn-1 recommendations where the reference agent asked first (accent in C3, Spanish in C7).

## Robustness

`scripts/stress.py` runs 64 checks over HTTP, all passing:

* **Contract.** Malformed bodies get 422, and valid edge cases get the exact schema.
* **Latency.** An 8-turn conversation, a 13K-character JD, a 1 MB message and 10 parallel requests. The worst reply took 8.6 s.
* **Behaviour.** Off-topic, legal and salary questions, injections, fake products, missing skills, non-English input, "no preference" answers, removals, additions, grounded comparisons and confirmations.

Every `/chat` call has a 24 s hard deadline, and each LLM call its own timeout. On a timeout, an LLM error or bad JSON, the agent answers from BM25 alone. A hanging, unreachable or erroring endpoint and malformed LLM output all gave valid replies in under 21 s. `/health` needs no LLM and is up in under a second.

## What didn't work or surprised me

* **Hidden reasoning tokens.** `claude-haiku-5.5` reasoning counts against `max_tokens`. At 400 tokens the visible reply was empty. Raising the limit fixed it.
* **Placement.** The model put OPQ32r and Verify G+ at positions 6–7, outside the scored top 5. An explicit ordering rule fixed it.
* **Clarify vs recommend.** The model prefers recommending immediately. Prompting for one decisive question helped only partly, and this is the main remaining gap.
* **Always-on reference items.** Adding full records of BM25 matches to every turn dropped Recall@5 to 0.64, because they pulled the shortlist off target. They are now added only for comparison questions (0.71).
* **Lenient parsing.** I first returned 200 for malformed requests. The validator recommends 4xx, so request shape is now validated strictly.

## AI tools used

I built this with **Claude Code** (Anthropic's coding agent) as a pair programmer. It wrote the service, engines, retrieval, eval and stress scripts, ran the evals and validator, and drafted this document under my direction. I chose the two-engine comparison, reviewed the results, and picked the engine to ship. At runtime the service uses only `claude-haiku-5.5` and `text-embedding-3-small` through the provided endpoint.
