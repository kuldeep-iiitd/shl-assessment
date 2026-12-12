# Approach

## What it does

A recruiter describes a role in plain words. The agent asks a question if the request is too vague, then returns a shortlist of up to 10 SHL assessments from the catalog. The user can change the list ("add Docker", "drop OPQ") or ask how two tests differ. The agent politely refuses anything off-topic, such as hiring advice, legal questions or attempts to change its instructions.

## Design

The service is a small FastAPI app with `GET /health` and `POST /chat`. Each `/chat` call does four things:

1. **Quick checks.** If the last message is an obvious prompt-injection attempt, the agent refuses without calling the LLM.
2. **One LLM call.** The model (`claude-haiku-5.5`) gets the rules, the whole catalog and the conversation. It returns a small JSON object: what to do (clarify, recommend, compare or refuse), the reply text and a list of catalog IDs.
3. **Build the answer in code.** The code turns the IDs into names, URLs and test types using the catalog file. Unknown IDs are dropped, so the agent can never return a URL that isn't in the catalog.
4. **Return the exact response format** from the contract.

The API keeps no state. To remember the current shortlist, each reply ends with the shortlist and its catalog links. On the next turn the code reads those links back, so "add X" edits the list instead of starting over.

I used plain Python with no agent framework, because the flow is short and easy to follow this way.

## Retrieval

The catalog has 377 items. Written as one short line each (ID, name, test types, job levels, duration, start of the description), the whole catalog fits in about 22,000 tokens. So I put all of it in the prompt instead of searching first. The endpoint caches this part, which keeps calls cheap.

For comparison questions ("difference between OPQ and GSA?"), the code also finds the named items with a keyword search (BM25) and adds their full catalog records. This way the answer comes from catalog data, not the model's memory.

I also built a second version that searches first: keyword search plus vector search (Chroma with `text-embedding-3-small`), merged into the top 40 candidates, which a second LLM call then ranks. It is still in the repo, with its index and `scripts/build_index.py`. I kept the whole-catalog version as the default because it scored a little better, needs one LLM call instead of two, and can't miss an item at the search step.

## Prompt

The rules are written from patterns in the sample conversations:

* Ask a question only when the request is too vague, or when one missing detail would change the picks (for example the call accent for a call-centre role). Ask at most two questions, and always give a shortlist by the 3rd user message. If the user has no preference, use sensible defaults.
* Give one matching knowledge test for each skill the user names. Add OPQ32r for personality and Verify G+ for cognitive ability where they fit. Put the five most certain items first, because only the top five are scored.
* When the user changes the list, edit it and keep the rest. Never re-add something they removed.
* Answer comparisons only from catalog data.

## Evaluation

I wrote `scripts/eval.py`. It replays the user messages from the 10 sample conversations, stops at the agent's first shortlist (as the grader's simulated user does), and measures Recall@5 against the expected list.

| Version | Recall@5 |
|---|---|
| Search-first version, first prompt | 0.60 |
| Search-first version, improved prompt | 0.68 |
| Whole-catalog version (final) | 0.70 – 0.76 across runs |

I also wrote `scripts/stress.py` with 64 checks: malformed requests, very long messages, an 8-turn conversation, 10 requests at once, off-topic and legal questions, prompt injection, made-up products, removing and adding items, comparisons, and "no preference" answers. All pass. The slowest reply took about 9 seconds.

For safety, every `/chat` call has a 24-second limit. If the LLM is slow, down or returns bad output, the agent answers from keyword search alone, so it never breaks the 30-second limit. `/health` does not depend on the LLM. The starter repo's checker script reports READY.

## What didn't work

* **Empty replies.** The model's hidden reasoning counts toward the token limit. With a small limit the reply came back empty. Raising the limit fixed it.
* **Key tests in the wrong place.** The model put OPQ32r and Verify G+ at positions 6–7, where they aren't scored. A rule to put the most certain items first fixed it.
* **Extra context hurt.** Adding full catalog records on every turn dropped Recall@5 to 0.64, so now they are only added for comparison questions.
* **Still weak:** the agent sometimes recommends on the first turn when a question first would have been better (for example, asking the call accent before picking a spoken English test).

## AI tools used

I used **Claude Code** (an AI coding assistant) to write most of the code, the eval and stress scripts, and a first draft of this document, under my direction. I chose the approach, compared the two versions, reviewed the results and picked the final one. At runtime the service only uses `claude-haiku-5.5` and `text-embedding-3-small` through the provided endpoint.
