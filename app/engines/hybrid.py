"""Engine 2: LLM condenses the need into search queries -> hybrid retrieval -> LLM ranks candidates."""
import logging
import time

from .. import catalog, core, llm, retrieval
from ..schemas import ChatResponse, Message
from .common import DECISION_FORMAT, fallback, guard, shortlist_context

log = logging.getLogger(__name__)

UNDERSTAND_FORMAT = """Decide the next step and write search queries. Return ONLY a JSON object:
{"intent": "clarify" | "recommend" | "compare" | "refuse",
 "reply": "<only for clarify or refuse: your message to the user; otherwise empty>",
 "queries": ["<short catalog search query>", ...]}
"queries" (for recommend/compare): one short query per distinct thing to assess - each named skill, tool,
technology or knowledge area (e.g. "Core Java advanced", "Spring framework", "SQL", "Microsoft Excel simulation"),
each ability (e.g. "numerical reasoning", "general cognitive ability"), personality/behaviour, situational judgement,
role-specific solutions (e.g. "contact centre call simulation", "spoken English US accent"), reports
(e.g. "OPQ leadership report"), plus one query describing the role and level overall. 3 to 8 queries.
Include items in any current shortlist that the user wants to keep. Make queries for things the user asks to add."""

UNDERSTAND_RULES = core.RULES.split("Building a shortlist")[0] + (
    "You do not see the catalog in this step; a search step follows. Do not recommend specific tests here."
)


def respond(messages: list[Message]) -> ChatResponse:
    t0 = time.time()
    early = guard(messages)
    if early:
        return early
    turns = core.user_turns(messages)
    convo = core.format_conversation(messages)
    prev = core.previous_shortlist(messages)
    prev_names = ", ".join(catalog.by_id()[c]["name"] for c in prev) or "none yet"

    # Call 1: understand
    try:
        u = llm.parse_json(
            llm.chat(
                UNDERSTAND_RULES,
                f"CURRENT SHORTLIST: {prev_names}\n\nCONVERSATION (user message {turns} of max 8):\n{convo}\n\n{UNDERSTAND_FORMAT}",
                max_tokens=2000,
                timeout=10,
            )
        )
    except Exception as e:
        log.warning("hybrid understand call failed: %s", e)
        return fallback(messages)

    intent = (u.get("intent") or "recommend").lower()
    if intent == "refuse" or (intent == "clarify" and turns < core.FORCE_RECOMMEND_AT_TURN):
        return core.build_response(intent, u.get("reply", ""), [], False, messages)

    # Retrieval
    queries = list(u.get("queries") or [])
    queries.append(" ".join(m.content for m in messages if m.role == "user")[-500:])
    cands = retrieval.hybrid_search(queries, top_n=40)
    pool = list(dict.fromkeys(prev + cands + retrieval.staple_ids()))

    # Call 2: rank and reply
    lines = []
    for cid in pool:
        it = catalog.by_id()[cid]
        lines.append(catalog.full_line(it) if cid in prev else catalog.compact_line(it))
    system = (
        core.RULES
        + "\n\nCATALOG CANDIDATES from search (id | name | test type codes | job levels | duration | description). "
        "Only these items exist for this turn:\n" + "\n".join(lines)
    )
    user = (
        f"{shortlist_context(messages)}\n\n"
        f"CONVERSATION (user message {turns} of max 8):\n{convo}\n\n{DECISION_FORMAT}"
    )
    try:
        d = llm.parse_json(llm.chat(system, user, timeout=max(5.0, 25.0 - (time.time() - t0))))
    except Exception as e:
        log.warning("hybrid rank call failed: %s", e)
        ids = prev or cands[:5]
        return core.build_response("recommend", "Here are assessments that match what you described.", ids, False, messages)
    return core.build_response(d.get("intent", intent), d.get("reply", ""), d.get("ids", []), d.get("end_of_conversation", False), messages)
