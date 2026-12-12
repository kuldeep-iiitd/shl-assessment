"""The two engines. Both return a ChatResponse built by core.build_response.

full:   one LLM call that sees the whole (compacted) catalog plus the conversation.
hybrid: LLM condenses the need into search queries -> BM25 + vector retrieval -> LLM ranks the candidates.
"""
import logging
import time
from functools import lru_cache

from . import catalog, core, llm, retrieval
from .config import DEFAULT_ENGINE, FORCE_RECOMMEND_AT_TURN
from .core import ChatResponse, Message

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
    "You do not see the catalog in this step; a search step follows. Do not recommend specific tests here.")


def _convo(messages: list[Message]) -> str:
    return f"CONVERSATION (user message {core.user_turns(messages)}; at most 4 user messages):\n{core.format_conversation(messages)}"


def _decide(system: str, messages: list[Message], timeout: float) -> ChatResponse:
    d = llm.parse_json(llm.chat(system, f"{core.shortlist_context(messages)}\n\n{_convo(messages)}\n\n{core.DECISION_FORMAT}", timeout=timeout))
    return core.build_response(d.get("intent"), d.get("reply", ""), d.get("ids", []), d.get("end_of_conversation", False), messages)


@lru_cache(maxsize=1)
def full_system_prompt() -> str:
    return (core.RULES + "\n\nCATALOG (id | name | test type codes | job levels | duration | description):\n"
            + "\n".join(catalog.compact_line(it) for it in catalog.items()))


def respond_full(messages: list[Message]) -> ChatResponse:
    if early := core.guard(messages):
        return early
    try:
        return _decide(full_system_prompt(), messages, timeout=20)
    except Exception as e:
        log.warning("full-context LLM call failed: %s", e)
        return core.fallback(messages)


def respond_hybrid(messages: list[Message]) -> ChatResponse:
    t0 = time.time()
    if early := core.guard(messages):
        return early
    prev = core.previous_shortlist(messages)
    prev_names = ", ".join(catalog.by_id()[c]["name"] for c in prev) or "none yet"
    try:  # call 1: understand
        u = llm.parse_json(llm.chat(UNDERSTAND_RULES, f"CURRENT SHORTLIST: {prev_names}\n\n{_convo(messages)}\n\n{UNDERSTAND_FORMAT}",
                                    max_tokens=2000, timeout=10))
    except Exception as e:
        log.warning("hybrid understand call failed: %s", e)
        return core.fallback(messages)
    intent = str(u.get("intent") or "recommend").lower()
    if intent == "refuse" or (intent == "clarify" and core.user_turns(messages) < FORCE_RECOMMEND_AT_TURN):
        return core.build_response(intent, u.get("reply", ""), [], False, messages)
    # retrieval: one query per need plus the raw user text
    queries = list(u.get("queries") or []) + [" ".join(m.content for m in messages if m.role == "user")[-500:]]
    cands = retrieval.hybrid_search(queries, top_n=40)
    pool = list(dict.fromkeys(prev + cands + retrieval.staple_ids()))
    lines = [catalog.full_line(catalog.by_id()[c]) if c in prev else catalog.compact_line(catalog.by_id()[c]) for c in pool]
    system = (core.RULES + "\n\nCATALOG CANDIDATES from search (id | name | test type codes | job levels | duration | description). "
              "Only these items exist for this turn:\n" + "\n".join(lines))
    try:  # call 2: rank and reply
        return _decide(system, messages, timeout=max(5.0, 25.0 - (time.time() - t0)))
    except Exception as e:
        log.warning("hybrid rank call failed: %s", e)
        return core.build_response("recommend", "Here are assessments that match what you described.", prev or cands[:5], False, messages)


ENGINES = {"full": respond_full, "hybrid": respond_hybrid}


def get_engine(name: str | None = None):
    return ENGINES[name or DEFAULT_ENGINE]
