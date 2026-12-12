import logging

from .. import catalog, core, retrieval
from ..schemas import ChatResponse, Message

log = logging.getLogger(__name__)

DECISION_FORMAT = """Return ONLY a JSON object, no other text:
{"intent": "clarify" | "recommend" | "compare" | "refuse",
 "reply": "<your message to the user>",
 "ids": ["<catalog id>", ...],
 "end_of_conversation": true | false}
"ids" is the current shortlist, best first, using ids from the catalog lines (the first field). Use [] when refusing. When clarifying, still put your best guess so far."""


def guard(messages: list[Message]) -> ChatResponse | None:
    """Cheap checks that need no LLM call."""
    if not messages or messages[-1].role != "user":
        return core.build_response("clarify", "What role are you hiring for?", [], False, messages or [])
    if core.is_injection(messages[-1].content):
        return core.build_response("refuse", core.REFUSAL_INJECTION, [], False, messages)
    return None


def shortlist_context(messages: list[Message]) -> str:
    prev = core.previous_shortlist(messages)
    if not prev:
        return "CURRENT SHORTLIST: none yet."
    return "CURRENT SHORTLIST (full catalog data):\n" + "\n".join(catalog.full_line(catalog.by_id()[c]) for c in prev)


def fallback(messages: list[Message]) -> ChatResponse:
    """Used when the LLM is unreachable or returns garbage: keyword search only."""
    prev = core.previous_shortlist(messages)
    if prev:
        return core.build_response("recommend", "Here is the current shortlist.", prev, False, messages)
    text = " ".join(m.content for m in messages if m.role == "user")
    ids = core.keyword_shortlist(messages)
    if not ids or core.user_turns(messages) < 2 and len(retrieval.tokenize(text)) < 2:
        return core.build_response("clarify", "Could you tell me the role, its seniority, and what you want to measure?", [], False, messages)
    return core.build_response("recommend", "Here are assessments that match what you described.", ids, False, messages)
