"""Engine 1: one LLM call that sees the whole (compacted) catalog plus the conversation."""
import logging
from functools import lru_cache

from .. import catalog, core, llm
from ..schemas import ChatResponse, Message
from .common import DECISION_FORMAT, fallback, guard, shortlist_context

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def system_prompt() -> str:
    lines = "\n".join(catalog.compact_line(it) for it in catalog.items())
    return (
        core.RULES
        + "\n\nCATALOG (id | name | test type codes | job levels | duration | description):\n"
        + lines
    )


def respond(messages: list[Message]) -> ChatResponse:
    early = guard(messages)
    if early:
        return early
    user = (
        f"{shortlist_context(messages)}\n\n"
        f"CONVERSATION (user message {core.user_turns(messages)} of max 8):\n{core.format_conversation(messages)}\n\n"
        f"{DECISION_FORMAT}"
    )
    try:
        d = llm.parse_json(llm.chat(system_prompt(), user, timeout=20))
    except Exception as e:
        log.warning("full-context LLM call failed: %s", e)
        return fallback(messages)
    return core.build_response(d.get("intent"), d.get("reply", ""), d.get("ids", []), d.get("end_of_conversation", False), messages)
