"""Memory writes made after an owner turn, behind the untrusted-turn rule (roadmap 2.8).

After each owner turn the web server promotes "I prefer ..." style sentences from the
owner's message to the knowledge log and core memory, and stores the start of the reply as
core memory's "last task" line. The native loop refuses every write tool once a turn has
read untrusted content (core/untrusted_content.py); these writes ran outside that gate.
The reply of such a turn can quote the page it read, and core memory is put back into
later prompts, so they now follow the same rule: no memory write in a turn that read
untrusted content.
"""

from __future__ import annotations

import logging
from typing import Any

from core.untrusted_content import is_untrusted_source, write_gate_enabled

logger = logging.getLogger("WitsV3.PostTurnMemory")

FACT_SOURCE = "auto_extraction"


def untrusted_read_in_turn(turn: Any) -> str | None:
    """Name of the first untrusted-source tool this turn ran, or None.

    Args:
        turn: The turn record (core/turn_metrics.py). The tool registry adds every tool it
            runs to ``tool_calls``, on the native and the legacy path alike.
    """
    for call in getattr(turn, "tool_calls", None) or []:
        name = call.get("name") if isinstance(call, dict) else None
        if is_untrusted_source(name):
            return name
    return None


def apply_post_turn_memory(
    config: Any, user_message: str, final_text: str, turn: Any
) -> dict[str, Any]:
    """Run the owner's post-turn memory writes, unless the turn read untrusted content.

    Returns:
        ``{"skipped_for": tool name or None, "facts": promoted count, "summary": bool}``.
    """
    outcome: dict[str, Any] = {"skipped_for": None, "facts": 0, "summary": False}
    tainted_by = untrusted_read_in_turn(turn)
    # Reason: the same switch as the native loop's gate (security.untrusted_write_gate),
    # so turning the gate off for a test run turns it off here too.
    if tainted_by and write_gate_enabled(config):
        outcome["skipped_for"] = tainted_by
        logger.info("Post-turn memory writes skipped: this turn read %s", tainted_by)
        return outcome

    from core.fact_extraction import extract_promotable_facts
    from core.knowledge_log import KnowledgeLogStore

    # Reason: the facts are cut from the owner's own message, never from the reply.
    facts = extract_promotable_facts(user_message, final_text)
    for fact in facts:
        try:
            KnowledgeLogStore(path=config.knowledge_log.file_path).add_fact(
                fact, source=FACT_SOURCE, category="owner"
            )
        except Exception as fact_err:
            logger.debug("Auto fact promotion skipped: %s", fact_err)
    outcome["facts"] = len(facts)

    mm_cfg = getattr(config, "memory_manager", None)
    if mm_cfg and getattr(mm_cfg, "tiered_enabled", False):
        from core.core_memory import get_core_memory_store

        store = get_core_memory_store(config)
        for fact in facts:
            store.promote_fact(fact, source=FACT_SOURCE)
        store.set_last_task_summary(final_text[:500])
        outcome["summary"] = True
    return outcome
