"""Rules for what one StreamData event may carry to the browser (UI package U3).

Kept out of web/server.py, which is over the file-size rule. The event list is in
docs/architecture/chat-stream.md.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from core.schemas import StreamData

logger = logging.getLogger(__name__)

# Draft text of an owner turn in the native loop; never part of the saved reply.
DRAFT_EVENT_TYPES = frozenset({"token", "draft_clear"})
# Reason: agents put session ids, file paths and commit ids in stream metadata. A guest's
# browser gets only the one key the page reads for a guest turn.
GUEST_METADATA_KEYS = frozenset({"progress_phase"})


def stream_metadata(stream_data: StreamData, owner: bool) -> dict[str, Any] | None:
    """Return the event's metadata for the SSE payload, or None when there is none to send.

    Args:
        stream_data: The event.
        owner: True only for an exact owner turn; anyone else gets GUEST_METADATA_KEYS.

    Returns:
        A JSON-serialisable dict, or None (no metadata, nothing a guest may see, or
        metadata that cannot be serialised, which is dropped so the event still goes out).
    """
    metadata = stream_data.metadata
    if not isinstance(metadata, dict) or not metadata:
        return None
    if not owner:
        metadata = {k: v for k, v in metadata.items() if k in GUEST_METADATA_KEYS}
        if not metadata:
            return None
    try:
        json.dumps(metadata)
    except (TypeError, ValueError):
        logger.debug("Dropped stream metadata that is not JSON-serialisable", exc_info=True)
        return None
    return metadata


def hidden_from_guest(stream_data: StreamData, owner: bool) -> bool:
    """True for a draft event on a turn that is not the owner's.

    Reason: fail closed. The native loop never streams tokens for a guest, because a
    guest's reply is content-checked and redacted as a whole; if some agent ever did,
    the raw text must still not reach the guest's browser.
    """
    return not owner and stream_data.type in DRAFT_EVENT_TYPES
