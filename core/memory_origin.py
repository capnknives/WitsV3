"""Where a memory record came from: stated by the owner, or anything else.

The conversation core rules (docs/roadmap/conversation-core-2026-11.md, rule 7) ask that a
stored fact carries its source. Code decides this, never the model: a record is
``owner_stated`` only when the code path that wrote it says so.
"""

from __future__ import annotations

from typing import Any

OWNER_STATED = "owner_stated"
OTHER = "other"
ORIGIN_KEY = "origin"


def record_origin(segment_type: str, metadata: dict[str, Any] | None) -> str:
    """Return ``owner_stated`` or ``other`` for a record about to be stored.

    Args:
        segment_type: The record's type, such as ``USER_FACT``.
        metadata: The record's metadata.

    Returns:
        ``owner_stated`` when the writer marked it so, or when it is a fact stored by the
        explicit "remember that ..." rule before the mark existed; ``other`` otherwise.
    """
    meta = metadata or {}
    if meta.get(ORIGIN_KEY) == OWNER_STATED:
        return OWNER_STATED
    # Reason: records written by the remember rule before 2.8 carry these three marks and
    # no origin; they are the owner's own words, so the import keeps them as stated.
    if (
        segment_type == "USER_FACT"
        and meta.get("remember") is True
        and meta.get("source") == "user"
    ):
        return OWNER_STATED
    return OTHER
