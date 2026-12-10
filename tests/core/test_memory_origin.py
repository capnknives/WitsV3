"""A memory record's origin is decided by code: owner_stated or other (2.8)."""

from core.memory_origin import OTHER, OWNER_STATED, record_origin


def test_marked_by_the_writer():
    assert record_origin("USER_FACT", {"origin": "owner_stated"}) == OWNER_STATED


def test_old_remember_rule_records_count_as_stated():
    meta = {"remember": True, "source": "user", "session_id": "s"}
    assert record_origin("USER_FACT", meta) == OWNER_STATED


def test_everything_else_is_other():
    assert record_origin("TOOL_RESPONSE", {}) == OTHER
    assert record_origin("USER_FACT", None) == OTHER
    assert record_origin("USER_FACT", {"remember": True}) == OTHER
    assert record_origin("NOTE", {"remember": True, "source": "user"}) == OTHER
    assert record_origin("NOTE", {"origin": "something else"}) == OTHER
