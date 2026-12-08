"""Skill files, the catalog and load_skill (WP C5 coding skill)."""

from __future__ import annotations

import pytest

from core.skills import (
    BODY_CHARS,
    CATALOG_HEADING,
    SKILLS_DIR,
    Skill,
    SkillError,
    SkillLibrary,
    default_library,
    parse_skill,
)
from tools.load_skill_tool import LoadSkillTool

GOOD = "---\nname: demo\ndescription: a demo skill\n---\nStep one.\n"


def test_parse_skill_reads_front_matter_and_body():
    skill = parse_skill(GOOD)
    assert skill == Skill(name="demo", description="a demo skill", body="Step one.")


@pytest.mark.parametrize(
    "text",
    [
        "name: demo\n",
        "---\nname: Demo!\ndescription: x\n---\nbody\n",
        "---\nname: demo\n---\nbody\n",
        "---\nname: demo\ndescription: x\n---\n\n",
        "---\nname: demo\ndescription: x\n---\n" + "a" * (BODY_CHARS + 1),
        "---\nname demo\ndescription: x\n---\nbody\n",
    ],
)
def test_bad_skill_files_are_refused(text):
    with pytest.raises(SkillError):
        parse_skill(text)


def test_duplicate_names_are_refused():
    with pytest.raises(SkillError):
        SkillLibrary([parse_skill(GOOD), parse_skill(GOOD)])


def test_catalog_is_sorted_and_empty_without_skills(tmp_path):
    assert SkillLibrary().catalog() == ""
    assert SkillLibrary.from_dir(tmp_path / "missing").names() == []
    (tmp_path / "b.md").write_text(GOOD.replace("demo", "zeta"), encoding="utf-8")
    (tmp_path / "a.md").write_text(GOOD, encoding="utf-8")
    catalog = SkillLibrary.from_dir(tmp_path).catalog()
    assert catalog.splitlines() == [
        CATALOG_HEADING,
        "- demo: a demo skill",
        "- zeta: a zeta skill",
    ]


def test_shipped_skills_all_parse_and_coding_is_there():
    library = SkillLibrary.from_dir(SKILLS_DIR)
    assert "coding" in library.names()
    assert default_library().names() == library.names()
    body = library.get("coding").body
    for anchor in ("main()", "python_execute", "run_test_suite", "pip install", "not run"):
        assert anchor in body, anchor


def test_broken_shipped_file_leaves_chat_running(tmp_path, monkeypatch):
    (tmp_path / "bad.md").write_text("no front matter", encoding="utf-8")
    monkeypatch.setattr("core.skills.SKILLS_DIR", tmp_path)
    default_library.cache_clear()
    try:
        assert default_library().names() == []
    finally:
        default_library.cache_clear()


@pytest.mark.asyncio
async def test_load_skill_returns_the_body_or_names_the_skills():
    tool = LoadSkillTool(SkillLibrary([parse_skill(GOOD)]))
    assert "Step one." in await tool.execute(skill=" Demo ")
    missing = await tool.execute(skill="cooking")
    assert missing.startswith("Error:") and "demo" in missing
    assert tool.get_schema()["required"] == ["skill"]


def test_load_skill_wording_is_plain_because_code_loads_the_skill():
    # Reason: the stronger "call this first" wording made the resident model reach for
    # write_file on questions (Dec 8 rerun), so the loop preloads the skill instead.
    tool = LoadSkillTool(SkillLibrary([parse_skill(GOOD)]))
    assert "first" not in tool.description.lower()
    assert "e.g." not in tool.get_schema()["properties"]["skill"]["description"]
    assert "first step" not in CATALOG_HEADING and "load_skill" in CATALOG_HEADING
