"""Skills: task guidance the native loop loads on demand instead of carrying it in the prompt.

A skill is a Markdown file in ``config/skills/`` with a short front matter::

    ---
    name: coding
    description: writing, fixing or explaining code
    ---
    Steps to follow ...

The system prompt carries only the catalog (one line per skill), placed after the static
prompt so the prefix stays byte-identical every turn. The model reads a skill's body by
calling ``load_skill`` (tools/load_skill_tool.py), so the body costs context only on the
turns that need it.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger("WitsV3.Skills")

SKILLS_DIR = Path(__file__).resolve().parent.parent / "config" / "skills"
LOAD_SKILL = "load_skill"
# Reason: "first step ... even if you could answer straight away" because the system prompt
# says to answer directly when it can, and the resident model then never loaded the skill.
CATALOG_HEADING = (
    "Skills: when the owner asks for work that fits one of these, your first step is to "
    "call load_skill with its name, even if you could answer straight away; then follow "
    "what it returns. A question about the topic is not work."
)
NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
DESCRIPTION_CHARS = 160
# Reason: a skill body is a tool result inside an 8k window; past this it crowds history.
BODY_CHARS = 3000
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.S)


class SkillError(ValueError):
    """A skill file that cannot be used."""


@dataclass(frozen=True)
class Skill:
    """One skill: its name, the catalog line's description, and the instructions."""

    name: str
    description: str
    body: str


def parse_skill(text: str, source: str = "skill") -> Skill:
    """Parse one skill file.

    Args:
        text: The file's text: front matter with ``name`` and ``description``, then the body.
        source: What to call the file in error messages.

    Returns:
        The skill.

    Raises:
        SkillError: Missing or bad front matter, name, description or body.
    """
    match = _FRONT_MATTER.match(text)
    if not match:
        raise SkillError(f"{source}: no front matter (a '---' block first)")
    fields: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise SkillError(f"{source}: front matter line without ':': {line!r}")
        fields[key.strip()] = value.strip()
    name = fields.get("name", "")
    description = " ".join(fields.get("description", "").split())
    body = text[match.end() :].strip()
    if not NAME_RE.match(name):
        raise SkillError(f"{source}: name must be lower-case letters, digits, - or _")
    if not description or len(description) > DESCRIPTION_CHARS:
        raise SkillError(f"{source}: description must be 1-{DESCRIPTION_CHARS} characters")
    if not body or len(body) > BODY_CHARS:
        raise SkillError(f"{source}: body must be 1-{BODY_CHARS} characters")
    return Skill(name=name, description=description, body=body)


class SkillLibrary:
    """The skills the native loop can offer, by name."""

    def __init__(self, skills: Iterable[Skill] = ()):
        self._skills: dict[str, Skill] = {}
        for skill in skills:
            if skill.name in self._skills:
                raise SkillError(f"two skills are named {skill.name!r}")
            self._skills[skill.name] = skill

    @classmethod
    def from_dir(cls, folder: Path = SKILLS_DIR) -> SkillLibrary:
        """Load every ``*.md`` file in ``folder``; a missing folder gives an empty library.

        Raises:
            SkillError: A file that does not parse, or two files with one name.
        """
        if not folder.is_dir():
            return cls()
        files = sorted(folder.glob("*.md"))
        return cls(parse_skill(f.read_text(encoding="utf-8"), f.name) for f in files)

    def names(self) -> list[str]:
        """Skill names, sorted."""
        return sorted(self._skills)

    def get(self, name: str) -> Skill | None:
        """The skill called ``name`` (case and spaces ignored), or None."""
        return self._skills.get(name.strip().lower())

    def catalog(self) -> str:
        """The catalog for the system prompt, sorted by name; "" when there are no skills."""
        if not self._skills:
            return ""
        lines = [f"- {s.name}: {s.description}" for s in map(self.get, self.names()) if s]
        return "\n".join([CATALOG_HEADING, *lines])


@lru_cache(maxsize=1)
def default_library() -> SkillLibrary:
    """The shipped skills in ``config/skills/``, loaded once per process.

    Reason: a broken skill file must not take chat down, so it is logged and the loop runs
    with no skills (the tests load every shipped file, so this only catches local edits).
    """
    try:
        return SkillLibrary.from_dir(SKILLS_DIR)
    except (OSError, SkillError) as exc:
        logger.error("Skills not loaded: %s", exc)
        return SkillLibrary()
