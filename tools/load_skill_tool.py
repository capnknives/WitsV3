"""load_skill: return a skill's instructions so the model can follow them this turn."""

from __future__ import annotations

from typing import Any

from core.base_tool import BaseTool
from core.skills import LOAD_SKILL, SkillLibrary, default_library


class LoadSkillTool(BaseTool):
    """Read one skill from config/skills/ by the name the catalog gives."""

    def __init__(self, library: SkillLibrary | None = None):
        super().__init__(
            name=LOAD_SKILL,
            description=(
                "Load the instructions for a skill listed in the system prompt, by its "
                "name, before starting work it covers."
            ),
        )
        self._library = library

    def _skills(self) -> SkillLibrary:
        return self._library if self._library is not None else default_library()

    async def execute(self, skill: str = "", **_: Any) -> str:
        """Return the skill's instructions, or an error naming the skills there are.

        Args:
            skill: The skill's name from the catalog.
        """
        library = self._skills()
        found = library.get(skill or "")
        if found is None:
            known = ", ".join(library.names()) or "none"
            return f"Error: no skill named {skill!r}. Skills: {known}."
        return f"Skill '{found.name}'. Follow these instructions for this request:\n\n{found.body}"

    def get_schema(self) -> dict[str, Any]:
        """Tool schema: one required ``skill``.

        Reason: not ``name``, which callers such as use_tool use for the tool's own name.
        """
        return {
            "type": "object",
            "properties": {
                "skill": {"type": "string", "description": "skill name from the catalog"},
            },
            "required": ["skill"],
        }
