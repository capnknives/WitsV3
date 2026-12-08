"""write_long_text: long-form writing driven by code, not by the chat loop (WP C5a).

The resident model has an 8,192-token context, so a long piece cannot be written part by
part inside one turn. This tool asks for a plan, then writes each section in a fresh
model call that sees only the brief, the plan and the end of the previous section, and
appends each section to ``<projects>/writing/<slug>.md`` as soon as it is written.

Writing quality (December 2026): the plan starts with notes (named characters and a
setting for a story; the reader and key points otherwise) that every section must keep
to, each section must cover a different event, each section reports in one line what it
covered so later sections do not retell it, and phrases the piece already repeats are
named so the next section avoids them.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import aiofiles

from core.base_tool import BaseTool
from core.llm_interface import LLMMessage
from core.text_repetition import repeat_share, repeated_phrases
from core.tool_context import tool_user_role

WORDS_PER_SECTION = 450
MIN_SECTION_WORDS = 40
MIN_CALL_SECONDS = 5
TAIL_WORDS = 120
OPENING_WORDS = 60
BRIEF_CHARS = 2000
TITLE_CHARS = 120
OUTLINE_LINE_CHARS = 160
NOTE_LINES = 4
NOTE_LINE_CHARS = 200
COVERED_KEEP = 5
COVERED_CHARS = 160
AVOID_PHRASES = 5
# Reason: room for the closing "COVERED:" line on top of the section itself.
COVERED_WORDS = 30
_RESERVED = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{i}" for i in range(1, 10)}
    | {f"lpt{i}" for i in range(1, 10)}
)
_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.):]|#+)\s+")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_NOTE_LABELS = frozenset(
    {
        "characters",
        "character",
        "cast",
        "setting",
        "place",
        "time",
        "world",
        "reader",
        "readers",
        "audience",
        "key points",
        "points",
        "tone",
    }
)
_COVERED_RE = re.compile(r"^[ \t*_#>-]*covered[ \t*_]*:[ \t*_]*(.*)$", re.IGNORECASE | re.MULTILINE)
_SYSTEM = "You are a skilled writer. Write only what is asked, with no commentary."


def section_count(target_words: int, max_sections: int = 14) -> int:
    """Sections for a piece: ceil(target / 450), clamped to 1..max_sections."""
    return max(1, min(max_sections, 14, math.ceil(target_words / WORDS_PER_SECTION)))


def output_cap(words: int) -> int:
    """num_predict for a section of ``words`` words: about 2.2 tokens a word, 300..1800."""
    return max(300, min(1800, round(words * 2.2)))


def slugify(title: str) -> str:
    """Lowercase ascii words joined by hyphens, at most 60 chars; never empty."""
    text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:60].strip("-") or "untitled"
    # Reason: Windows will not create a file named CON.md, COM1.md and so on.
    return f"text-{slug}" if slug in _RESERVED else slug


_NUMBERED_RE = re.compile(r"^\s*\d+[.):]\s+")


def _is_note_label(head: str) -> bool:
    return head.replace("*", "").replace("#", "").strip().lower() in _NOTE_LABELS


def _split_plan(text: str) -> tuple[list[str], list[str]]:
    """Split the model's plan into note lines and section lines.

    A note is a "Characters:", "Setting:", "Reader:" (and similar) line. A note label
    with nothing after it starts a block: the bulleted lines under it ("- Ana: a pilot")
    join that note until the next numbered line, so a character list is never read as
    sections.
    """
    notes: list[str] = []
    sections: list[str] = []
    block = ""
    for raw in _THINK_RE.sub("", text or "").splitlines():
        marked = _MARKER_RE.match(raw)
        line = (raw[marked.end() :] if marked else raw).replace("**", "").strip()
        head, sep, rest = line.partition(":")
        if sep and _is_note_label(head):
            label = head.replace("#", "").strip().capitalize()
            block = "" if rest.strip() else label
            if rest.strip():
                notes.append(f"{label}: {rest.strip()}")
            continue
        if block and line and not _NUMBERED_RE.match(raw):
            if notes and notes[-1].startswith(f"{block}:"):
                notes[-1] = f"{notes[-1]}; {line}"
            else:
                notes.append(f"{block}: {line}")
            continue
        block = ""
        if line and (marked or (sep and head.strip() and rest.strip())):
            sections.append(line[:OUTLINE_LINE_CHARS].rstrip())
    return [n[:NOTE_LINE_CHARS] for n in notes[:NOTE_LINES]], sections


def parse_outline(text: str, wanted: int, title: str) -> list[str]:
    """Section lines from the model's plan, at most ``wanted``.

    A line counts when it starts with a bullet or number, or reads "heading: summary";
    note lines (see ``parse_notes``) never count. Preamble such as "Here is the outline:"
    is skipped. When nothing parses, ``wanted`` generic sections named from the title are
    returned instead.
    """
    lines = _split_plan(text)[1]
    if not lines:
        return [f"Part {i} of {title}: continue the piece" for i in range(1, wanted + 1)]
    return lines[:wanted]


def parse_notes(text: str) -> list[str]:
    """The plan's note lines ("Characters: ...", "Setting: ...", "Reader: ..."), in order.

    At most ``NOTE_LINES`` lines of ``NOTE_LINE_CHARS`` characters; empty when the model
    wrote none, in which case the sections are written without notes.
    """
    return _split_plan(text)[0]


def split_covered(text: str) -> tuple[str, str]:
    """Split a section into its prose and the "COVERED:" line the model was asked for.

    Every "COVERED:" line is removed from the prose; the last one's sentence is returned
    (cut to ``COVERED_CHARS``), or "" when there was none.
    """
    found = [m.group(1).strip() for m in _COVERED_RE.finditer(text or "")]
    prose = _COVERED_RE.sub("", text or "").strip()
    covered = next((c for c in reversed(found) if c), "")
    return prose, covered[:COVERED_CHARS].rstrip()


def count_words(text: str) -> int:
    """Words in ``text``, split on whitespace."""
    return len(text.split())


def _clean(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


class LongWritingTool(BaseTool):
    """Write a long piece to a file, one fresh model call per section."""

    def __init__(self) -> None:
        super().__init__(
            name="write_long_text",
            description=(
                "Write a long piece (story, guide, article, report) to a file, section by "
                "section. Use it only when the owner names a length over about 600 words, or "
                "asks for a long piece to be saved. Not for step lists or answers wanted in the "
                "chat (answer in the reply), and not for code (write_file)."
            ),
        )
        self.config: Any = None
        self.llm_interface: Any = None
        # Reason: tests replace the clock to exercise the time limit without waiting.
        self.clock = time.monotonic

    def set_dependencies(self, config, llm_interface=None, memory_manager=None, **kwargs) -> None:
        self.config = config
        self.llm_interface = llm_interface

    def get_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "minLength": 3,
                    "maxLength": TITLE_CHARS,
                    "description": "short; used as file name",
                },
                "brief": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": BRIEF_CHARS,
                    "description": "owner's full request: topic, tone, must-haves",
                },
                "target_words": {
                    "type": "integer",
                    "minimum": 300,
                    "maximum": 6000,
                    "description": "words wanted; default 1200",
                },
            },
            "required": ["title", "brief"],
        }

    async def execute(
        self, title: str = "", brief: str = "", target_words: int = 1200, **kwargs: Any
    ) -> dict[str, Any]:
        # Reason: fail closed; with no tool context and no injected role the caller is
        # unknown, and only a known owner may write.
        if tool_user_role(kwargs.get("user_role")) != "owner":
            return {"success": False, "error": "write_long_text is only available to the owner."}
        # Reason: the guard rejects longer input; the cut is a second line of defence.
        title, brief = (title or "").strip()[:TITLE_CHARS], (brief or "").strip()[:BRIEF_CHARS]
        if len(title) < 3 or not brief or self.llm_interface is None:
            reason = "the writer is not ready" if brief and title else "a title and brief"
            return {"success": False, "error": f"Cannot write: needs {reason}."}
        target = max(300, min(6000, int(target_words or 1200)))
        config = self.config or _load_config()
        try:
            path, rel = await _new_file(slugify(title), config)
        except PermissionError as err:
            return {"success": False, "error": str(err)}
        written: list[str] = []
        try:
            return await self._write(title, brief, target, path, rel, config, written)
        except BaseException:
            # Reason: a cancelled or crashed call must not leave an empty file behind.
            if not written:
                path.unlink(missing_ok=True)
            raise

    async def _write(
        self,
        title: str,
        brief: str,
        target: int,
        path: Path,
        rel: str,
        config: Any,
        written: list[str],
    ) -> dict[str, Any]:
        limits = config.conversation.long_writing
        deadline = self.clock() + limits.max_seconds
        wanted = section_count(target, limits.max_sections)
        error = ""
        try:
            planned = await self._outline(title, brief, wanted, config, deadline)
        except Exception as exc:  # noqa: BLE001 - any model failure ends the piece
            planned, error = "", _failure(exc)
        outline = parse_outline(planned, wanted, title)
        plan = Plan(outline, parse_notes(planned))
        per_section = max(1, round(target / len(outline)))
        for idx in range(len(outline)):
            if error:
                break
            if self.clock() >= deadline:
                error = "time limit reached"
                break
            args = (title, brief, plan, idx, written, per_section, config, deadline)
            try:
                text, covered = split_covered(await self._section(*args))
                if count_words(text) < MIN_SECTION_WORDS:
                    text, covered = split_covered(await self._section(*args))
            except Exception as exc:  # noqa: BLE001 - failed, not retried, writing stops
                error = _failure(exc)
                break
            if count_words(text) < MIN_SECTION_WORDS:
                continue
            # Reason: without the model's own line nothing is added; the outline's "(written)"
            # mark already names the section, and repeating it would only cost prompt.
            if covered:
                plan.covered.append(covered)
            head = f"# {title}\n\n" if not written else "\n\n"
            async with aiofiles.open(path, "a", encoding="utf-8") as f:
                await f.write(head + text)
            written.append(text)
        if not written:
            path.unlink(missing_ok=True)
            why = error or "the model returned no usable text"
            return {"success": False, "error": f"Nothing was written: {why}."}
        body = "\n\n".join(written)
        words = count_words(body)
        result = {
            "success": True,
            "file": rel,
            "words": words,
            "sections": len(written),
            "target_words": target,
            "complete": not error and len(written) == len(outline) and words >= 0.8 * target,
            "opening": " ".join(body.split()[:OPENING_WORDS]),
            "repeat_share": round(repeat_share(body), 3),
        }
        if error:
            result["error"] = error
        return result

    async def _call(self, prompt: str, words: int, config: Any, deadline: float) -> str:
        from agents.native_loop_support import resident_model

        # Reason: max_seconds also bounds a single slow call, with a small floor so a call
        # started just before the limit still has a chance to answer.
        remaining = max(MIN_CALL_SECONDS, deadline - self.clock())
        reply = await asyncio.wait_for(
            self.llm_interface.generate_chat(
                [
                    LLMMessage(role="system", content=_SYSTEM),
                    LLMMessage(role="user", content=prompt),
                ],
                model=resident_model(config),
                num_ctx=config.ollama_settings.num_ctx,
                think=False,
                num_predict=output_cap(words),
            ),
            remaining,
        )
        return _clean(getattr(reply, "content", "") or "")

    async def _outline(
        self, title: str, brief: str, wanted: int, config: Any, deadline: float
    ) -> str:
        prompt = (
            f"Plan a piece titled '{title}'.\nBrief: {brief}\n\n"
            "First write two or three note lines. For a story: 'Characters:' the main "
            "characters, each with a name and one trait, and 'Setting:' where and when it "
            "happens. For anything else: 'Reader:' who it is for, and 'Key points:' what it "
            f"must cover.\nThen write exactly {wanted} numbered lines, one per section, in "
            "reading order, each as 'heading: one-sentence summary'. Each section covers a "
            "different event or point; no two sections cover the same ground. Output only "
            "these lines."
        )
        return await self._call(prompt, 40 * wanted + 120, config, deadline)

    async def _section(
        self,
        title: str,
        brief: str,
        plan: Plan,
        idx: int,
        written: list[str],
        words: int,
        config: Any,
        deadline: float,
    ) -> str:
        return await self._call(
            section_prompt(title, brief, plan, idx, written, words),
            words + COVERED_WORDS,
            config,
            deadline,
        )


class Plan:
    """The piece's plan: section lines, note lines, and what each written section covered.

    Reason: a plain class, not a dataclass. The tool registry runs each tools module
    without registering it in sys.modules, and a dataclass in such a module fails to
    build under postponed annotations, so the whole module (and write_long_text) would
    be skipped at startup.
    """

    def __init__(self, outline: list[str], notes: list[str], covered: list[str] | None = None):
        self.outline = outline
        self.notes = notes
        self.covered = covered if covered is not None else []


def section_prompt(
    title: str, brief: str, plan: Plan, idx: int, written: list[str], words: int
) -> str:
    """The prompt for section ``idx``: brief, notes, plan, what is covered, what to avoid."""
    outline = plan.outline
    # Reason: the outline goes in once; "(written)" marks the sections already done.
    lines = "\n".join(
        f"{i + 1}. {line}{' (written)' if i < idx else ''}" for i, line in enumerate(outline)
    )
    parts = [f"You are writing '{title}'.\nBrief: {brief}"]
    if plan.notes:
        notes = "\n".join(plan.notes)
        parts.append(f"Notes (keep to these; use the same names throughout):\n{notes}")
    parts.append(f"Outline:\n{lines}")
    if plan.covered:
        # Reason: only the latest few, so the prompt stays bounded on a 14-section piece;
        # the outline's "(written)" marks still name every earlier section.
        done = "\n".join(f"- {c}" for c in plan.covered[-COVERED_KEEP:])
        parts.append(f"Already covered (do not retell these events):\n{done}")
    if written:
        tail = " ".join(written[-1].split()[-TAIL_WORDS:])
        parts.append(f"The previous section ended:\n...{tail}")
        overused = repeated_phrases("\n".join(written), limit=AVOID_PHRASES)
        if overused:
            quoted = ", ".join(f'"{p}"' for p in overused)
            parts.append(f"Phrases already used too often; do not use them again: {quoted}")
    ending = (
        "This is the last section: bring the piece to its end."
        if idx == len(outline) - 1
        else "Do not end the piece; later sections follow."
    )
    parts.append(
        f"Write section {idx + 1} of {len(outline)} only, about {words} words. Prose "
        "only, continuing smoothly; show events through what the characters do and say "
        "where the piece is a story; something new must happen in this section. No "
        f"headings unless this kind of text needs them, no title, no commentary. {ending} "
        "Then, on its own last line, write 'COVERED:' and one sentence saying what "
        "happens in this section."
    )
    return "\n\n".join(parts)


def _failure(exc: BaseException) -> str:
    """Short reason naming the exception type only (its text may be long or private)."""
    if isinstance(exc, asyncio.TimeoutError):
        return "time limit reached"
    return f"model call failed ({type(exc).__name__})"


def _load_config() -> Any:
    from core.config import load_config

    return load_config()


async def _new_file(slug: str, config: Any) -> tuple[Path, str]:
    """Reserve a new file under <projects>/writing; never an existing one.

    Raises:
        PermissionError: The path fails the write check write_file uses.
    """
    from core.path_access import check, resolve_write_path

    folder = resolve_write_path("writing", config).resolve()
    for n in range(1, 1000):
        rel = f"writing/{slug}{'' if n == 1 else f'-{n}'}.md"
        path = await check(resolve_write_path(rel, config), "write", config=config)
        if path.parent != folder:
            raise PermissionError(f"Refusing to write {rel}: outside the writing folder")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.open("x", encoding="utf-8").close()
        except FileExistsError:
            continue
        return path, rel
    raise PermissionError("Refusing to write: too many files with this title")
