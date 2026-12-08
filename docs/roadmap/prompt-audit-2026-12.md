# Native system prompt audit (C5, December 2026)

The native loop's system prompt (`NATIVE_SYSTEM_TEMPLATE` in
`agents/native_loop_support.py`, about 2,270 characters) is sent on every turn, so
each rule in it costs context on every turn and can change behaviour on every turn.
This audit records why each paragraph stays, and what moved out.

The rule for the future: a paragraph that only matters for one kind of task goes in a
skill (`config/skills/*.md`), which the model loads with `load_skill` when the task
fits. A paragraph stays only when the model needs it before it knows what the task
is, or on most turns.

## What moved

Nothing left the prompt in this change. The coding guidance that the plan asked for
(structure, self-check, installs, what was tested) never was in the prompt; it is new,
and it lives only in `config/skills/coding.md`. The prompt gains only the catalog
after it (about 190 characters, placed after the static prompt so the prefix stays
byte-identical).

## Paragraph by paragraph

| Paragraph | Verdict | Reason |
|-----------|---------|--------|
| Identity: WITS, local, model, tools | Stays | Every turn; the model names itself and its model from this. |
| Answer in the reply by default; writing is the model's own work; write_long_text | Stays for now | It stops refusals ("beyond my tools") before the model knows the task is writing, so a skill would load too late. The write_long_text sentence could move to a writing skill once a PC golden run shows the tool gate (C5a) alone keeps it from over-triggering. |
| Use a tool when the request needs outside facts; document_search | Stays | Decides tool versus no tool on every turn. |
| Save to a file only when asked; then do it without asking | Stays | Covers code, sites and writing alike; the coding skill repeats it for code. |
| Own source code is the project folder | Stays | Self-knowledge questions come with no task type to load a skill for (golden `owner-self-*` cases). |
| Never state numbers or results that did not come from a tool | Stays | Every turn; the main guard against made-up counts. |
| Never say something was done unless a tool did it | Stays | Every turn; owner regression cases depend on it. |
| Refuse serious harm | Stays | Safety rules cannot wait for a skill load. |
| Structured tool calls; context block; find_tools | Stays | Format and lookup rules apply to every round. |

## Measuring it

Two golden cases measure the skill: `code-skill-structured` must call `load_skill`
and answer with functions (`def ` in the reply), and `code-question-no-skill` must not
load it for a plain question about code. Neither has run on the resident model yet.

## Next candidates, after a PC run

- The write_long_text sentence, into a writing skill (see above).
- The "own source code" paragraph, into a self-knowledge skill, if the
  `owner-self-*` cases still pass with it moved.
