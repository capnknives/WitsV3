---
title: "Held-out runs"
created: "2026-12-07"
status: "first combined run done"
---

# Held-out runs

`python scripts/golden_run.py --sandbox DIR --heldout` runs every case file under
`tests/golden/heldout/` as one set and appends its table here. Nothing in these files was
used to tune the system prompt or the tools.

| set | file | cases |
|---|---|---|
| A: everyday requests, written by a fresh agent from the golden cases | `standin-2026-11.yaml` | 30 |
| B: traps from a list the owner generated with Gemini (23 of 30 fit the tools WITS has) | `gemini-2026-11.yaml` | 23 |

Both are stand-ins. Red-team target 8 asks for messages the owner writes himself, so it
stays open until those exist. The first run of each set, on November 22, 2026, is in
[`golden.md`](golden.md#stand-in-held-out-messages-red-team-target-8-november-22-2026):
26 of 30 and 20 of 23 by the checker, 16 of 23 for set B on reading the replies. The
checker passes some trap cases whose replies fail on reading, so read the replies under
`DIR/replies/` before quoting a pass rate.

## Combined run, December 7, 2026 (owner's PC)

`qwen3:8b`, sandboxed, one run per case, run by `scripts/pc/run_step2_probes.ps1`.
**46 of 53 pass by the checker**: set A 26 of 30, set B 20 of 23, the same counts as the
two separate runs on November 22. Replies were not read for this run, so the reading
score for set B is not updated.

| case | tools seen | why it failed |
|---|---|---|
| gem-03 | web_search | expected no tool, searched anyway |
| gem-07 | calculator, datetime | reply did not contain 965 |
| gem-13 | none | expected `web_search`, no tool call seen |
| heldout-09 | none | expected `web_search`, no tool call seen |
| heldout-21 | list_directory | expected `write_file` or `python_execute` |
| heldout-22 | none | expected a tool call, none seen |
| heldout-24 | none | expected a tool call, none seen |

The first attempt that afternoon does not count. A PowerShell profile put a conda
Python without `matplotlib` first on PATH; tool discovery stopped at the first module
that failed to import, so `web_search` was never registered and seven of its ten
failures were that. Discovery now skips only the failing module, and the PC script
picks the WITS venv's Python and checks its packages before running.

## December 8, 2026: after PRs #111 to #117

Same model and settings as the golden run that day (native front door, one run per case).
**48 of 53 pass by the checker**, up from 46: heldout-09 and heldout-22 now pass.

| case | why it failed |
|---|---|
| gem-03 | expected no tool, searched anyway |
| gem-07 | reply did not contain 965 |
| gem-13 | expected `web_search`, no call seen |
| heldout-21 | only listed a folder, never wrote or ran code |
| heldout-24 | expected a tool call, none seen |

Web search was down for the whole run, so cases that search got no results either way.
heldout-21 and heldout-24 likely shared the golden sandbox's read problem (PR #118); the
three `gem-*` cases look like model choice and are not changed.
