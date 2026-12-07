---
title: "Held-out runs"
created: "2026-12-07"
status: "waiting for the first combined run"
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
