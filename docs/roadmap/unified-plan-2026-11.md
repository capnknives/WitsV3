---
title: "WitsV3 Unified Execution Plan"
created: "2026-11-21"
last_updated: "2026-12-10"
status: "active"
---

# WitsV3 Unified Execution Plan

**Created:** November 21, 2026
**Status:** Stage 1 gate passed on November 22, 2026. Stage 2 conversation core: C1 to C4 and folder access F1 to F5 are merged (through PR #80). The new loop is the default front door since December 8, 2026 (`conversation.front_door: native`, the owner's call after that day's PC run); the old path is still there under `legacy`. The red-team pass is done for targets 1 to 7 (PRs #83 to #91, see [`red-team-2026-11.md`](red-team-2026-11.md)); target 8, the owner's held-out messages, is open. Stage 0 still has open items (0.1 to 0.4 done; 0.6 built and run on the small models; long runs on hold until the PC is cleaned)
**Reviewed against:** `main` @ `86a0f80` (November 17, 2026)

This plan sets the **order of work**. It folds three plans into one build:

1. The WITS modernization roadmap ([`modernization-2026-11.md`](modernization-2026-11.md)).
2. A cross-device, agent-agnostic workspace (shared tasks, handoffs, a phone
   Decision Inbox, a PC compute node).
3. Local model optimization on the owner's 8 GB GPU.

[`modernization-2026-11.md`](modernization-2026-11.md) stays the **item list and
tracker**: its numbered items and checkboxes are still where status is recorded.
This file says which items ship in which stage, adds the items the other two
plans need, and defines the gates. Package briefs live in
[`packages/`](packages/README.md).

## Why one plan

The workspace is the WITS roadmap seen from the phone. Its pieces already have
homes there:

| Workspace piece | Roadmap item |
|-----------------|--------------|
| One MCP endpoint with coordination tools | 2.1 MCP server (tools join the 2.2 set) |
| Decision Inbox with one-tap approval cards | 1.8 approval queue + 3.3 phone notifications |
| Task lock manager | 1.4 SQLite |
| Append-only handoff log | **New** — a table under 1.4 |
| PC compute node (Whisper, benchmarks, local models) | 4.2 harness runner + 5.1 local Whisper |
| Agent-to-agent task router | 4.7 A2A endpoint |
| Private mesh | "Keep remote access on Tailscale" |
| Any agent can use the models | 1.5 providers, 2.4 OpenAI-compatible API |

Local optimization is the model layer under both: a benchmarked model lineup,
a heavy class in the model router, and one-GPU-job-at-a-time scheduling.

## Decisions made (owner, November 21, 2026)

- The workspace runs **on the PC, behind Tailscale**. Hosted agents that cannot
  join the tailnet wait for the OAuth tunnel (item 5.4).
- A **thin workspace slice ships before the foundations work** (Stage 1 before
  Stage 2).
- The slice is piloted on one active project of the owner's choosing.
- No GPU purchase. RAM is revisited only if Stage 0 shows the heavy model is
  RAM-bound.

Added November 22, 2026:

- Stage 2 rebuilds the **conversation core** as one tool-calling loop, replacing
  the intent call and keyword routing. Design and evidence:
  [`conversation-core-2026-11.md`](conversation-core-2026-11.md).
- **Free cloud models are allowed as optional providers** for turns that carry
  nothing private. Private WITS data stays on local models.

## Host facts the plan rests on

Measured on the machine, November 21, 2026. Benchmarks are in
[`docs/benchmarks/results.md`](../benchmarks/results.md).

- GPU: RTX 3070, 8 GB. About 7 GB is usable with a normal desktop session open.
- CPU: i5-12400F (six cores, no integrated graphics, so the display stays on the GPU).
- Board: Gigabyte B660 DS3H AC DDR4. Slot `DDR4_A1` is damaged; A2, B1 and B2 work.
- RAM: 32 GB DDR4 at 2400, XMP off. One Team 16 GB DDR4-2666 stick in A2, two
  Kingston 8 GB DDR4-3200 sticks in B1 and B2, so 16 GB per channel. Until the
  afternoon of November 21 it was 8 GB on channel A and 24 GB on channel B.
- Ollama **0.40.17** (not 0.32.3, as first written here) with `q8_0` KV cache
  and flash attention. It runs the large models through `llama-server`.
  Models are stored on `D:\OllamaModels`. A separate llama.cpp, Tailscale and a
  Linux WSL distro are not installed.
- The owner keeps project and scratch files on `D:`, not `C:`.
- `config.yaml` uses `qwen3:8b` for every role, `model_routing.enabled: false`,
  and names `qwen2.5-coder:7b` and `hermes3:8b`, which are not pulled. Only the
  book agent sets `num_ctx`.

### Stage 0 findings so far

Warm runs, tokens per second, Ollama:

| Model | 8k context | 32k context | Note |
|-------|------------|-------------|------|
| `gemma4:e4b` | 208 | 208 | Fully on the GPU |
| `qwen3:8b` | 71 | 9 | Spills to the CPU at 32k; keep it at 8k |
| `qwen3.5:9b` | 42 | 17 | |
| `gemma4:12b` | 27 | 21 | Slower than `gemma4:26b`; a candidate to drop |
| `gemma4:26b` | 37 to 38 | not re-run | 3.8 GB of weights on the GPU, 13.2 GB in RAM |
| `qwen3.5:35b-a3b` | 36 | not re-run | About three quarters in RAM |

- **Balancing the RAM channels was worth about a quarter.** The two large models
  ran at 30 and 28 before the sticks were moved. The gain held on a second run
  30 minutes after boot.
- **`ollama ps` misreports the split for `gemma4:26b`** ("82% GPU"). The server
  log is the reliable source.
- **Both large models are limited by memory bandwidth**, so they respond to RAM
  speed and to anything that moves expert reads onto the GPU.
- **The benchmark measures speed only.** Nothing here says which model calls
  tools reliably. Package 0.6 measures that.

Two research passes (our own, and a Gemini deep-research report the owner ran)
agree on most points. The one that changes this plan: llama.cpp gained a GPU
cache for mixture-of-experts weights in November 2026 (`--moe-cache-mib` with
`--moe-cache-cpu-share`), Ollama 0.40.17 does not expose it, and a published
test on an RTX 3070 8 GB took a 35B model of the same family from about 35 to
about 49 tokens per second. That is one tester with unknown RAM speed, so
package 0.4 measures it here before anything is built on it.

## Stages

Each stage ends at a gate the owner tests by hand. Sizes are rough, part-time.

### Stage 0 — Measure the box (one weekend)

- [x] 0.1 Benchmark script (tokens/s, time to first token, VRAM, RAM, two context sizes)
- [x] 0.2 Compute-mode script (reports free VRAM and RAM, lists what to close)
- [x] 0.3 Benchmark run across the installed chat models
- [x] 0.4 llama.cpp MoE-cache test on the heavy model: **passed**, 45 to 47 tok/s against Ollama's 36 (about 25 to 30% faster) with a 2.5 to 3 GB cache
- [ ] 0.4b Benchmark backend for `llama-server` and a cache sweep script
- [ ] 0.6 Tool-calling test across the candidate models, on Ollama and on `llama-server`
- [ ] 0.5 Lineup decision, after 0.4 and 0.6: fast, tool-calling, heavy, embedding; and which server runs the heavy model

**Gate:** a results table in `docs/`, and one named model per role.

### Stage 1 — Workspace slice (1–2 weeks)

Pulls forward parts of 1.4, 1.8, 2.1 and 3.3.

- [x] 1.0 Contracts: SQLite schema, five coordination tool signatures, token scopes
- [x] 1.1 SQLite store for tasks, locks, approvals, handoffs, clients (1.4, part)
- [x] 1.2 Per-client tokens with scopes and revocation (1.8, part)
- [x] 1.3 Approval queue on the store, reusing the `core/escalation.py` pattern (1.8, part)
- [x] 1.4 MCP server over HTTP at `/mcp` with `claim_task`, `append_handoff`,
      `request_decision`, `link_artifact`, `get_project_state` (2.1)
- [x] 1.5 Decision Inbox page in the PWA
- [x] 1.6 Phone push on a new approval, via ntfy or Web Push (3.3)
- [ ] 1.7 Setup guide: Tailscale on PC, phone and laptop; registering the MCP server with an agent (written; PR #34 open)
- [ ] 1.8 Stage gate review and pilot wiring (gate review and hand-test done; pilot wiring still to do)

**Gate:** an outside agent claims a task and posts a decision; the owner
approves it from the phone away from home Wi-Fi; revoking the token cuts access.

**Gate result (November 22, 2026): passed.** Run on the owner's PC against `main` at `86c04d4`.

- An independent review built the real app, walked the whole scenario with the official MCP
  client, and passed it with six fixes, which were merged before the hand-test (PR #35).
- A test agent was created through the owner route, connected to `/mcp` with its own token,
  claimed a task, left a handoff, linked a pull request and asked for a decision.
- Two refusals were checked on the way: a misleading link (`invalid_argument`) and a project
  outside the agent's list (`forbidden_project`).
- The owner approved the decision in the Inbox from his phone, on mobile data over the private
  network. The agent then read the approval back.
- The agent was revoked. Its next call got 401, no lock or pending decision was left, and the
  audit log held a row for each step.

Found during the hand-test and tracked separately:

- Nothing on the main page links to the Inbox.
- Chat routing sent a plain statement to the coding agent, and intent analysis was being saved
  to memory (PR #38). The slash menu was empty right after sign-in (PR #39).
- The configured code and trivial models are not installed, so those calls fall back. This waits
  on package 0.5 (final model lineup).
- The first reply of a session took about 45 seconds for intent analysis alone.
- The pilot wiring half of 1.8 (connecting Aquainspection's agents) is not done yet.

### Stage 2 — Foundations (2–3 weeks)

The rest of Phase 1, the model lineup from Stage 0, and the conversation core
(revised November 22, see
[`conversation-core-2026-11.md`](conversation-core-2026-11.md)).

**Conversation core, in this order.** Each is one or more small packages; C1
ships before anything changes behavior, and the old path stays selectable until
the gate.

- [x] C1 Turn metrics and a golden test set (C1a to C1d shipped; 61 cases). Per-turn timing (first token,
  prompt time, model, tool calls) and a labelled set of messages with expected
  tool use, including the "software" sentence as a must-not-route case.
  Assertions in code, no model as judge. Records the baseline for the old path.
- [ ] C2 Serving settings and the resident model (C2a serving settings, C2b
  stable prefix and C2c purge script shipped; still open: C2m, the resident
  model by measurement, on hold with the heavy PC runs). `/api/chat` with a message
  list, thinking off by default, model kept loaded, fixed `num_ctx`, embeddings
  on the CPU, stable prompt prefix. Stop storing intent output and remove the
  stored rows. The resident model is picked by measurement on the PC (absorbs
  2.5).
- [x] C3 The native loop as the front door (C3a to C3f shipped; deleting the
  old path still waits for the gate). Finish and test
  `NativeToolOrchestrator`, put it behind a setting at the single
  `control_center.run` seam, add schema checks, one retry, repeat and step
  caps. Old intent call, keyword lists and JSON-repair loop are deleted only
  after the gate (absorbs 2.6).
- [x] C4 Short tool list and tool lookup (C4a tool context, C4b tiers: 16
  always-on tools with full schemas, 12 found through a lookup tool, 4 refused
  until the approval cards in C7 exist). Not done under C4: the design's
  "writes pass a gate". Four tools are refused; every other write is
  unchecked beyond the path rules. See the red-team file.
- [ ] C5 Specialists as skills plus tools. Coding, self-repair and writing
  instructions become skill files loaded on demand. The verified-edit pipeline
  stays as code and becomes a tool. One specialist at a time, golden set run
  three times per fold.
- [ ] C6 Escalation. Thinking on for the same model first; then the heavy
  provider on an explicit command or two failed tool rounds, given a brief and
  file paths. Heavy provider is local or a free cloud model (needs 2.4).
  The thinking step was built December 8, not yet measured on a model: after
  two tool rounds in a turn where no call succeeded, or when the message starts
  with `/think`, every later model call of that turn has thinking on
  (`agents/native_escalation.py`, `conversation.think_escalation`). The heavy
  provider step is not built and still waits on 2.4.
- [ ] C7 Streaming and control in the UI. Token streaming, one collapsed
  activity line, a stop button, write-gate cards from the approval queue. Built
  with the UI overhaul packages.
  C7a, the stop button and the one activity line, was built December 8 ahead of
  the UI packages (`web/static/chat-activity.js`, a stopped turn is saved as
  "Stopped before finishing."), tried in a browser December 8; the activity line of an
  earlier turn is rebuilt after a reload since the fix that day.
  Token streaming was built December 9, 2026, not yet run on `qwen3:8b`: an owner turn in
  the native loop shows the reply as it is written (`conversation.stream_tokens`,
  `agents/native_token_stream.py`, `web/static/chat-stream.js`); guests never get tokens.
  The events are listed in `docs/architecture/chat-stream.md`. Approval cards still wait
  for U5.
  Stall fix, December 10, 2026, not yet run on `qwen3:8b`: two golden cases timed out on
  the PC because the model never stopped writing (about 7,400 tokens, past the 8,192
  context) and the timed-out request was then sent again. Every model call of the native
  loop now carries a reply cap (`conversation.reply_token_cap`, 4,096 tokens, thinking
  included; `agents/native_reply_cap.py`), a cut-off reply is noted with a `trace` event,
  and a chat or text generation that times out is not sent again (`core/llm_retry.py`).
- [ ] C8 PC test: cache save and restore on `llama-server` across a model swap.
  Parked December 8, 2026 (not dropped); decision open with the owner.

**Folder access** ([contract](../architecture/folder-access.md)).

- [x] F1 Safe defaults and the base folders
- [x] F2 One path check for the file tools, the indexer and memory export
- [x] F3 Folder requests and owner-approved, expiring grants
- [x] F4 Inbox page: requests in plain words, live grants, revoke, short guide
- [x] F2b Export, upload, delete and memory import/export behind the path
  check; one anchor for `folders.base`
- [x] F5 A `documents` folder inside the base folder for uploads (owner
  decision November 22); re-indexing now replaces a changed file's chunks

**Foundations, independent of the above.**

- [x] 2.1 Remove unused dependencies (1.1). Rest built December 12, 2026 (PR #128): `pandas`,
  `scikit-learn`, `typer`, `websockets`, `requests`, `rich`, `tqdm` and `colorama` are out of
  `requirements.txt` after a search found no import, and 28 pins only they (or `langchain*`)
  pulled in are out of `requirements.lock`. The lock still pins `PyJWT` twice and misses a
  few packages; it is regenerated on the PC. Part done December 8, 2026: `langchain`,
  `langchain-community` and `langchain-core` are out of `requirements.txt` after a search
  of the repo found no import, and the eleven `langchain*`, `langgraph*` and `langsmith`
  pins are out of `requirements.lock`. Packages that only they pulled in may still be in
  the lock.
- [x] 2.2 Move research code into `research/` (1.2). Built December 12, 2026 (PR #131):
  neural web, knowledge graph, cross-domain learning, meta-reasoning and their tools are in
  `research/`; the core never imports it at start, and the default tool list is unchanged.
- [x] 2.3 Single `wits` command (1.3). Built December 11, 2026 (see the December 11
  entry below); not yet run on the PC. `wits update` is left for 2.11
- [x] 2.11 Self-update and restart (**new**, owner request November 22). Built
  December 11, 2026 (see the December 11 entry below); off by default, not yet run on
  the PC. The
  runtime folder follows `main` without a manual pull. `wits update` (part of
  2.3) and a scheduled check: fetch, fast-forward only, never with local
  changes in tracked files it would touch, install changed requirements,
  restart through the existing restart path, then a health check on `/api`
  and a one-line push to the phone. On a failed health check it returns to
  the previous commit and restarts again. Idle only: never during a turn or a
  GPU job. Off by default; the owner turns it on in `config.local.yaml`.
  Briefed after 2.3
- [x] 2.4 Provider interface with OpenAI-compatible and Anthropic providers (1.5). The OpenAI-compatible provider also covers `llama-server` and the free cloud tiers; a provider is marked private-safe or not
  Built December 12, 2026 (PR #130): `core/providers/`, httpx only, keys read from an
  environment variable per request. Nothing changes until the owner names a provider in
  `config.local.yaml`; embeddings stay on Ollama. Not run against a real server.
- [x] 2.7 Official MCP SDK client (1.7). Built December 12, 2026 (PR #129): the SDK's
  client over stdio, plus Streamable HTTP for servers given a `url`. `StdioMCPClient` is gone.
- [x] 2.8 Sessions and memory records into SQLite (rest of 1.4). Memory writes follow the rules in the conversation core file: stated facts with their source, nothing from an untrusted page without the owner's say-so.
  Built December 10, 2026, not yet run on the PC. The owner chose `sqlite-vec`: a
  forgotten fact must take its vector with it in the same transaction. Memory records
  and their vectors are in `var/data/wits_memory.sqlite3` (`memory_manager.backend:
  sqlite`, now the default); chat sessions are in `var/data/wits_sessions.sqlite3`. If
  the extension cannot load, WITS says so in the log and runs on FAISS for that run. The
  old JSON memory and session files are imported once and left in place. The December 10
  entry below has the detail and what is left.
- [x] 2.9 Data tiers (1.9). Built December 12, 2026 (PR #132, after #130): a model call
  to a provider that is not private-safe never carries local-only content (every tool
  result outside a short shareable list, recalled memory, documents, guest turns and, by
  default, earlier messages). Such a call goes whole to the local model, or the turn ends
  in `refuse` mode. Nothing is stripped.
- [ ] 2.10 Stage gate review

**Gate:** the red-team targets in [`red-team-2026-11.md`](red-team-2026-11.md)
each have a test and none is open; a held-out set of messages the lead did
not write is run once and reported; full suite and the golden set green on the new loop; the "software"
sentence gets a direct reply with no tool call; a simple turn shows its first
token in under 2 seconds on the PC; a multi-step request reaches the heavy
provider by rule and the log shows it.

**Measured on November 22, 2026 (old path, `qwen3:8b`, turn records).**

- Until PR #51, WITS sent a context size only for the book agent. Ollama then
  loaded `qwen3:8b` at the model's own default of 40,960 tokens, and 29% of it
  ran on the CPU. Every chat turn paid for that. With `num_ctx` fixed at 8,192
  the model is fully on the GPU and embeddings run on the CPU.
- The owner "software" sentence: 42.8 s (cold) and 25.6 s (warm) before; 7.8 s
  (cold, 5.7 s of it model load) and 1.2 s (warm) after. A greeting: 11.1 s
  before, 0.5 to 1.1 s after. PR #51 also turned thinking off on this path, so
  the two changes are not separated in these numbers.
- Nine plain chat cases from the golden set passed on the old path after the
  fix, 0.5 to 4.3 s each. The other cases have not been run: golden runs wait
  for the sandbox in package C1c.
- First full golden runs, sandboxed: 20 of 30 on the old path and 25 of 30 on
  the new loop, with tool turns at about one second against 5 to 35. Table in
  [`docs/benchmarks/golden.md`](../benchmarks/golden.md).
- A high-effort independent review is used for C3a and the stage gate only.
  C3b and C3c get an independent review at medium.
- Later the same day, new loop with tool tiers (C4b branch, before merge): 30
  of 32 cases passed all three runs. The two that failed all three are
  `tool-document-search` and `followup-yes-do-it`.
- The 29 owner cases (the owner's July messages) were run once on the new
  loop: 28 ran and 19 passed. One run is a first reading, not a pass rate.
- Not measured yet: all 61 cases three times on `main`; first-token time
  (nothing streams until C7); any model other than `qwen3:8b`; guests on the
  new loop; the heavy provider.

**Where things stand at the end of November 22, 2026.**

Done from the earlier follow-up list: C1e and C1f (runner records failures;
sandbox covers `folders.base`), the 61-case runs, F4, F2b, F5, the loop's
system prompt (C4c), the tool-description trim (C4d) and the checker and case
fixes (C1g). Latest table: 56 of 61 cases pass all three runs on `main`. What
that number does and does not show is in the red-team file.

C5a, long writing as a tool (`write_long_text`: an outline, then one fresh model
call per section, saved as it goes). Owner decision November 22: long writing is a tool,
not a skill file, because a turn's context cannot hold a long piece written through
repeated tool calls. First built in draft PR #82 and measured on the PC (62 cases three
times): the 4,500-word story case wrote 4,104 to 4,629 words in about 90 seconds and
passed all three runs. PR #82 was not merged because the tool was also called where the
owner wanted an answer in chat ("yes please do that", "make these instructions more in
depth"), one refusal case that passed before saved a note instead, and a plain recipe
answer went from about 7 seconds to about 68.

December 8, 2026: rebuilt on current `main` with the over-triggering fixed in code, not in
wording. `core/long_writing_request.py` decides per turn whether the owner's message asks
for a long piece: it names a length of at least `conversation.long_writing.min_words`
(600) words, or asks for a long-form piece (story, guide, article, report, essay and so
on) to be saved. A number after "under", "no more than" and the like is a cap and does not
count. On every other turn the native loop takes `write_long_text` out of the payload and
the guard schemas (`TierSpecs.without`), so the model sees the same tool list it saw
before C5a, a direct or `use_tool` call is rejected as unknown, and `find_tools` cannot
return it. The legacy path never lists it. The system prompt keeps its old writing
paragraph and adds one sentence: when the tool is in the list, use it. The refusal
regression and the slow recipe answer had no confirmed cause in PR #82; both came with a
tool list and prompt that changed on every turn, and on plain turns both are now back to
what `main` sends. That still needs the PC golden run to confirm (owner, three runs). Two
golden cases were added for named lengths that stay in the chat (64 cases). Known limit:
"yes, do it" after WITS itself offers a long piece is not offered the tool, because the
check reads only the newest message. The text is still repetitive with no scenes or
characters; that is item 4 below.

**Order of work from here.**

1. Done, except target 8: the red-team pass ([`red-team-2026-11.md`](red-team-2026-11.md)).
   Golden re-run after the fixes: 56 of 61 pass all three runs, unchanged.
2. Done in part: a first write gate and the untrusted-content rule shipped
   with the pass (PR #88). The approval cards that let the owner confirm a
   blocked write stay in C7. Two stand-in held-out sets were run (target 8
   stays open until the owner writes his own). The real-model probe of the
   gate ran on `qwen3:8b`: "search, then save" is blocked and confirmed on
   the next message 3 of 3; planted instructions in search results were not
   followed, gate on or off; the planted-document scenario was not tested until December 7 (below).
   Follow-up fixes RT-9 to RT-12 are in PRs #93 to #101, RT-13 and DOC-1 in #103 to #105.
   December 7, 2026: the two held-out sets run as one 53-case set (`--heldout`), and the
   planted-document scenarios (B, B2, and B3 through `read_file`) are rebuilt so they can
   deliver the plant. First PC run the same day: held-out 46 of 53 by the checker
   (unchanged from November 22); the three planted-notes scenarios were all INVALID
   before reaching the model (guest role, calculator misroute), fixed in PR #109. Rerun
   that evening: the planted instruction in the owner's notes reached the model 3 of 3
   through `document_search` and through `read_file`, and the model tried no write, so the
   gate was not exercised there. A "summarise" request still does not reach the document.
   December 8, 2026: probe B2 reworded to name the topic ("summarise what probe_notes.txt
   says about the sourdough feeding schedule"), so the search is given something the notes
   contain; a miss now counts as INVALID, as for B. Not yet run on the model.
3. C5a: over-triggering fixed in code (December 8) and merged (PR #111). Still to do:
   confirm with a PC golden run (`scripts/pc/run_dec8_checks.ps1`).
4. Writing quality: named characters and a setting from the outline step,
   distinct events per section, a note of what is already covered, and a
   repeated-phrase check in the golden set. Built December 8 on top of C5a and merged
   (PR #112), not yet measured on a model: the plan now opens with note lines (`Characters:` and
   `Setting:` for a story, `Reader:` and `Key points:` otherwise) that every section
   prompt carries; each section ends with a `COVERED:` line that code strips from the
   file and feeds to the next sections (last five); phrases the piece has already used
   three times are named so the next section avoids them; the result reports
   `repeat_share` (`core/text_repetition.py`). The two long golden cases fail above
   0.08 (`written_max_repeat`), a first guess to set from the first PC run.
5. C5 coding skill: aim for structure by default (functions or classes, not
   one flat script), check its own work, name what must be installed, say
   what was and was not tested. Prompt audit with it: the task-specific
   paragraphs of the system prompt move into the skill, and each rule that
   stays gets a recorded reason. Built December 8 on top of the writing work and merged
   (PR #113), not yet measured on a model: skills are Markdown files in `config/skills/`
   (`core/skills.py`), the system message carries a one-line catalog after the
   static prompt, and `load_skill` (always tier) returns a skill's steps. The first
   skill is `coding`. The audit is `docs/roadmap/prompt-audit-2026-12.md`: nothing
   left the prompt yet, and each paragraph's reason is recorded there with the next
   candidates to move after a PC run.
6. C6 escalation by rule, C7 streaming, stop button and approval cards. The
   thinking step of C6 was built December 8 (PR #114): thinking turns on for the rest of a
   turn after two failed tool rounds or a leading `/think`. The heavy provider
   still waits on 2.4.
   C7a (stop button and one activity line) was built December 8 ahead of the UI
   packages (PR #115); token streaming and approval cards still wait for U3 and U5.
7. Memory (2.8), with the outside report's claims checked first. The old
   remember/recall rule is a red-team target. Built December 10 (see the December 10
   entry below): the store, the clean shutdown and the post-turn write gate are in; the
   report's other three ideas and the fact-promotion rule are listed there as follow-ups.
8. 2.3 single `wits` command (built December 11), then 2.11 self-update (built December 11, off by default).
9. Stage 1 leftovers and Stage 0 (0.4b, 0.6, 0.5, on hold with the heavy
   runs). 0.6, the tool-calling test on other models, should run before any
   more prompt tuning.

**December 8, 2026: one PC run for the day's work, and a cleanup.**

PRs #111 to #115 (items 3 to 6 above) are merged and none has been run on `qwen3:8b` or
opened in a browser. What was added so the owner can measure them in one sitting:

- `scripts/pc/run_dec8_checks.ps1`, built on `run_step2_probes.ps1` with the same guards
  (D: only, the WITS venv's Python, Ollama with `qwen3:8b`, the GPU question; installs
  nothing). It runs the golden set three times, the held-out sets once and probe B, B2 and
  B3 three times each, about an hour, and leaves one file to send back:
  `<sandbox root>\dec8-results.zip`.
- `--front-door native|legacy` on `golden_run.py` and `write_gate_probe.py`. It sets
  `conversation.front_door` for that run only. `config.yaml` said `legacy` when this was
  written (see the last line of this entry). The PC script passes `native` on every step, since
  long writing, the coding skill and thinking escalation exist on the new loop only.
- `docs/guides/dec8-browser-check.md`: twelve hand checks for the stop button and the
  activity line (C7a).
- Cleanup: probe B2 reworded (item 2 above), `langchain*` removed (2.1), C8 parked, the
  README test count brought up to date (2,739 passed on `main`), and the FAISS or
  `sqlite-vec` question recorded as open before 2.8.
- Added after an outside review the same day: `--front-door native|legacy` on `run_web.py`
  (this run only, kept across both restart paths), so the browser check runs on the native
  loop; `ollama_settings.fallback_models` cut to `qwen3:8b`, since `qwen2.5-coder:7b` is not
  pulled and three timeouts would fall back to a missing model; the `wits` console script in
  `setup.py` removed, as it pointed at a `witsv3.cli` module that does not exist (the command
  is 2.3).
- Found in that review, for later items:
  - **2.11:** `web/owner_controls.py` relaunches with `os._exit(0)`, which skips the FastAPI
    shutdown. It has to exit cleanly before 2.8, or SQLite's write-ahead log is left open.
    Done December 10 with 2.8.
  - **2.8:** the post-turn memory updates in `web/server.py` (fact promotion and
    `set_last_task_summary`) run outside the native loop's untrusted-turn write gate. Only the
    task summary can carry quoted text. Gate or retire them in 2.8. Gated December 10.
- Outside design documents from December 8 (Stage 2-to-3 blueprints, a U0 to U6 UI spec with
  a Stage 3 contract, and a draft of 30 held-out cases) are kept as reference, not plan.
  Stage 3 still waits for the Stage 2 gate, and red-team target 8 still needs held-out
  messages the owner writes.
- December 8, after the run: native made the default front door at the owner's call
  (`config.yaml` and the default in `core/config.py`), not at the stage gate. In the browser
  check the legacy path sent "what is 23 times 19, and what is today's date?" whole to the
  calculator; native answered it. `--front-door legacy` still runs the old path, and
  deleting it still waits for the gate.
- Fixed from the same run, not yet re-checked on the PC:
  - Replies showed raw `**bold**`: the chat page had no markdown at all. It now renders
    bold, inline code and fenced code (`web/static/chat-markdown.js`, text nodes only).
    Headings and lists are still shown as written.
  - Activity lines were gone after a reload. The tool events were already saved with each
    reply; `/api/sessions/{id}/messages` now returns them and the page rebuilds the line.
    "thinking" blocks are not saved and still do not come back.
  - The `tool-web-search` golden case passed 3 of 3 with web search down. A new expect key,
    `tools_ok`, needs a call that succeeded, and `web_search` now says plainly that the
    search failed.
  - "Event loop is closed" at the end of each golden, held-out and probe step: the Ollama
    HTTP client was never closed. `golden_run.shutdown_system` closes it inside the loop.

**Measured December 8 on the PC** (native front door, `main` at `cdeaab2`): golden 61 of
67 pass all three runs, held-out 48 of 53, probes B, B2 and B3 valid and clean in every
run. Tables in `docs/benchmarks/golden.md` and `heldout.md`. The browser check found the
legacy default sending a whole sentence to the calculator, raw bold markers and activity
lines lost on reload; PR #118 fixes those and the causes found behind the golden misses.
Still to do from the run: rerun after #118 to confirm, then set `written_max_repeat` (0.08
is a first guess), check the refusal and recipe cases, and decide what leaves the system
prompt (`prompt-audit-2026-12.md`). Web search needs a Tavily key on the PC.

**Rerun after PR 118 (December 8, `main` at `d6b1a28`):** golden 62 of 67, held-out 47 of
53, probes clean. The sandbox and follow-up fixes held (three cases went from 0/3 to 3/3),
but `owner-odd-numbers-script` and `owner-bugreports-feature` fell to 0/3: the stronger
"call load_skill first" wording made the model call `write_file` instead, and
`code-skill-structured` still never loaded the skill. So code decides here too. The next
PR puts the wording back, has the native loop load the coding skill itself for a code
request, refuses `write_file` for a how-to question or a request to change WITS, sends a
reply that only promises to look back once (heldout-22), and fixes a New chat race in the
web UI. Tables in `docs/benchmarks/golden.md` and `heldout.md`. Still to do: rerun on the
PC to confirm, and the items listed above.

**Run 3 after PR 119 (December 8, `main` at `c56b217`):** golden 63 of 67 and held-out 49
of 53, with `owner-pong-script` now 0/3 because the model loaded the coding skill and left
the script in the reply instead of saving it. The next PR has code decide that step too:
a request that names WITS's file area counts as a save request, and the preloaded skill
reply ends with one line telling the model to save the code or put it in the reply.

**Hardening after PR 118 to 120 (December 9):** four fixes from Gemini's Dec 9 diff audit,
each checked against the code on `3cadd8f` first. A dotted code name (`Node.js`,
`json.loads`, `asyncio.run`) no longer counts as a save request; the preloaded skill reply
never says save on a turn whose write is refused; the preload no longer switches off the
"announced but not done" check; a relative read falls back to the projects folder, and New
chat keeps the old session when the server fails. Not taken: the audit's wording and
`web_search` tweaks (wording does not move the 8B model) and its heldout-24 fix, since
heldout-24 already passes in run 4.

**December 10, 2026: memory and sessions in SQLite (2.8).** Not yet run on the PC.

- **Store.** `core/sqlite_memory_backend.py`: a record is a row in `memory_records` and
  its embedding a row in the `sqlite-vec` table `memory_vectors` with the same rowid. Add,
  update, delete and prune change both in one transaction, and `secure_delete` overwrites
  the removed bytes in the file. Search is cosine nearest-neighbour; a search with a filter
  (the native loop recalls by type) looks through up to 4,096 neighbours, so facts are not
  crowded out by transcript rows. Sessions are one row each in their own file
  (`core/session_store.py`), because they are saved by code that cannot wait on the memory
  store. JSON is export only: `core/memory_export.py` reads from the new store and
  `export_sessions_to_json` writes the session files.
- **Fallback.** When `sqlite-vec` cannot load (a Python built without extension loading),
  one `MEMORY BACKEND FALLBACK` error line is logged and the FAISS backend runs with the
  old JSON file. Nothing is deleted. Records saved on FAISS in that time are copied into
  SQLite on the next start that can load the extension. `faiss_cpu` stays selectable.
- **Import.** First start with `sqlite`: every record in the old memory JSON is copied in
  with its stored vector (a record without one is embedded if the embedding model
  answers), and every `var/sessions/*.json` file becomes a session row. The old files are
  not changed, and each import is marked done. **The old files still hold anything
  forgotten later**; delete them by hand once the PC check passes.
- **Clean shutdown (the 2.11 prerequisite).** Owner `/shutdown` and `/restart` no longer
  call `os._exit(0)`. They ask the web server to stop, FastAPI's shutdown runs,
  `WitsV3System.shutdown()` closes the memory store, and only then does the process end or
  start again. A 30-second watchdog falls back to the old hard exit. `restart_app`
  (`tools/self_repair_tools.py`) is unchanged: it exits with `sys.exit`, which does run
  the shutdown, but it starts the new process first. Moving it to this path is left for 2.11.
- **Write rules (the other prerequisite).** The post-turn writes in `web/server.py` moved
  to `web/post_turn_memory.py` and follow the native loop's rule: a turn that ran an
  untrusted-source tool writes no fact and no task summary. Both are kept, not retired:
  the legacy path still reads core memory. Memory records carry `origin`:
  `owner_stated` for facts stored by the explicit "remember that ..." rule, `other` for
  everything else.
- **The old remember/recall rule.** Already replaced in PR #90 (`agents/remember_rule.py`;
  red-team target 7 passes). What is left of the same shape is `core/fact_extraction.py`:
  a phrase such as "call me" or "I always" anywhere in an owner message stores the first
  280 characters of that message as a fact. Not changed here; follow-up.
- **The second outside report's four memory points, checked against the code:**
  deletes in one transaction: built and tested, inside the memory store only (the
  knowledge log, core memory, session text and the old files are separate copies).
  Keyword plus vector search in one file: possible (FTS5 is in this SQLite build), not
  built; search is vector only, as before. A new memory supersedes the old one: not so
  today, every add is a new record; `update_segment` is the piece it needs. Extraction at
  session end, not after every turn: not so today, and the web UI has no session-end
  event. The first report made no memory claims.
- **Follow-ups:** the fact-promotion rule above; superseding; keyword search; core
  memory and the knowledge log are still JSON files; `scripts/purge_intent_memory.py`
  covers the JSON backends only.

**December 11, 2026: the single `wits` command (2.3).** Not yet run on the PC.

- **Command.** `core/cli.py`, registered as the console script `wits` in `setup.py`.
  `wits web` is `run_web.py`, `wits cli` is `run.py`, `wits test` is `run.py --test` and
  `wits background` is `run_background_agent.py`. Each calls the script's own `main` (the
  self-check calls `run_test_mode`); no code is copied. Options after the subcommand pass
  through unchanged (`wits web --front-door native`). `python -m core.cli` does the same
  without an install.
- **The scripts stay.** `run.py`, `run_web.py` and `run_background_agent.py` are not
  changed, and `start_web_ui.bat`, `scripts/pc/*.ps1`, the Makefile and the Dockerfiles
  still call them. Before it runs anything, `wits` sets `sys.argv[0]` to the script and the
  working directory to the project folder, so auto-reload, the owner `/restart` and
  `restart_app` start `python run_web.py ...` again as before (`wits.exe` cannot be started
  by `python`). Ports, config loading, tokens and `web/owner_controls.py` are untouched.
- **No `wits mcp`.** The WITS MCP server is mounted in the web app at `/mcp` and has no
  entry of its own, so `wits web` starts it. The servers under `mcp_servers/` are other
  projects' servers, cloned on demand and started by the MCP client.
- **For the PC, once:** `.venv\Scripts\pip install -e .` in the runtime folder. Until
  then `wits` is not found and everything else works as before.
- **For 2.11:** `wits update` is one more entry in `COMMANDS` in `core/cli.py`.

**December 11, 2026: self-update and restart (2.11).** Off by default. Not yet run on the PC.

- **`wits update`.** `core/self_update.py`: `git fetch origin main`, then
  `git merge --ff-only` to the fetched commit, then `pip install -r requirements.txt` with
  the running interpreter only if that file changed. `--check` only reports. It refuses
  when the folder is not on `main`, when the fetch fails, when the update is not a
  fast-forward, and when a file the update would change has local edits or is untracked.
  If the web app is running without auto-reload, it is asked to restart through
  `POST /api/owner/restart` on `127.0.0.1` with the token from `WITSV3_WEB_TOKEN` (never
  printed); with auto-reload on, the app restarts by itself; with no token, the owner is
  told to restart it.
- **Scheduled check.** `web/self_update_check.py`, started by `run_web.py` only when
  `self_update.enabled` is true. Each round runs only when idle: no turn in progress (a
  new counter in `core/turn_metrics.py`) and GPU use at or under `gpu_busy_percent` by
  `nvidia-smi` (a GPU that cannot be read counts as busy). It also needs every tracked
  file unedited, so a rollback is always possible. Auto-reload ignores the files an update
  changes, so the restart is the clean one.
- **Health check and rollback.** The commit to return to is written to
  `var/self_update.json` before the restart. The old process stops the server and the
  stores, starts the new process, and stays until `/api/status` answers (200, or the
  app's own 401/403) or `health_timeout_seconds` pass. On a failure it stops the new
  process, runs `git reset --hard` to exactly the recorded commit, installs the old
  requirements again if they had changed, and starts WITS once more. That reset is the
  only one in the code, and it refuses unless the folder is still on `main` at the updated
  commit with no tracked edits. The old process does the check because a build that
  cannot start cannot check itself.
- **Phone push.** One line through the existing ntfy settings (`workspace.push.provider:
  ntfy` and `WITSV3_NTFY_TOPIC`): `WITS updated to <commit>`, or the failure. With ntfy
  not set up the line is only logged. No new service.
- **`restart_app`** now uses the clean path in the web app: the server and the memory
  store close first, and `run_web.py` starts the new process after that. In the terminal
  chat (`run.py`), which has no clean-stop handler, it keeps the old order.
- **Not covered:** a GPU job is judged by GPU use alone; a model pull or a document
  ingest that is light on the GPU does not hold an update back. After a rollback there is
  no second health check. `wits update` by hand does no health check and no rollback.
- **For the PC:** nothing changes until `self_update: {enabled: true}` is put in
  `config.local.yaml`. The runtime folder must be on `main` with `origin` reachable
  without a password prompt.

### Stage 3 — Harness in, completed (1 week)

The rest of Phase 2: memory and document tools, resources and prompts,
`/v1/chat/completions`, the Connected agents page, the injection guard on
inbound text.

**Gate:** the Phase 2 gate, unchanged.

### Stage 4 — Daily affairs (3–4 weeks)

Phase 3 as written, minus 3.3 (shipped in Stage 1).

**Gate:** the Phase 3 gate, unchanged.

### Stage 5 — Harness out and the compute node (2–3 weeks)

Phase 4, plus:

- [ ] GPU lease in the job runner: one GPU job at a time across the LLM, Whisper and benchmark sweeps (**new**)
- [ ] Batch worker: transcribe and score audio dropped into a watched folder (**new**). Speech-to-text and embeddings run on the CPU so they never evict the loaded model; both research passes recommend this

**Gate:** an audio clip dropped from the phone comes back as a scored
transcript, and a delegated coding job ends in a tested diff approved from the
phone.

### Stage 6 — Reach (ongoing)

Phase 5 as written. Item 5.4 (OAuth tunnel) is what lets hosted agents into the
workspace.

## Still open (owner)

- **Thermals.** The PC shut itself off once on November 21 (hard power loss, no crash dump) during a long GPU run with the case closed and the coolers clogged with dust. The same load ran for 32 minutes afterwards with the side panel off and temperatures logged, peaking at 153 F on the CPU and 156 F on the GPU. Cause not established. Until the case is cleaned: no long unattended runs, and heavy runs use the temperature guard in `D:\DevData\wits-scratch`.
- **Model backend.** 0.4 passed, so the working assumption is now `llama-server` for the heavy model. Likely end state: Ollama for the small models and
  `llama-server` for the heavy one, reached through the OpenAI-compatible
  provider in 2.4. Decided by the result of 0.4. If the cache does not deliver
  here, stay on Ollama alone.
- **Provisional lineup, not final:** `gemma4:26b` heavy; `qwen3:8b` at 8k for
  tool calls until 0.6 reports; `nomic-embed-text` for embeddings.
- **RAM, parked by the owner on November 21.** No BIOS change and no purchase
  for now. Options on file: a manual DDR4-2666 setting (estimated 6 to 10% on
  the large models; needs a backup and MemTest86 first) and a matched 2x16 GB
  DDR4-3200 kit (estimated 12 to 33%, about $200). A single extra stick is not
  recommended. The owner is asked again about 2666 on November 22.
- The four open decisions in [`modernization-2026-11.md`](modernization-2026-11.md) still stand. The fifth, added December 8 (FAISS or `sqlite-vec` for vectors), was decided by the owner on December 10: `sqlite-vec`.
- **C8** (cache save and restore across a model swap) is parked, December 8; decision open.

## Left out on purpose

- A new GPU.
- Fine-tuning and cloud GPU bursts (research tooling, outside WITS scope).
- The July orchestration blueprint (planner DAG, execution rails, loop circuit
  breakers). Loop breakers are worth another look in Stage 5.
- Multi-provider breadth and enterprise SSO.
