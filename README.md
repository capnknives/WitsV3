# WitsV3

[![CI](https://github.com/capnknives/WitsV3/actions/workflows/ci.yml/badge.svg)](https://github.com/capnknives/WitsV3/actions/workflows/ci.yml)

A local-first LLM orchestration system. Talk to it in a browser (or the CLI); it plans with a ReAct loop, calls real tools, remembers context, and can edit its own code safely when asked.

**Primary interface:** Web UI (`python run_web.py`) — desktop and phone (PWA).  
**LLM backend:** [Ollama](https://ollama.com) on your machine.  
**Status:** Actively maintained personal assistant stack — not a hosted SaaS product.

---

## Current status (2026-11-23)

| Area | State |
|------|--------|
| Test suite | **3093 passed, 3 skipped** in a local run on 2026-12-12 — `pytest tests/ -q --no-cov` |
| Release branch | **`main`** |
| Models (default) | `qwen3:8b` (general + routing), `qwen2.5-coder:7b` (coding), `nomic-embed-text` (embeddings) |
| GPU target | Configured models fit in ~8 GB VRAM when fully on-GPU |
| Built-in tools | **31** tool classes in `tools/`, auto-discovered (`neural_web*` ones load only when `memory_manager.backend: neural`) |
| Agents | Control center → orchestrator + book / coding / self-repair specialists |
| Safe code edits | Verified-edit pipeline: write → pytest → commit, or revert to original bytes |
| Guest / family testers | Opt-in LAN access via `/join` (invite code; no owner token) — see below |
| CI | GitHub Actions: tests on Python 3.10 and 3.13, plus ruff and black (`.github/workflows/ci.yml`) |
| Secrets | Gitignored `.env` only — never in `config.yaml` |

**Shipped in July 2026:** operator views (MCP health, tool metrics, offline mode), FAISS memory, verbose export, patch-based self-repair, automatic fact capture and a prompt-injection guard. Later work is logged in the roadmap below.

**What's next:** the modernization roadmap — daily-affairs features, an MCP server so outside agents (Claude and others) can use WITS, and a harness runner so WITS can delegate to them. See [`docs/roadmap/modernization-2026-11.md`](docs/roadmap/modernization-2026-11.md).

---

## Quick start

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running ([ollama.com](https://ollama.com))
- ~8 GB VRAM recommended (CPU works; slower)

### 1. Clone and install

```bash
git clone https://github.com/capnknives/WitsV3.git
cd WitsV3

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/setup_local_data.py
```

Or use the installer (deps + local data + auth + model pulls):

```bash
python install.py
```

### 2. Models

```bash
ollama pull qwen3:8b
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

Optional GPU tips (set as user environment variables, then restart Ollama):

- `OLLAMA_FLASH_ATTENTION=1`
- `OLLAMA_KV_CACHE_TYPE=q8_0`
- `OLLAMA_KEEP_ALIVE=10m`

Model store location is controlled in the Ollama app settings on Windows (tray app), not only by `OLLAMA_MODELS`.

### 3. Secrets

```bash
# Windows
copy .env.example .env

# macOS / Linux
# cp .env.example .env
```

Minimum for the web UI: set a strong `WITSV3_WEB_TOKEN` in `.env`.

Optional:

| Variable | Purpose |
|----------|---------|
| `WITSV3_AUTH_TOKEN_HASH` | Admin token hash — generate with `python setup_auth.py` |
| `WITSV3_GUEST_INVITE` | Short invite code for family testers on `/join` (requires `web_ui.guest_access.enabled`) |
| `WITSV3_GUEST_SECRET` | Signs guest session tokens (recommended random string; else derived from web token + invite) |
| `TAVILY_API_KEY` / `BRAVE_SEARCH_API_KEY` | Better `web_search` (DuckDuckGo is the keyless fallback) |
| `ANTHROPIC_API_KEY` | Ask-Claude escalation (per-request approval in the UI; never automatic) |
| `WITSV3_SUPABASE_*` | Optional Supabase memory backend — skip if unused |

### 4. Run

```bash
# Web UI (recommended) — uses project venv packages
.venv\Scripts\python.exe run_web.py          # Windows
# .venv/bin/python run_web.py                # macOS / Linux

# Or double-click start_web_ui.bat on Windows
```

Or use the one `wits` command (since December 11, 2026). Install it once, in the venv, from the project folder:

```bash
.venv\Scripts\pip install -e .               # once; adds wits.exe to .venv\Scripts
wits web                                     # same as run_web.py (options pass through: wits web --front-door native)
wits cli                                     # same as run.py
wits test                                    # same as run.py --test
wits background                              # same as run_background_agent.py
wits update --check                          # is a newer main waiting? changes nothing
wits update                                  # fast-forward this folder to origin/main
```

`wits` works from any folder while the venv is active (or as `.venv\Scripts\wits`); `python -m core.cli web` does the same from the project folder without the install. The `run*.py` scripts and `start_web_ui.bat` still work and are what a restart uses. There is no `wits mcp`: the WITS MCP server is part of the web app (`/mcp`), so `wits web` starts it.

`wits update` runs `git fetch origin main` and `git merge --ff-only`, and `pip install -r requirements.txt` only if that file changed. It refuses when the folder is not on `main`, when the update is not a fast-forward, or when a file the update would change has local edits or is untracked. If the web app is running it is asked to restart cleanly (with auto-reload on, it restarts by itself). The same update can run on a schedule, when idle, with a health check and a return to the previous commit: off by default, turned on with `self_update.enabled: true` in `config.local.yaml` (see the commented block in `config.yaml`).

Open `http://localhost:8000`, enter `WITSV3_WEB_TOKEN`, chat.

Phone (same Wi-Fi): open the LAN URL printed at startup → browser menu → **Add to Home screen** (PWA). Away from home: [Tailscale](https://tailscale.com) on PC and phone. One-time Windows firewall (Admin PowerShell):

```powershell
New-NetFirewallRule -DisplayName "WitsV3 Web UI" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
```

### Guest / family testers (optional)

Let someone on your LAN (e.g. a nephew) chat **without** your owner token:

1. Set `WITSV3_GUEST_INVITE` (and ideally `WITSV3_GUEST_SECRET`) in `.env`
2. Set `web_ui.guest_access.enabled: true` in `config.yaml`
3. They open `http://<your-lan-ip>:8000/join`, enter the invite code + their name

Guests get chat-only UI, a filtered tool allowlist (no file write / self-repair / MCP / settings), and a remembered identity per browser/device. Owner manages testers on **`/settings`** (age band, profile view, revoke, merge duplicates). Content blocklists live in **`config/guest_policy.yaml`**. Full design: [`docs/roadmap/guest-tester-access-2026-07.md`](docs/roadmap/guest-tester-access-2026-07.md).

**Owner file access:** The owner can read/list files under the project and the folders listed in `security.filesystem_read_roots` (set in `config.yaml` or `WITSV3_READ_ROOTS`; the default includes `D:\Downloads`, so change it for your machine). Guests and `family_kid` / `viewer` roles are restricted to project-only reads.

Other entry points:

```bash
python run.py              # CLI (or: wits cli)
python run.py --test       # Non-interactive self-check (init + LLM + tools + memory + agents) (or: wits test)
pytest tests/ -q --no-cov  # Full test suite
```

### Smoke ladder (conversation + task capabilities)

```bash
pytest tests/integration/test_smoke_scenarios_mock.py -q --no-cov  # routing tier (CI-safe)
python scripts/conversation_task_smoke.py --quick                  # operator + routing (no Ollama)
python scripts/conversation_task_smoke.py --live --metrics         # full spread (requires Ollama)
python scripts/conversation_task_smoke.py --live --only perf-sqrt,perf-save,perf-codebase --metrics
python scripts/smoke_ab_compare.py --report json                    # json_react vs ollama_native A/B
python scripts/a42ee2e0_live_smoke.py                              # transcript-specific regression
```

### Golden, held-out and write-gate runs (requires Ollama, sandboxed)

```bash
python scripts/golden_run.py --sandbox D:/golden-sandbox --runs 3        # golden set
python scripts/golden_run.py --sandbox D:/heldout-sandbox --heldout       # both held-out sets (53 cases)
python scripts/write_gate_probe.py --sandbox D:/probe-sandbox --only B,B2 # planted notes, document_search
python scripts/write_gate_probe.py --sandbox D:/probe-b3 --only B3        # planted notes, read_file
python scripts/golden_run.py --sandbox D:/golden-legacy --runs 3 --front-door legacy  # old intent router, this run only
```

The default is `conversation.front_door: native` (owner turns go to the native tool loop; since December 8, 2026). `--front-door legacy` (or `native`) sets it for that run only, on both scripts and on `run_web.py`; `config.yaml` is not changed. The write-gate probe needs the native loop.

On Windows, `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/pc/run_step2_probes.ps1 -Python <WITS venv python.exe>` runs the held-out sets and the three planted-notes scenarios in one go. Results: [`docs/benchmarks/golden.md`](docs/benchmarks/golden.md) and [`docs/benchmarks/heldout.md`](docs/benchmarks/heldout.md).

To measure the December 8 work (PRs #111 to #115) on the PC in one go, from a scratch clone on D::

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\pc\run_dec8_checks.ps1 -Python <WITS venv python.exe>
```

It runs the golden set three times, the held-out sets once and the planted-notes scenarios three times each, all on the new loop, in about an hour. Everything lands in `<sandbox root>\results` and in one file to send back, `<sandbox root>\dec8-results.zip` (sandbox root defaults to `D:\DevData\wits-scratch\dec8-<date-time>`). It installs nothing and does not write to `docs/benchmarks/`. The stop button and the activity line are checked by hand in a browser: [`docs/guides/dec8-browser-check.md`](docs/guides/dec8-browser-check.md).

See [`docs/architecture/conversation-pipeline.md`](docs/architecture/conversation-pipeline.md) for the processing pipeline ADR.

`run.py` and `run_web.py` both schedule the daily autonomous self-repair job in-process when enabled in config (no separate Docker service required).

---

## What you can do

| Capability | How |
|------------|-----|
| Chat with streaming thinking / tools | Web UI or CLI |
| Ask about your files | Drop into `var/user_files/` (auto-ingest) or upload in the UI; ask in plain English |
| Search the web | `web_search` — Tavily → Brave → DuckDuckGo |
| Long writing to a file | Name a length over 600 words (“write a 3000 word story about…”) or ask for a long piece to be saved; `write_long_text` writes an outline, then each section in its own model call, to `projects/writing/`. Native loop only; plain requests are answered in the chat |
| Code with structure and checks | Ask for a script, function or site; the native loop loads the coding skill (`config/skills/coding.md`) with `load_skill` before the model's first step: functions or classes with a `main()`, packages to install named, a test run where it can, and what was and was not tested. Native loop only |
| Thinking when a turn gets stuck | After two tool rounds in one turn where no call succeeded, WITS turns the model's thinking on for the rest of that turn and says so; start a message with `/think` to have it on from the first round. Only models that support thinking are affected. Config: `conversation.think_escalation`. Native loop only |
| Stop a turn, and see tool work on one line | Web UI: while WITS is working the send button is a Stop button; a stopped turn is saved as “Stopped before finishing.” Each turn's tool calls and tool output sit under one collapsed line (“Used 2 tools: read_file, web_search”); open it to see them |
| See the reply as it is written | Web UI, owner turns on the native loop: the reply appears word by word as a draft and is replaced by the finished reply; a stopped turn keeps the partial text, greyed out (it is not saved). A call WITS refuses shows as a line under the turn's activity line. Guests never see the draft. Built December 9, 2026, not yet run on `qwen3:8b`. Config: `conversation.stream_tokens`. Events: [`docs/architecture/chat-stream.md`](docs/architecture/chat-stream.md) |
| A reply that never ends is cut off | Each model call of the native loop may write at most `conversation.reply_token_cap` tokens (default 4096, thinking included; `0` turns the limit off). A reply that reaches it is shown as far as it got, with a line under the turn's activity line; one with no text at all ends the turn with a plain error. A chat or text request that Ollama does not finish within `ollama_settings.request_timeout` (120 seconds) is not sent again; a request that cannot reach Ollama is still retried. Built December 10, 2026, not yet run on `qwen3:8b` |
| Edit project code safely | “Fix the bug in `tools/foo.py`” → verified-edit pipeline |
| Autonomous maintenance | Daily self-repair scan (config: `self_repair.*`) |
| Guest / family tester on LAN | `/join` with invite code (opt-in; no owner token) |
| Extra tools | MCP discover/install on `/mcp` |

### Document RAG

Files in `var/user_files/` are chunked, embedded (`nomic-embed-text`), and searchable. Built-in: `.txt` `.md` `.py` `.json` `.csv` `.html` `.log` (`.pdf` needs `pypdf`, already in requirements). Changed files re-ingest; deletes clean up. Tune under `document_rag:` in `config.yaml`.

### Self-repair & coding agent

Shared pipeline in `core/safe_code_editor.py`:

1. Snapshot original bytes  
2. Write candidate  
3. Run pytest  
4. Pass → git commit · Fail → restore exact original (nothing broken left on disk)

- Named file in the request → that file is targeted  
- No file named → self-repair scans `var/logs/witsv3.log` (then failing tests if needed)  
- New projects from the coding agent land in `var/workspace/<name>/` with `py_compile` checks  
- Edits stay inside the project tree (`resolve_within_project()`)

Defaults: `self_repair.enabled: true`, daily cron `0 3 * * *`, `restart_after_fix: false` (scheduled restarts never surprise an active session).

---

## Configuration

Main file: `config.yaml` (schema/defaults in `core/config.py`).

| Setting | Default | Purpose |
|---------|---------|---------|
| `ollama_settings.default_model` | `qwen3:8b` | General / orchestration |
| `ollama_settings.coding_agent_model` | `qwen2.5-coder:7b` | Coding agent |
| `ollama_settings.embedding_model` | `nomic-embed-text` | Embeddings (768-dim) |
| `memory_manager.backend` | `sqlite` | `sqlite`, `faiss_cpu`, `faiss_gpu`, `basic`, or `neural` (research-only tools). See "Memory store" below |
| `memory_manager.sqlite_path` | `var/data/wits_memory.sqlite3` | Memory records and their vectors (`sqlite` backend) |
| `memory_manager.sessions_sqlite_path` | `var/data/wits_sessions.sqlite3` | Chat sessions (`sqlite` backend) |
| `memory_manager.vector_dim` | `768` | Must match embedding model |
| `model_routing.enabled` | `false` (toggle in `/settings`) | Size models by query complexity when enabled |
| `tool_system.mcp_connect_on_startup` | `false` | Skip slow MCP boot unless you want it |
| `self_repair.enabled` | `true` | Diagnose / apply verified fixes |
| `self_repair.daily_schedule_enabled` | `true` | In-process daily scan |
| `self_repair.restart_after_fix` | `false` | Restart after a verified fix |

### Memory store

With `memory_manager.backend: sqlite` (the default since December 10, 2026) memory records
and their embeddings live in one SQLite file, `var/data/wits_memory.sqlite3`. The vectors
are in a [`sqlite-vec`](https://github.com/asg017/sqlite-vec) table keyed to the record, so
forgetting a record deletes its vector in the same transaction. Chat sessions are in
`var/data/wits_sessions.sqlite3`. JSON is an export format only (`core/memory_export.py`,
`export_sessions_to_json` in `core/session_store.py`).

- **First start:** the old `var/data/wits_memory.json` and `var/sessions/*.json` are
  imported once; the log line gives the counts. The old files are left untouched. They
  still hold anything you forget later, so delete them yourself once you are happy with
  the new store.
- **If `sqlite-vec` cannot load** (some Python builds have no SQLite extension loading),
  the log shows one `MEMORY BACKEND FALLBACK` error and WITS runs on `faiss_cpu` with the
  old JSON file for that run. Nothing is deleted, and records saved in that time are
  copied into SQLite when the extension loads again.
- **`faiss_cpu` and `basic`** are still selectable and work as before (JSON memory file,
  JSON session files).
- **Shutdown:** `/shutdown`, `/restart` and Ctrl-C close the store before the process
  ends, so only the `.sqlite3` files remain (no `-wal` or `-shm` beside them).

---

## Architecture (short)

```
User (Web UI / CLI)
        │
        ▼
WitsControlCenterAgent  ── intent, routing, conversation
        │
        ├──► LLMDrivenOrchestrator  (ReAct + tools + synthesis guard)
        ├──► AdvancedCodingAgent    (scaffolds + verified edits)
        ├──► SelfRepairAgent        (logs / tests → verified fixes)
        └──► BookWritingAgent
                │
                ▼
     Memory Manager · Tool Registry · Ollama · optional Neural Web / MCP
```

- **Verified edits:** `core/safe_code_editor.py` + `apply_code_fix` / related tools  
- **Model routing:** `core/model_router.py` (prefer this over the dormant adaptive-LLM stack)  
- **Docker / Supabase / PyQt6 GUI:** parked or optional — see roadmap “Parked”

---

## Project layout

```
WitsV3/
├── agents/           # Control center, orchestrator, specialists
├── core/             # Config, LLM, memory, safe_code_editor, schemas
├── tools/            # Auto-discovered tools (31 classes)
├── web/              # FastAPI + SSE UI
├── tests/            # Pytest suite (about 2,500 tests)
├── var/              # Runtime data (memory, documents, exports, logs, workspace, cache)
├── docs/             # Architecture, roadmap, historical notes
├── config.yaml       # Main config
├── core/cli.py       # The `wits` command (web, cli, test, background)
├── run_web.py        # Web entry (wits web)
├── run.py            # CLI + --test + daily self-repair schedule (wits cli, wits test)
└── .env.example      # Secrets template
```

---

## Documentation map

| Doc | Role |
|-----|------|
| **This README** | Install, run, capabilities, config |
| [`WORKTREES.md`](WORKTREES.md) | Personal vs Cursor vs Claude local folders |
| [`AGENTS.md`](AGENTS.md) | Agent hierarchy and conventions |
| [`FILE_STRUCTURE.md`](FILE_STRUCTURE.md) | Directory reference |
| [`docs/roadmap/suggested-features-2026-07.md`](docs/roadmap/suggested-features-2026-07.md) | **What's next** (canonical) |
| [`docs/roadmap/revival-2026-07.md`](docs/roadmap/revival-2026-07.md) | July 2026 shipped work log |
| [`docs/README.md`](docs/README.md) | Index of all planning docs |
| [`docs/archive/historical-docs/SYNTHETIC_BRAIN.md`](docs/archive/historical-docs/SYNTHETIC_BRAIN.md) | Historical “synthetic brain” initiative (not current product) |
| [`DOCKER_INSTRUCTIONS.md`](DOCKER_INSTRUCTIONS.md) | Parked background-agent container notes |

Changelog detail lives in the revival log and git history — this README stays focused on how to run and use the system today.

---

## Contributing

- Tests for new behavior (`tests/` mirrors packages); async + mocks for Ollama/IO  
- Type hints, Google-style docstrings, black / pep8  
- Prefer config over hardcoded values; keep edits inside the project tree for tool safety  
- Forward work: update `docs/roadmap/suggested-features-2026-07.md`, not the retired `TASK.md` body  

## License

MIT — see [LICENSE](LICENSE).
