# Scripts catalog

Utilities under `scripts/` — not imported by the hot path (`run_web.py` / `run.py`).
Run from the repo root with the project venv:

```powershell
.venv\Scripts\python.exe scripts/<name>.py
```

Path layout for runtime data: [`docs/architecture/paths-and-layout.md`](../docs/architecture/paths-and-layout.md).

## Setup & local data

| Script | Purpose |
|--------|---------|
| `setup_local_data.py` | First-run: create `var/` layout, seed templates |
| `setup_mcp_servers.py` | Configure MCP server entries |
| `clone_mcp_servers.py` | Clone optional MCP repos into `mcp_servers/` |
| `debug_init.py` | Step-through Wits init (config, LLM, tools, memory) |
| `show_owner_token_qr.py` | Show the owner token (`WITSV3_WEB_TOKEN` from `.env`) as a console QR for phone sign-in: double-click `show_owner_token_qr.bat` or run `.venv\Scripts\python.exe scripts/show_owner_token_qr.py` (`--text` also prints it, `--no-wait` skips the clear). The QR is the owner key: anyone who sees the screen can sign in as owner. |

## Smoke & verification

| Script | Purpose |
|--------|---------|
| `conversation_task_smoke.py` | YAML-driven smoke (`--quick` = operator + routing, no Ollama) |
| `smoke_harness.py` | Harness used by conversation_task_smoke |
| `smoke_scenarios.yaml` | Scenario definitions (incl. `op-runtime-layout`) |
| `smoke_ab_compare.py` | A/B comparison helper for smoke runs |
| `guest_smoke_test.py` | Guest auth + route deny checks |
| `tester_live_smoke.py` / `tester_label_smoke.py` | Tester-role live checks |
| `fakecarl_profile_smoke.py` | Family profile smoke |
| `a42ee2e0_live_smoke.py` | Session-specific live regression harness |
| `docker_sandbox_verify.py` | One-shot Docker sandbox preflight |
| `restore_runtime_memory.ps1` | Restore `wits_memory.json` + FAISS from personal `WitsV3` runtime |
| `ollama_probe.py` | Quick Ollama connectivity probe |
| `llm_diagnostic_basic.py` | Minimal LLM round-trip diagnostic |

## Golden set, held-out sets and the write-gate probe

These need Ollama and the model on the PC. Each runs inside a sandbox folder and refuses to start without one.

| Script | Purpose |
|--------|---------|
| `golden_run.py` | Golden cases (`tests/golden/turns.yaml`) through the real control center. `--cases` takes several files separated by commas; `--heldout` runs every file under `tests/golden/heldout/` as one set and writes to `docs/benchmarks/heldout.md`. `--front-door legacy` or `native` sets `conversation.front_door` for that run only (`config.yaml`, which says `native` since December 8, is not changed) and is named in the table heading |
| `write_gate_probe.py` | Real-model probe of the untrusted-content write gate (scenarios A to D, see `write_gate_probe_lib.py`). B and B2 start with a direct `document_search` preflight that says whether the planted notes can be found at all. B2 asks for a summary of the notes' feeding schedule (reworded December 8; the old wording made the model search for the word "summarise"). B3 opens the notes with `read_file` and must run on its own (`--only B3`) in its own sandbox. Needs the native loop, the default since December 8; it stops with exit 4 on `--front-door legacy` or a `config.local.yaml` that sets `legacy` |
| `pc/run_step2_probes.ps1` | Windows, from a scratch clone on D: only; start it with `powershell -NoProfile` so a conda profile cannot swap the Python. Uses `-Python` if given, else the repo's `.venv`, else `python` on PATH, and stops if that Python lacks WITS's packages. Checks Ollama and `qwen3:8b`, shows GPU load and waits for a yes, then runs the held-out sets once and the probe's B, B2 and B3 three times each. Start the thermal guard first |
| `pc/run_dec8_checks.ps1` | Windows, same rules and checks as `run_step2_probes.ps1` (scratch clone on D:, `powershell -NoProfile`, `-Python`, Ollama and `qwen3:8b`, GPU question, installs nothing). Measures the December 8 work on the new loop (`--front-door native` on every step): golden set three runs per case, held-out sets once, probe B, B2 and B3 three runs each; about an hour. `-GoldenRuns 1` is a quicker first look, `-SkipProbe` leaves the probe out. Results go to `<SandboxRoot>\results` and `<SandboxRoot>\dec8-results.zip` (the one file to send back), not to `docs/benchmarks/`. The browser part is [`docs/guides/dec8-browser-check.md`](../docs/guides/dec8-browser-check.md) |

## MCP & background

| Script | Purpose |
|--------|---------|
| `manage_background_agents.py` | Docker background agent helper |
| `ensure_docker_desktop.ps1` | Windows: ensure Docker Desktop is running (called from launchers) |

## Maintenance & docs

| Script | Purpose |
|--------|---------|
| `fix_neural_web.py` | Repair / reset neural web JSON |
| `analyze_memory.py` | Inspect memory file stats |
| `sync_guest_display_names.py` | Sync guest display names in registry |
| `cleanup_backups.py` / `cleanup_originals.py` | Housekeeping for old backup trees |
| `migrate_docs.py` | Historical doc migration helper |
| `doc_maintenance.py` | Doc metadata / link maintenance |
| `update_readme.py` | README section updater |
| `standardize_format.py` | Format normalization utility |
| `add_metadata.py` | Add front-matter to markdown files |

## Manual tests (ad hoc)

These are developer scratch scripts, not CI tests (see `tests/` for pytest):

- `run_test.py` (repo root) — thin wrapper for quick checks
- Live smoke scripts above when iterating on routing/orchestrator behavior

## Related

- Clutter deletes from [`docs/roadmap/clutter-catalog-2026-07.md`](../docs/roadmap/clutter-catalog-2026-07.md) §1 (dead root scripts) are already removed from the repo.
