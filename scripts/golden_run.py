"""Run the golden turn set and write a results table.

Golden cases exercise file tools and ingest, so by default they run in a sandbox: every
runtime path and read/ingest root points inside DIR and the runner refuses to start if any
resolved path is outside it. Running against real data needs both live flags.

Usage:
    python scripts/golden_run.py --sandbox D:/golden-sandbox --runs 3 --tag chat
    python scripts/golden_run.py --live --i-understand-this-touches-real-data
    python scripts/golden_run.py --sandbox D:/golden-sandbox --heldout
    python scripts/golden_run.py --sandbox D:/golden-sandbox --runs 3 --front-door native

--front-door sets conversation.front_door for this run only; config.yaml is not changed.
--cases takes several files separated by commas; --heldout means every file under
tests/golden/heldout/ and writes to docs/benchmarks/heldout.md unless --out is given.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import inspect
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import golden_failures  # noqa: E402
from core.golden import GoldenCase, evaluate, load_case_files, tools_seen  # noqa: E402
from core.text_repetition import repeat_share  # noqa: E402

try:  # C1a may not be merged yet
    from core import turn_metrics
except ImportError:
    turn_metrics = None

DEFAULT_CASES = str(ROOT / "tests/golden/turns.yaml")
DEFAULT_OUT = str(ROOT / "docs/benchmarks/golden.md")
HELDOUT_DIR = ROOT / "tests/golden/heldout"
# Reason: held-out results get their own table so they never mix into the golden one.
HELDOUT_OUT = str(ROOT / "docs/benchmarks/heldout.md")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    p = argparse.ArgumentParser(description="Run the WitsV3 golden turn set.")
    p.add_argument("--runs", type=int, default=1, help="runs per case (default 1)")
    p.add_argument("--only", default="", help="comma-separated case ids")
    p.add_argument("--tag", default="", help="only cases with this tag")
    p.add_argument("--cases", default=DEFAULT_CASES, help="case files, comma-separated")
    p.add_argument("--heldout", action="store_true", help="run every held-out case file")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--sandbox", default="", help="DIR that holds all data for this run")
    p.add_argument("--live", action="store_true", help="run against real data (needs ack flag)")
    p.add_argument("--i-understand-this-touches-real-data", action="store_true", dest="ack")
    p.add_argument("--timeout-seconds", type=float, default=180.0, help="per-case limit")
    add_front_door_argument(p)
    return p


def add_front_door_argument(parser: argparse.ArgumentParser) -> None:
    """Add --front-door, shared with write_gate_probe."""
    parser.add_argument(
        "--front-door",
        choices=("legacy", "native"),
        default="",
        help="conversation.front_door for this run only (default: what config.yaml says)",
    )


def apply_front_door(config, args) -> str:
    """Set conversation.front_door from --front-door, in memory only; return the value in use.

    Reason: config.yaml keeps legacy as the default until the stage gate, and the new loop
    still has to be measured. The sandbox config file is dumped from this object, so a
    reload inside the run sees the same value.
    """
    chosen = getattr(args, "front_door", "")
    if chosen:
        config.conversation.front_door = chosen
    return config.conversation.front_door


class SandboxError(RuntimeError):
    """Raised when a path cannot be confined to the sandbox directory."""


# Reason: matched by field name so a newly added path setting is covered automatically.
_PATHISH = re.compile(r"path|dir|root|file|folder", re.IGNORECASE)
_SEEDS = {
    "notes.txt": "Shopping list: milk, eggs, bread.\n",
    "todo.txt": "1. water the plants\n2. call the plumber\n",
    "readme.txt": "Sandbox file for golden runs.\n",
    "docs/guide.txt": "A short guide that lives in the docs folder.\n",
}


def _is_inside(value: str, sandbox: Path) -> bool:
    """True if value (relative values resolve against the sandbox) stays inside it."""
    # Reason: a Windows path such as D:\\Downloads looks relative on POSIX; never treat it so.
    win = PureWindowsPath(value)
    if (win.drive or win.root) and not PurePosixPath(value).is_absolute():
        return os.name == "nt" and Path(value).resolve().is_relative_to(sandbox.resolve())
    resolved = (sandbox / value).resolve()
    return resolved.is_relative_to(sandbox.resolve())


# Reason: no absolute-path allow-list is needed today (no default setting holds an absolute
# non-location string). If one appears, add its dotted name here with the reason.
_ABSOLUTE_ALLOW: frozenset[str] = frozenset()


def _is_absolute_path(value: str) -> bool:
    """True for a Windows drive, UNC or POSIX absolute path, whatever the host OS."""
    if "://" in value:  # a URL such as http://localhost:11434 is not a path
        return False
    win = PureWindowsPath(value)
    return bool(win.drive) or PurePosixPath(value).is_absolute() or value.startswith("\\")


def _walk_values(obj, prefix: str = ""):
    """Yield (dotted name, string value) for path-like settings and any absolute path."""
    from pydantic import BaseModel

    if isinstance(obj, BaseModel):
        items = [(n, getattr(obj, n)) for n in type(obj).model_fields]
    elif isinstance(obj, dict):
        items = [(str(k), v) for k, v in obj.items()]
    else:
        return
    for name, value in items:
        dotted = f"{prefix}{name}"
        if isinstance(value, (BaseModel, dict)):
            yield from _walk_values(value, dotted + ".")
        else:
            pathish = bool(_PATHISH.search(name))
            for v in value if isinstance(value, list) else [value]:
                # Reason: any string setting holding an absolute path counts, whatever its name.
                if isinstance(v, str) and (
                    pathish or (_is_absolute_path(v) and dotted not in _ABSOLUTE_ALLOW)
                ):
                    yield dotted, v


def _base_folder_values(config) -> list[tuple[str, str]]:
    """The base folder and its four subfolders as runtime_paths resolves them from config."""
    from core import runtime_paths

    base = config.folders.base
    return [
        (f"folders.base->{fn.__name__}", str(fn(base)))
        for fn in (
            runtime_paths.base_dir,
            runtime_paths.inbox_dir,
            runtime_paths.documents_dir,
            runtime_paths.outbox_dir,
            runtime_paths.projects_dir,
        )
    ]


def _runtime_path_values(root: str) -> list[tuple[str, str]]:
    """Call every zero-argument core.runtime_paths function that returns a Path."""
    from core import runtime_paths

    found = []
    for name, fn in inspect.getmembers(runtime_paths, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != runtime_paths.__name__:
            continue
        sig = inspect.signature(fn).parameters
        if any(q.default is q.empty for q in sig.values()):
            continue
        out = fn(root=root) if "root" in sig else fn()
        if isinstance(out, Path):
            found.append((f"runtime_paths.{name}", str(out)))
    return found


def find_escapes(config, sandbox: Path) -> list[str]:
    """List every resolved path setting that is not inside the sandbox."""
    values = list(_walk_values(config))
    values += _runtime_path_values(config.runtime_paths.root)
    values += _base_folder_values(config)
    bad = [f"{n}={v}" for n, v in values if not _is_inside(v, sandbox)]
    cwd = Path.cwd().resolve()
    if cwd != sandbox.resolve():
        bad.append(f"cwd={cwd}")  # relative paths resolve from cwd
    return bad


def _rebase(obj, sandbox: Path) -> None:
    """Move every path-like setting that points outside the sandbox into it."""
    from pydantic import BaseModel

    items = (
        [(n, getattr(obj, n)) for n in type(obj).model_fields]
        if isinstance(obj, BaseModel)
        else list(obj.items())
    )
    for name, value in items:
        if isinstance(value, (BaseModel, dict)):
            _rebase(value, sandbox)
        elif _PATHISH.search(name) and isinstance(value, (str, list)):
            values = value if isinstance(value, list) else [value]
            if not all(isinstance(v, str) for v in values):
                continue
            moved = [
                (
                    v
                    if _is_inside(v, sandbox)
                    else str(sandbox / "var" / "redirected" / (PureWindowsPath(v).name or "x"))
                )
                for v in values
            ]
            new = moved if isinstance(value, list) else moved[0]
            if isinstance(obj, BaseModel):
                setattr(obj, name, new)
            else:
                obj[name] = new


def _rebase_base(config, sandbox: Path) -> None:
    """Point folders.base at sandbox/var/wits_files (absolute) and create its subfolders."""
    from core import runtime_paths

    base = sandbox / "var" / "wits_files"
    config.folders.base = str(base)
    for name in runtime_paths.BASE_SUBFOLDERS:
        (base / name).mkdir(parents=True, exist_ok=True)
    # Reason: the document tools read <base>/documents (WP F5), so the seeds go there too.
    for rel, text in _SEEDS.items():
        target = base / "documents" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def _seed_sandbox(sandbox: Path) -> Path:
    """Create the sandbox layout, copy config and the throwaway project; return its path."""
    for rel, text in _SEEDS.items():
        target = sandbox / "files" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    for sub in ("data", "logs", "sessions", "workspace", "exports", "cache", "user_files"):
        (sandbox / "var" / sub).mkdir(parents=True, exist_ok=True)
    # Reason: relative config/ reads resolve from the sandbox cwd, and must not reach the repo.
    if (ROOT / "config").is_dir():
        shutil.copytree(ROOT / "config", sandbox / "config", dirs_exist_ok=True)
    project = sandbox / "project"
    shutil.copytree(
        ROOT / "tests/golden/sandbox_project",
        project,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("conftest.py", "__pycache__"),
    )
    _seed_source_copy(project)
    # Reason: without its own repo, git would walk up and commit into whatever contains DIR.
    for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "seed"]):
        subprocess.run(
            ["git", "-c", "user.name=golden", "-c", "user.email=golden@localhost", *cmd],
            cwd=project,
            check=False,
            capture_output=True,
        )
    return project


# What the model sees when it is asked to look at its own code.
_SOURCE_FOLDERS = ("agents", "core", "tools", "web")
_SOURCE_FILES = ("README.md",)


def _seed_source_copy(project: Path) -> None:
    """Copy the source folders and README into the throwaway project, to be read.

    Reason: inside the sandbox the project folder is the only "own source code" the file
    tools may read, and with only the three seed files in it a question about the code
    (owner-codebase-look-yourself) had nothing true to find. Edits still land in the copy.
    """
    for name in _SOURCE_FOLDERS:
        if (ROOT / name).is_dir():
            shutil.copytree(
                ROOT / name,
                project / name,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
    for name in _SOURCE_FILES:
        if (ROOT / name).is_file():
            shutil.copy2(ROOT / name, project / name)


def _write_sandbox_config(config, sandbox: Path):
    """Write the rebased in-memory config to sandbox/config.yaml and reload it from there.

    Reason: later load_config() calls (e.g. turn metrics) run from the sandbox cwd; without
    a file there they print "not found" and silently fall back to defaults. Dumping the
    rebased config, not copying the repo file, keeps every path inside the sandbox.

    Returns:
        The config as a fresh load_config() from the sandbox cwd sees it.
    """
    import yaml

    from core.config import load_config

    text = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
    (sandbox / "config.yaml").write_text(text, encoding="utf-8")
    return load_config()


@contextlib.contextmanager
def enter_sandbox(config, sandbox: Path) -> Iterator[Path]:
    """Confine config, environment, cwd and the verified-edit root to sandbox, then restore.

    Raises:
        SandboxError: if any resolved path is still outside the sandbox. Nothing stays
            changed in that case.
    """
    sandbox = sandbox.resolve()
    sandbox.mkdir(parents=True, exist_ok=True)
    project = _seed_sandbox(sandbox)
    saved_env = os.environ.get("WITSV3_PROJECT_ROOT")
    saved_cwd = os.getcwd()
    patched: list[tuple[object, object]] = []
    try:
        _rebase(config, sandbox)
        _rebase_base(config, sandbox)
        files = str(sandbox / "files")
        # Reason: the same folder as uploads, so start-up logs no old-folder warning.
        from core import runtime_paths

        config.document_rag.documents_path = str(runtime_paths.documents_dir(config.folders.base))
        config.document_rag.auto_ingest_on_startup = False
        config.security.filesystem_read_roots = [files]
        config.security.document_ingest_roots = [files]
        config.self_repair.restart_after_fix = False
        config.self_repair.daily_schedule_enabled = False
        config.auto_restart_on_file_change = False
        os.environ["WITSV3_PROJECT_ROOT"] = str(sandbox)
        os.chdir(sandbox)
        # Reason: safe_code_editor.PROJECT_ROOT is a module constant copied by value into
        # other modules, so every holder of the old value is repointed (and restored).
        from core import safe_code_editor

        old = safe_code_editor.PROJECT_ROOT
        for mod in list(sys.modules.values()):
            if getattr(mod, "PROJECT_ROOT", None) == old:
                patched.append((mod, old))
                mod.PROJECT_ROOT = project
        escapes = find_escapes(config, sandbox)
        if escapes:
            raise SandboxError("paths outside the sandbox: " + "; ".join(escapes))
        escapes = find_escapes(_write_sandbox_config(config, sandbox), sandbox)
        if escapes:
            raise SandboxError(
                "reloaded config has paths outside the sandbox: " + "; ".join(escapes)
            )
        yield project
    finally:
        for mod, old in patched:
            mod.PROJECT_ROOT = old
        os.chdir(saved_cwd)
        if saved_env is None:
            os.environ.pop("WITSV3_PROJECT_ROOT", None)
        else:
            os.environ["WITSV3_PROJECT_ROOT"] = saved_env


def projects_dir(args) -> Path | None:
    """The sandbox projects folder (see _rebase_base), or None outside sandbox mode."""
    sandboxed = getattr(args, "sandbox", "") and not getattr(args, "live", False)
    return Path(args.sandbox).resolve() / "var/wits_files/projects" if sandboxed else None


def snapshot_files(folder: Path | None) -> set[Path]:
    """Every file under ``folder`` now; empty when there is no folder."""
    if folder is None or not folder.is_dir():
        return set()
    return {p for p in folder.rglob("*") if p.is_file()}


def new_text(folder: Path | None, before: set[Path]) -> str | None:
    """Text of the files under ``folder`` that are not in ``before``; None without a folder."""
    if folder is None:
        return None
    new = sorted(snapshot_files(folder) - before)
    return "\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in new)


def new_words(folder: Path | None, before: set[Path]) -> int | None:
    """Words in files under ``folder`` that are not in ``before``; None without a folder."""
    text = new_text(folder, before)
    return None if text is None else len(text.split())


async def run_once(
    control_center, case: GoldenCase, capture: dict | None = None, projects: Path | None = None
) -> tuple[bool, float | None, list[str], list[str]]:
    """Run one case; return (passed, first_result_ms, tools seen, unobserved).

    ``capture``, when given, is filled with the run's events (live, so a timeout keeps what
    arrived) and, at the end, failures, eval_tokens, written_words. The caller owns it;
    nothing is printed. ``projects`` is the folder whose new files' words are counted.
    """
    before = snapshot_files(projects)
    (capture if capture is not None else {})["before"] = before
    turn = None
    if turn_metrics is not None:
        turn = turn_metrics.start_turn("golden", None, len(case.message))
    start = time.perf_counter()
    first_result: float | None = None
    events = capture["events"] if capture is not None else []
    try:
        history = None
        if case.history:
            from core.schemas import ConversationHistory

            history = ConversationHistory(session_id="golden")
            for turn_ in case.history:
                history.add_message(turn_["role"], turn_["content"])
            history.add_message("user", case.message)
        # Reason: RT-10, a missing role is a guest; golden cases are owner turns.
        async for ev in control_center.run(
            case.message, conversation_history=history, user_role="owner"
        ):
            events.append(ev)
            if turn_metrics is not None:
                turn_metrics.note_event(ev.type)
            if first_result is None and ev.type in ("result", "error"):
                first_result = (time.perf_counter() - start) * 1000
    finally:
        if turn is not None:
            errored = any(e.type == "error" for e in events)
            await turn_metrics.finish_turn(turn, "error" if errored else "ok")
    names = [c["name"] for c in turn.tool_calls] if turn is not None else None
    text = new_text(projects, before)
    written = None if text is None else len(text.split())
    repeat = None if not text else repeat_share(text)
    res = evaluate(case, events, names, written_words=written, written_repeat=repeat)
    if capture is not None:
        capture["failures"] = res.failures
        capture["eval_tokens"] = golden_failures.eval_tokens_of(turn)
        capture["first_result_ms"] = first_result
        capture["tools"] = names if names is not None else tools_seen(events)
        capture["written_words"] = written
    return (
        res.passed,
        first_result,
        names if names is not None else tools_seen(events),
        res.unobserved,
    )


async def run_cases(control_center, cases, args) -> int:
    """Run cases, rewriting this run's table after each one; return the exit code."""
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix = out.read_text(encoding="utf-8") if out.exists() else ""
    stamp = time.strftime("%Y-%m-%d %H:%M")
    # Reason: a table from a forced front door must say so, or it reads as the default path.
    if getattr(args, "front_door", ""):
        stamp += f" (front door: {args.front_door})"
    header = "| case | pass | median first_result_ms | tools seen | unobserved | why failed |\n|---|---|---|---|---|---|\n"
    rows, failed_all = [], False
    # Reason: failure files hold reply text, so they exist in sandbox mode only.
    folder = replies = None
    if getattr(args, "sandbox", "") and not getattr(args, "live", False):
        folder = golden_failures.clear_failures(Path(args.sandbox))
        replies = golden_failures.clear_replies(Path(args.sandbox))
    projects = projects_dir(args)
    wrote = False
    for case in cases:
        results = []
        why = ""
        limit = case.timeout_seconds or args.timeout_seconds
        for n in range(1, args.runs + 1):
            cap: dict = {"events": []}
            try:
                result = await asyncio.wait_for(
                    run_once(control_center, case, cap, projects), limit
                )
                results.append(result)
                failures = cap.get("failures") or ([] if result[0] else ["failed"])
            except asyncio.TimeoutError:
                results.append((False, None, [], ["timeout"]))
                failures = [f"timeout after {limit:g}s"]
                cap.setdefault("tools", [])
                cap["written_words"] = new_words(projects, cap.get("before", set()))
            if failures and not why:
                why = golden_failures.shorten_reason(failures[0])
            if folder is not None:
                record = golden_failures.build_record(
                    case.id,
                    n,
                    case.message,
                    failures,
                    cap["events"],
                    cap.get("tools", []),
                    cap.get("first_result_ms"),
                    cap.get("eval_tokens"),
                    written_words=cap.get("written_words"),
                )
                passed = bool(results[-1][0])
                golden_failures.write_record(replies, golden_failures.reply_record(record, passed))
                if not passed:
                    golden_failures.write_record(folder, record)
                    wrote = True
        passes = sum(r[0] for r in results)
        times = [r[1] for r in results if r[1] is not None]
        med = f"{statistics.median(times):.0f}" if times else "-"
        tools = sorted({t for r in results for t in r[2]})
        unobs = sorted({u for r in results for u in r[3]})
        if (
            case.max_first_result_ms
            and times
            and statistics.median(times) > case.max_first_result_ms
        ):
            unobs.append("slow")
        rows.append(
            f"| {case.id} | {passes}/{args.runs} | {med} | {', '.join(tools) or '-'} "
            f"| {', '.join(unobs) or '-'} | {why or '-'} |"
        )
        failed_all = failed_all or passes == 0
        # Reason: a crash or Ctrl-C mid-run still leaves every finished row on disk.
        section = f"\n## Golden run {stamp}\n\n{header}" + "\n".join(rows) + "\n"
        out.write_text(prefix + section, encoding="utf-8")
    if wrote:
        print(f"Failure details: {folder}")
    return 1 if failed_all else 0


def resolve_case_files(args: argparse.Namespace) -> list[str]:
    """The case files this run loads; with --heldout, also move a default --out.

    Returns:
        Paths in load order: the held-out files sorted by name, or --cases split on commas.

    Raises:
        ValueError: --heldout is combined with a non-default --cases.
    """
    if not args.heldout:
        return [s.strip() for s in args.cases.split(",") if s.strip()]
    if args.cases != DEFAULT_CASES:
        raise ValueError("--heldout cannot be combined with --cases")
    if args.out == DEFAULT_OUT:
        args.out = HELDOUT_OUT
    return [str(p) for p in sorted(HELDOUT_DIR.glob("*.yaml"))]


async def main_async(args: argparse.Namespace) -> int:
    """Build the system (sandboxed unless live), run selected cases, return the exit code."""
    from core.config import load_config  # live system, imported lazily

    cases = load_case_files(resolve_case_files(args))
    only = {s for s in args.only.split(",") if s}
    cases = [
        c for c in cases if (not only or c.id in only) and (not args.tag or args.tag in c.tags)
    ]
    config = load_config(str(ROOT / "config.yaml"))
    print(f"front door: {apply_front_door(config, args)}")
    with contextlib.ExitStack() as stack:
        if not args.live:
            try:
                stack.enter_context(enter_sandbox(config, Path(args.sandbox)))
            except SandboxError as exc:
                print(f"refusing to start: {exc}", file=sys.stderr)
                return 3
        from run import WitsV3System  # after the sandbox: run.py opens its log at import

        system = WitsV3System(config)
        await system.initialize()
        try:
            return await run_cases(system.control_center, cases, args)
        finally:
            await shutdown_system(system)


async def shutdown_system(system) -> None:
    """Stop a WitsV3System's background work so a finished run's process can exit."""
    with contextlib.suppress(Exception):
        await system.shutdown()
    llm = getattr(system, "llm_interface", None)
    stop = getattr(getattr(llm, "reliability_manager", None), "stop_health_monitoring", None)
    if stop is not None:
        with contextlib.suppress(Exception):
            await stop()
    # Reason: WitsV3System.shutdown leaves the Ollama HTTP client open. Its connections were
    # then torn down after asyncio.run had closed the loop, which on Windows printed
    # "RuntimeError: Event loop is closed" at the end of every run. Close it while the loop runs.
    close = getattr(llm, "shutdown", None)
    if close is not None:
        with contextlib.suppress(Exception):
            await close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exits 2 before building anything if no safe mode was chosen."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.live and not args.ack:
        print("--live also needs --i-understand-this-touches-real-data", file=sys.stderr)
        return 2
    if not args.live and not args.sandbox:
        print("--sandbox DIR is required (or --live with the acknowledgement)", file=sys.stderr)
        return 2
    try:
        resolve_case_files(args)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
