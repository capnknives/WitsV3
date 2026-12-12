"""Self-update: follow ``origin/main`` by fast-forward only (roadmap item 2.11).

``wits update`` and the scheduled check in ``web/self_update_check.py`` both use ``check``
then ``apply``. Every doubt is a refusal: wrong branch, a failed fetch, anything that is
not a fast-forward, or a local file the update would change. The only ``reset --hard`` is
``rollback``, to the exact commit recorded before the update.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.runtime_paths import runtime_root

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GIT_TIMEOUT_SECONDS = 120
PIP_TIMEOUT_SECONDS = 900
_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class UpdatePlan:
    """What ``check`` found. ``state`` is ``ready``, ``current`` or ``refused``."""

    state: str
    message: str
    old: str = ""
    new: str = ""
    changed: tuple[str, ...] = ()
    tree_clean: bool = False


@dataclass(frozen=True)
class ApplyResult:
    """What ``apply`` did. ``merged`` stays True when only the pip step failed."""

    ok: bool
    message: str
    merged: bool = False
    pip_ran: bool = False


def _run(cmd: list[str], root: Path, timeout: int) -> tuple[int, str]:
    """Run one command in ``root``; return (exit code, stdout). Never raises."""
    # Reason: without this a fetch that wants a password would wait on a prompt nobody sees.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        done = subprocess.run(
            cmd, cwd=str(root), capture_output=True, text=True, timeout=timeout, env=env
        )
    except (OSError, subprocess.SubprocessError):
        return 1, ""
    return done.returncode, (done.stdout or "").strip()


def _git(root: Path, *args: str) -> tuple[int, str]:
    # Reason: quotepath off keeps non-ASCII file names comparable between the git lists.
    return _run(["git", "-c", "core.quotepath=off", *args], root, GIT_TIMEOUT_SECONDS)


def _refused(message: str) -> UpdatePlan:
    return UpdatePlan("refused", message)


def _lines(text: str) -> set[str]:
    return {line for line in text.splitlines() if line}


def check(root: Path = PROJECT_ROOT, require_clean: bool = False) -> UpdatePlan:
    """Fetch ``origin main`` and say whether a safe fast-forward is waiting.

    Args:
        root: The repository folder.
        require_clean: Also refuse when any tracked file has local edits. The scheduled
            check sets it, because only a clean tree may be rolled back.

    Returns:
        A plan; nothing in the working tree has been changed.
    """
    code, branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if code != 0:
        return _refused("this folder is not a git repository git can read")
    if branch != "main":
        return _refused(f"the folder is on branch '{branch}', not main")
    if _git(root, "fetch", "origin", "main")[0] != 0:
        return _refused("git fetch origin main failed")
    old_code, old = _git(root, "rev-parse", "HEAD")
    # Reason: the fetched commit is pinned by its full id here, so the merge below cannot
    # pick up something that arrives between the check and the merge.
    new_code, new = _git(root, "rev-parse", "FETCH_HEAD")
    if old_code != 0 or new_code != 0 or not _FULL_SHA.match(old) or not _FULL_SHA.match(new):
        return _refused("could not read the current or the fetched commit")
    if old == new:
        return UpdatePlan("current", f"already up to date ({old[:7]})", old, new)
    if _git(root, "merge-base", "--is-ancestor", old, new)[0] != 0:
        return _refused("not a fast-forward: this folder has commits that main does not")

    changed_code, changed = _git(root, "diff", "--name-only", old, new)
    edited_code, edited = _git(root, "diff", "--name-only", "HEAD")
    extra_code, untracked = _git(root, "ls-files", "--others", "--exclude-standard")
    if changed_code != 0 or edited_code != 0 or extra_code != 0:
        return _refused("could not list the changed or the locally edited files")
    overlap = sorted(_lines(changed) & (_lines(edited) | _lines(untracked)))
    if overlap:
        shown = ", ".join(overlap[:5]) + (" ..." if len(overlap) > 5 else "")
        return _refused(f"local changes in files the update touches: {shown}")
    tree_clean = not _lines(edited)
    if require_clean and not tree_clean:
        return _refused("tracked files have local edits, so a rollback would not be safe")
    files = tuple(sorted(_lines(changed)))
    message = f"update waiting: {old[:7]} -> {new[:7]}, {len(files)} file(s)"
    return UpdatePlan("ready", message, old, new, files, tree_clean)


def _pip_install(root: Path) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
    return _run(cmd, root, PIP_TIMEOUT_SECONDS)[0] == 0


def apply(plan: UpdatePlan, root: Path = PROJECT_ROOT) -> ApplyResult:
    """Fast-forward to the planned commit; install requirements if that file changed."""
    if plan.state != "ready":
        return ApplyResult(False, "nothing to apply")
    # Reason: --ff-only makes git itself refuse a non-fast-forward or an overwrite of a
    # local file, should anything have changed since check().
    if _git(root, "merge", "--ff-only", plan.new)[0] != 0:
        return ApplyResult(False, "git merge --ff-only refused; nothing was changed")
    done = f"updated {plan.old[:7]} -> {plan.new[:7]}"
    if "requirements.txt" not in plan.changed:
        return ApplyResult(True, done, merged=True)
    if not _pip_install(root):
        return ApplyResult(False, f"{done}, but pip install failed", merged=True, pip_ran=True)
    return ApplyResult(True, f"{done}; requirements installed", merged=True, pip_ran=True)


def rollback(pending: dict[str, Any], root: Path = PROJECT_ROOT) -> tuple[bool, str]:
    """Return to the commit recorded before the update. The only ``reset --hard`` here.

    Refuses unless the record says the tree was clean before the update, the folder is
    still on main at the commit the update moved it to, and no tracked file was edited
    since. Installs the old requirements again when the update had changed them.
    """
    previous, updated_to = str(pending.get("previous", "")), str(pending.get("updated_to", ""))
    if not _FULL_SHA.match(previous) or not _FULL_SHA.match(updated_to):
        return False, "no exact previous commit was recorded"
    if pending.get("tree_clean") is not True:
        return False, "the tree was not clean before the update"
    if _git(root, "rev-parse", "--abbrev-ref", "HEAD") != (0, "main"):
        return False, "the folder is no longer on main"
    if _git(root, "rev-parse", "HEAD") != (0, updated_to):
        return False, "the folder is no longer at the updated commit"
    if _git(root, "diff", "--name-only", "HEAD") != (0, ""):
        return False, "tracked files were edited after the update"
    if _git(root, "reset", "--hard", previous)[0] != 0:
        return False, "git reset failed"
    if pending.get("requirements_changed") and not _pip_install(root):
        return True, f"back on {previous[:7]}, but reinstalling its requirements failed"
    return True, f"back on {previous[:7]}"


def pending_path() -> Path:
    return runtime_root() / "self_update.json"


def write_pending(plan: UpdatePlan) -> None:
    """Record the commit to return to, for the health check after the restart."""
    record = {
        "previous": plan.old,
        "updated_to": plan.new,
        "tree_clean": plan.tree_clean,
        "requirements_changed": "requirements.txt" in plan.changed,
        # Reason: only the process that made the update may act on this record, so a
        # record left behind by a crash never triggers a rollback on a later restart.
        "pid": os.getpid(),
        "ts": int(time.time()),
    }
    path = pending_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")


def read_pending() -> dict[str, Any] | None:
    try:
        record = json.loads(pending_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def clear_pending() -> None:
    pending_path().unlink(missing_ok=True)


def _port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def ask_running_app_to_restart() -> str:
    """After ``wits update``: one line on what the running web app does next."""
    import httpx

    from core.config import load_config

    web = load_config().web_ui
    if not _port_open(web.port):
        return "WITS is not running; the next start uses the new code."
    if web.auto_reload:
        return "WITS is running with auto-reload on and restarts by itself."
    # Reason: the token is the app's own owner check. It is read from the environment
    # only, sent to this PC's loopback address only, and never printed or logged.
    token = os.getenv("WITSV3_WEB_TOKEN", "").strip()
    manual = "restart it yourself (/restart in chat) to load the new code."
    if not token:
        return f"WITS is running, but WITSV3_WEB_TOKEN is not set; {manual}"
    try:
        response = httpx.post(
            f"http://127.0.0.1:{web.port}/api/owner/restart",
            headers={"Authorization": f"Bearer {token}"},
            json={"confirm": "RESTART"},
            timeout=10.0,
        )
    except httpx.HTTPError as exc:
        return f"WITS did not answer the restart request ({type(exc).__name__}); {manual}"
    if response.status_code != 200:
        return f"WITS refused the restart request (HTTP {response.status_code}); {manual}"
    return "Asked the running WITS to restart cleanly."


async def run_update_command(args: list[str]) -> int:
    """``wits update [--check]``: plain one-line results; exit code 1 on a refusal."""
    parser = argparse.ArgumentParser(
        prog="wits update", description="Fast-forward this folder to origin/main."
    )
    parser.add_argument("--check", action="store_true", help="only report; change nothing")
    options = parser.parse_args(args)

    plan = check()
    print(f"wits update: {plan.state}: {plan.message}" if plan.state == "refused" else plan.message)
    if plan.state != "ready":
        return 1 if plan.state == "refused" else 0
    if options.check:
        return 0
    result = apply(plan)
    print(result.message)
    if result.merged:
        print(ask_running_app_to_restart() if result.ok else "WITS was not asked to restart.")
    return 0 if result.ok else 1
