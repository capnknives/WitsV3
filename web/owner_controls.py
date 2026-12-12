"""Owner-only process controls for the Web UI.

Richard (creator) can type /shutdown or /restart in chat, or call the
matching API. Both paths require a matching WITSV3_WEB_TOKEN — if the
token is unset in .env, these controls refuse rather than trust an
open network UI.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

logger = logging.getLogger("WitsV3.OwnerControls")

# Exact chat-line commands (case-insensitive). Natural-language requests
# still go through the agent and are intentionally NOT killed this way.
SHUTDOWN_COMMANDS = frozenset({"/shutdown", "/stop", "/kill", "/quit"})
RESTART_COMMANDS = frozenset({"/restart"})
ALL_OWNER_COMMANDS = SHUTDOWN_COMMANDS | RESTART_COMMANDS


def parse_owner_command(message: str) -> str | None:
    """Return 'shutdown' or 'restart' if *message* is an owner slash command."""
    text = (message or "").strip().lower()
    if not text:
        return None
    # Allow optional trailing punctuation: /shutdown!  /restart.
    core = text.rstrip(".!")
    if core in SHUTDOWN_COMMANDS:
        return "shutdown"
    if core in RESTART_COMMANDS:
        return "restart"
    return None


def extract_bearer_token(request: Request) -> str:
    """Read the bearer token from the Authorization header only.

    Query-string tokens are intentionally not accepted — they leak via URLs,
    QR codes, browser history, and Referer headers.
    """
    header = request.headers.get("authorization", "")
    if header.startswith("Bearer "):
        return header.removeprefix("Bearer ").strip()
    return ""


def configured_web_token() -> str:
    return os.getenv("WITSV3_WEB_TOKEN", "").strip()


def owner_auth_failure(request: Request) -> JSONResponse | None:
    """Return a 401/403 response if the caller is not the configured owner."""
    detail = owner_auth_detail(request)
    if detail is None:
        return None
    status = 403 if "WITSV3_WEB_TOKEN" in detail else 401
    return JSONResponse({"detail": detail}, status_code=status)


def owner_auth_detail(request: Request) -> str | None:
    """Return an error detail string if unauthorized, else None."""
    expected = configured_web_token()
    if not expected:
        return (
            "Owner controls require WITSV3_WEB_TOKEN in .env so WITS "
            "can verify the requester is you."
        )
    presented = extract_bearer_token(request)
    if presented != expected:
        return "unauthorized — your web token does not match WITSV3_WEB_TOKEN"
    return None


# Reason: set by run_web.py to the function that asks the web server to stop. The owner
# controls used to end the process with os._exit(0), which skipped the app's shutdown and
# so never closed the SQLite memory store (its write-ahead log stayed open). With a handler
# registered, an owner shutdown or restart goes through the same clean stop as Ctrl-C.
_exit_handler: Callable[[str], None] | None = None
_watchdog: threading.Timer | None = None
_relaunched = False

# Reason: a clean stop waits for open requests, the app's shutdown and the stores closing.
# If that has not finished after this long, the old hard exit runs so the owner is never
# left with a process that will not stop.
CLEAN_EXIT_TIMEOUT_SECONDS = 30.0


def register_exit_handler(handler: Callable[[str], None] | None) -> None:
    """Register (or clear, with None) the clean-stop function for owner shutdown/restart.

    Args:
        handler: Called with ``"shutdown"`` or ``"restart"`` on the event loop. It must only
            ask the server to stop; the caller of ``server.serve()`` then closes the system
            and, for a restart, calls ``relaunch()``.
    """
    global _exit_handler, _relaunched
    _exit_handler = handler
    if handler is not None:
        _relaunched = False
        # Reason: clearing the handler after a clean stop leaves the watchdog armed, so a
        # stray thread that keeps the finished process alive is still ended on time.
        _cancel_watchdog()


def relaunch_command() -> list[str]:
    """The command that starts this entry script again, with one ``--restart`` flag."""
    cmd = [sys.executable, sys.argv[0]]
    cmd += [a for a in sys.argv[1:] if a != "--restart"]
    cmd.append("--restart")
    return cmd


def clean_exit_available() -> bool:
    """True while run_web.py is serving, so ``request_exit`` stops the app cleanly."""
    return _exit_handler is not None


def relaunch(force: bool = False) -> subprocess.Popen | None:
    """Start the same entry script again as a new process (at most once).

    Args:
        force: Start it even if this process already relaunched once. Only the self-update
            rollback uses it, after it has stopped the process from the first relaunch.

    Returns:
        The new process, or None when nothing was started.
    """
    global _relaunched
    if _relaunched and not force:
        return None
    _relaunched = True
    cmd = relaunch_command()
    logger.warning("Owner-triggered restart: %s", " ".join(cmd))
    return subprocess.Popen(cmd, cwd=os.getcwd())


def _cancel_watchdog() -> None:
    global _watchdog
    if _watchdog is not None:
        _watchdog.cancel()
        _watchdog = None


def _hard_exit(action: str) -> None:
    """Last resort: end the process at once, without the app's shutdown."""
    if action == "restart":
        relaunch()
    logger.warning("Owner-triggered %s: exiting the web process without a clean stop", action)
    os._exit(0)


def _watchdog_expired(action: str) -> None:
    logger.error(
        "Clean %s did not finish in %.0fs; forcing the process to exit",
        action,
        CLEAN_EXIT_TIMEOUT_SECONDS,
    )
    _hard_exit(action)


def extend_watchdog(seconds: float) -> None:
    """Give the stopped process ``seconds`` more before the hard exit.

    Reason: after a self-update restart the old process stays to health-check the new one
    (web/self_update_check.py), which takes longer than the clean-stop limit.
    """
    _arm_watchdog("shutdown", seconds)


def _arm_watchdog(action: str, seconds: float = CLEAN_EXIT_TIMEOUT_SECONDS) -> None:
    global _watchdog
    _cancel_watchdog()
    _watchdog = threading.Timer(seconds, _watchdog_expired, args=(action,))
    # Reason: a daemon thread never keeps the process alive once the clean stop finishes.
    _watchdog.daemon = True
    _watchdog.start()


def request_exit(action: str) -> None:
    """Stop the web process for ``action``: cleanly when a handler is registered."""
    handler = _exit_handler
    if handler is None:
        # Reason: no handler means the app is not being served by run_web.py, so there is
        # no known shutdown to run; keep the old behaviour there.
        _hard_exit(action)
        return
    logger.warning("Owner-triggered %s: stopping the web server cleanly", action)
    _arm_watchdog(action)
    try:
        handler(action)
    except Exception:
        logger.exception("Clean %s could not start", action)
        _cancel_watchdog()
        _hard_exit(action)


def schedule_owner_action(action: str, delay_seconds: float = 1.0) -> dict[str, Any]:
    """Schedule a process shutdown (or restart) after the current response finishes."""
    if action not in ("shutdown", "restart"):
        raise ValueError(f"unknown owner action: {action}")

    delay = max(0.3, min(float(delay_seconds), 10.0))
    loop = asyncio.get_running_loop()
    if action == "restart":
        loop.call_later(delay, request_exit, "restart")
        message = f"Restarting WITS in {delay:.0f}s. The web UI will come back up on the same port."
    else:
        loop.call_later(delay, request_exit, "shutdown")
        message = (
            f"Shutting down WITS in {delay:.0f}s. "
            "Port 8000 will be free afterward — start again with start_web_ui.bat when ready."
        )
    return {"success": True, "action": action, "delay_seconds": delay, "message": message}


def owner_command_reply(action: str) -> str:
    if action == "restart":
        return "Owner command accepted. Restarting the WITS web process now so fresh code can load…"
    return (
        "Owner command accepted. Force-shutting down the WITS web process now. "
        "You can relaunch with start_web_ui.bat when you're ready."
    )
