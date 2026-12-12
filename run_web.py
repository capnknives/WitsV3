# run_web.py
"""
Web UI entry point for WitsV3.

Starts the full WitsV3 system and serves the browser interface (desktop +
phone). Run with:  python run_web.py

    python run_web.py --front-door native

--front-door sets conversation.front_door for this run only; config.yaml is not changed.
"""

import argparse
import asyncio
import logging
import os
import socket
import sys
import time
from contextlib import suppress
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import uvicorn

from core.config import load_config
from core.logging_config import apply_logging_level
from core.guest_access import guest_access_enabled
from run import WitsV3System
from web import owner_controls, self_update_check
from web.server import create_app

logger = logging.getLogger("WitsV3.WebUI")


def _lan_ip() -> str:
    """Best-effort LAN IP for the 'open this on your phone' hint."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _port_in_use(host: str, port: int) -> bool:
    """Check whether something is already listening on the target port."""
    probe_host = "127.0.0.1" if host == "0.0.0.0" else host
    try:
        with socket.create_connection((probe_host, port), timeout=1.0):
            return True
    except OSError:
        return False


_PROJECT_ROOT = Path(__file__).resolve().parent

# Source that, when changed, should trigger a web-UI restart.
_RELOAD_WATCH_EXTENSIONS = (".py", ".yaml", ".yml", ".html", ".js", ".css")

# Volatile / generated directories whose changes must NOT trigger a restart
# (logs and memory churn constantly; a restart loop would be the result).
_RELOAD_IGNORED_DIR_PARTS = (
    "/.git/",
    "/__pycache__/",
    "/.venv/",
    "/.pytest_cache/",
    "/var/",
    "/logs/",
    "/data/",
    "/memory/",
    "/exports/",
    "/sessions/",
    "/documents/",
    "/user_files/",
    "/workspace/",
    "/node_modules/",
    "/.mypy_cache/",
    "/.ruff_cache/",
)


def _reload_watch_filter(_change, path: str) -> bool:
    """watchfiles predicate: True only for editable project source files."""
    normalized = path.replace("\\", "/").lower()
    if any(part in normalized for part in _RELOAD_IGNORED_DIR_PARTS):
        return False
    return normalized.endswith(_RELOAD_WATCH_EXTENSIONS)


async def _wait_for_source_change() -> bool:
    """Block until a watched source file changes; return True when one does.

    Returns False if file watching is unavailable (watchfiles missing), so the
    caller can fall back to serving without auto-reload.
    """
    try:
        from watchfiles import awatch
    except ImportError:
        logger.warning(
            "watchfiles is not installed; auto-reload disabled "
            "(install uvicorn[standard] to enable it)."
        )
        return False

    async for changes in awatch(_PROJECT_ROOT, watch_filter=_reload_watch_filter):
        # Reason: a self-update changes source files and then restarts through the clean
        # path with a health check; an auto-reload in the middle would skip both.
        if self_update_check.updating():
            continue
        names = sorted({Path(p).name for _, p in changes})
        preview = ", ".join(names[:5]) + (" …" if len(names) > 5 else "")
        logger.info("Source change detected (%s); restarting web UI.", preview)
        print(f"\n[auto-reload] change detected: {preview} — restarting web UI...\n")
        return True
    return False


async def _serve_with_auto_reload(server: "uvicorn.Server") -> bool:
    """Run the server alongside a file watcher.

    Returns True if a source change requested a restart, False if the server
    stopped on its own (e.g. Ctrl-C).
    """
    serve_task = asyncio.create_task(server.serve())
    watch_task = asyncio.create_task(_wait_for_source_change())

    done, _pending = await asyncio.wait(
        {serve_task, watch_task}, return_when=asyncio.FIRST_COMPLETED
    )

    restart = False
    if watch_task in done and watch_task.result():
        # A change fired first — ask uvicorn to shut down gracefully, then wait.
        restart = True
        server.should_exit = True
        await serve_task
    else:
        # Server exited on its own; stop watching.
        watch_task.cancel()
        with suppress(asyncio.CancelledError):
            await watch_task
        if not serve_task.done():
            await serve_task

    return restart


def _restart_process() -> None:
    """Re-exec this process with the same interpreter and arguments.

    The server socket has already been released (graceful shutdown awaited
    before this call), so the fresh process can rebind the port cleanly.
    """
    print("[auto-reload] restarting now...\n")
    sys.stdout.flush()
    time.sleep(0.5)  # small margin for the OS to release the listening socket
    os.execv(sys.executable, [sys.executable, *sys.argv])


GRACEFUL_SHUTDOWN_SECONDS = 5


async def serve_until_stopped(
    server: "uvicorn.Server", system, auto_reload: bool
) -> tuple[bool, str | None]:
    """Serve until the server stops, then shut the system down (memory store included).

    An owner ``/shutdown`` or ``/restart`` (web/owner_controls.py) asks the server to stop
    here instead of killing the process, so FastAPI's shutdown and ``system.shutdown()``
    both run and the SQLite store is closed before the process exits or relaunches.

    Returns:
        ``(restart_requested, owner_action)``: whether auto-reload asked for a restart, and
        ``"shutdown"``, ``"restart"`` or None for an owner command.
    """
    requested: dict[str, str] = {}

    def _on_owner_exit(action: str) -> None:
        requested["action"] = action
        server.should_exit = True

    owner_controls.register_exit_handler(_on_owner_exit)
    restart_requested = False
    try:
        if auto_reload:
            restart_requested = await _serve_with_auto_reload(server)
        else:
            await server.serve()
    finally:
        try:
            await system.shutdown()
        finally:
            owner_controls.register_exit_handler(None)
    return restart_requested, requested.get("action")


def startup_urls(config, port: int, web_token: str) -> tuple[str, str | None]:
    """Return (localhost_url, lan_url_for_phone).

    When guest access is enabled, the LAN URL must NOT embed the owner token —
    family testers use /join with an invite code instead.
    """
    lan_ip = _lan_ip()
    if web_token:
        localhost = f"http://localhost:{port}/?owner_token={web_token}"
    else:
        localhost = f"http://localhost:{port}/"

    if guest_access_enabled(config):
        return localhost, f"http://{lan_ip}:{port}/join"

    if web_token:
        return localhost, f"http://{lan_ip}:{port}/?owner_token={web_token}"
    return localhost, f"http://{lan_ip}:{port}/"


def build_parser() -> argparse.ArgumentParser:
    """Command-line options for the web UI."""
    parser = argparse.ArgumentParser(description="Start the WitsV3 web UI.")
    # Reason: same option as scripts/golden_run.py, kept here so the web entry point does
    # not import the golden-run script.
    parser.add_argument(
        "--front-door",
        choices=("legacy", "native"),
        default="",
        help="conversation.front_door for this run only (default: what config.yaml says)",
    )
    # Reason: the owner restart (web/owner_controls.py, tools/self_repair_tools.py)
    # relaunches this script with --restart appended; it must be accepted, and it does nothing.
    parser.add_argument("--restart", action="store_true", help=argparse.SUPPRESS)
    return parser


def apply_front_door(config, args) -> str:
    """Set conversation.front_door from --front-door, in memory only; return the value in use.

    Nothing is written to config.yaml. Both restart paths (auto-reload and the owner
    restart) relaunch with the same command-line arguments, so the choice carries over.
    """
    chosen = getattr(args, "front_door", "")
    if chosen:
        config.conversation.front_door = chosen
    return config.conversation.front_door


async def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config()
    front_door = apply_front_door(config, args)
    apply_logging_level(config.logging_level)

    if not config.web_ui.enabled:
        print("web_ui.enabled is false in config.yaml - nothing to do.")
        return 1

    if _port_in_use(config.web_ui.host, config.web_ui.port):
        port = config.web_ui.port
        print()
        print(f"  WitsV3 Web UI looks like it's ALREADY RUNNING on port {port}.")
        print(f"  Just open:  http://localhost:{port}")
        print()
        print("  If you actually want to restart it, stop the other instance first:")
        print(f"    Get-NetTCPConnection -LocalPort {port} -State Listen | ")
        print("        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }")
        print()
        return 1

    system = WitsV3System(config)
    await system.initialize()

    app = create_app(system)

    host, port = config.web_ui.host, config.web_ui.port
    web_token = os.getenv("WITSV3_WEB_TOKEN", "")
    localhost_url, phone_url = startup_urls(config, port, web_token)
    guests_on = guest_access_enabled(config)
    print()
    print("=" * 72)
    print("  WitsV3 Web UI is starting")
    print(f"    This PC (owner):  {localhost_url}")
    if host == "0.0.0.0" and phone_url:
        if guests_on:
            print(f"    Family testers:   {phone_url}")
            print("                      (invite code required — never share your owner token)")
        else:
            print(f"    Your phone:       {phone_url}")
            print(
                "                      (localhost-only owner_token; prefer typing token on phone)"
            )
        try:
            import qrcode

            qr = qrcode.QRCode(border=1)
            qr.add_data(phone_url)
            label = "family tester" if guests_on else "phone"
            print(f"\n  Scan for {label} (no owner token in this QR):\n")
            qr.print_ascii(invert=True)
        except ImportError:
            pass
    source = "--front-door, this run only" if args.front_door else "config.yaml"
    print(f"  Front door:       {front_door} ({source})")
    auto_reload = config.web_ui.auto_reload
    if auto_reload:
        print("  Auto-reload:      ON (editing project source restarts the web UI)")
    print("=" * 72)
    print()

    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="info",
            access_log=False,
            # Reason: without a limit uvicorn waits for every open connection (a chat
            # stream in another tab) before it stops, so a restart could hang.
            timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_SECONDS,
        )
    )
    update_task = self_update_check.start(config)  # None unless self_update.enabled
    restart_requested, owner_action = await serve_until_stopped(server, system, auto_reload)
    if update_task is not None:
        update_task.cancel()

    if restart_requested:
        _restart_process()  # replaces this process; does not return
    if owner_action == "restart":
        child = owner_controls.relaunch()  # a new process; this one ends by returning
        # Reason: after a self-update this process waits for the new one to answer and
        # goes back to the previous commit if it does not. Any other restart returns at once.
        await self_update_check.supervise_restart(child, config)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nGoodbye!")
        sys.exit(0)
