"""Scheduled self-update inside the web app (roadmap item 2.11). Off by default.

When ``self_update.enabled`` is true, ``run_web.py`` starts ``run_loop``. Each round runs
only when idle, updates with ``core/self_update.py``, and restarts through the clean path
in ``web/owner_controls.py``. The old process then stays just long enough to health-check
the new one (``supervise_restart``): a new build that cannot start cannot check itself.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from typing import Any

import httpx

from core import self_update, turn_metrics
from core.workspace.notify import send_owner_line
from web import owner_controls

logger = logging.getLogger("WitsV3.SelfUpdate")

HEALTH_PATH = "/api/status"
HEALTH_POLL_SECONDS = 2.0
BUSY_POLL_SECONDS = 5.0
# Reason: the auto-reload watcher reports file changes a moment after they happen; the
# "updating" flag has to outlive that moment when an update is undone without a restart.
RELOAD_SETTLE_SECONDS = 5.0

_updating = False


def updating() -> bool:
    """True while an update is changing files; auto-reload ignores those changes."""
    return _updating


def gpu_busy(threshold_percent: int) -> bool:
    """True when any GPU is above the threshold, or when the GPU cannot be read."""
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        values = [int(line) for line in done.stdout.split()]
    except (OSError, ValueError, subprocess.SubprocessError):
        # Reason: unsure means do nothing. A PC without nvidia-smi sets gpu_busy_percent: 0.
        return True
    return done.returncode != 0 or not values or max(values) > threshold_percent


async def busy_reason(settings: Any) -> str | None:
    """Why an update must wait, or None when WITS is idle."""
    if turn_metrics.active_turns() > 0:
        return "a turn is running"
    if settings.gpu_busy_percent > 0 and await asyncio.to_thread(
        gpu_busy, settings.gpu_busy_percent
    ):
        return "the GPU is busy or could not be read"
    return None


async def notify(line: str) -> None:
    """Log the line and push it to the phone when ntfy is set up; never raises."""
    logger.warning("Self-update: %s", line)
    try:
        await send_owner_line(line)
    except Exception as exc:
        logger.warning("Self-update push failed: %s", type(exc).__name__)


async def run_once(config: Any) -> str:
    """One scheduled check. Returns what happened, for the log and the tests."""
    global _updating
    settings = config.self_update
    if not settings.enabled:
        return "disabled"
    if not owner_controls.clean_exit_available():
        return "no clean restart path"
    if await busy_reason(settings):
        return "busy"
    plan = await asyncio.to_thread(self_update.check, require_clean=True)
    if plan.state != "ready":
        logger.info("Self-update check: %s", plan.message)
        return plan.state
    # Reason: the fetch takes time; a turn may have started while it ran.
    if await busy_reason(settings):
        return "busy"

    _updating = True
    result = await asyncio.to_thread(self_update.apply, plan)
    if not result.ok:
        outcome = "nothing was changed"
        if result.merged:
            record = {"previous": plan.old, "updated_to": plan.new, "tree_clean": plan.tree_clean}
            outcome = (await asyncio.to_thread(self_update.rollback, record))[1]
        await asyncio.sleep(RELOAD_SETTLE_SECONDS)
        _updating = False
        await notify(f"WITS update to {plan.new[:7]} failed ({result.message}); {outcome}")
        return "failed"

    self_update.write_pending(plan)
    # Reason: the new code is on disk but not loaded. Wait for idle again so the restart
    # never cuts a turn that began during the merge or the pip install.
    while await busy_reason(settings):
        await asyncio.sleep(BUSY_POLL_SECONDS)
    owner_controls.request_exit("restart")
    return "restarting"


async def run_loop(config: Any) -> None:
    """Check every ``self_update.interval_minutes`` until cancelled."""
    self_update.clear_pending()  # a record left by a crashed run is never acted on
    logger.info("Self-update check is on: every %s min", config.self_update.interval_minutes)
    while True:
        await asyncio.sleep(config.self_update.interval_minutes * 60)
        try:
            logger.debug("Self-update round: %s", await run_once(config))
        except Exception:
            logger.exception("Self-update round failed")


def start(config: Any) -> asyncio.Task | None:
    """Start the loop when enabled; None (and nothing running) when it is off."""
    if not config.self_update.enabled:
        return None
    return asyncio.create_task(run_loop(config))


async def healthy(url: str, timeout_seconds: float) -> bool:
    """Poll ``url`` until the app answers or the time is up."""
    deadline = time.monotonic() + timeout_seconds
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                # Reason: 401/403 come from the app's own auth check, so they also show it
                # is serving. No owner token is sent for a health check.
                if (await client.get(url)).status_code in (200, 401, 403):
                    return True
            except httpx.HTTPError:
                pass
            await asyncio.sleep(HEALTH_POLL_SECONDS)
    return False


def _stop(child: subprocess.Popen | None) -> None:
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill()


async def supervise_restart(child: subprocess.Popen | None, config: Any) -> str:
    """After a self-update restart: health-check the new process, roll back if it fails.

    Runs in the old process, after the web server and the stores have closed. Does nothing
    for an ordinary owner restart (no update record written by this process).
    """
    pending = self_update.read_pending()
    if pending is None or pending.get("pid") != os.getpid():
        return "not an update"
    settings = config.self_update
    owner_controls.extend_watchdog(
        settings.health_timeout_seconds + self_update.PIP_TIMEOUT_SECONDS + 60
    )
    new = str(pending.get("updated_to", ""))[:7]
    url = f"http://127.0.0.1:{config.web_ui.port}{HEALTH_PATH}"
    if await healthy(url, settings.health_timeout_seconds):
        self_update.clear_pending()
        await notify(f"WITS updated to {new}")
        return "healthy"

    await asyncio.to_thread(_stop, child)
    rolled_back, detail = await asyncio.to_thread(self_update.rollback, pending)
    self_update.clear_pending()
    owner_controls.relaunch(force=True)
    if rolled_back:
        await notify(f"WITS update to {new} failed its health check; {detail}, restarted")
        return "rolled back"
    await notify(f"WITS update to {new} failed its health check; NOT rolled back: {detail}")
    return "not rolled back"
