"""Owner /shutdown and /restart stop the web process cleanly (2.8 prerequisite).

The old path ended the process with os._exit(0), which skipped FastAPI's shutdown and left
the SQLite write-ahead log open. These tests show the stores are closed first.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI

import run_web
from core.memory_manager import MemoryManager
from run import WitsV3System
from tests.core.sqlite_memory_helpers import FakeEmbedder, make_config
from web import owner_controls


class FakeTimer:
    """Stands in for threading.Timer so no test ever arms a real hard exit."""

    made: list[FakeTimer] = []

    def __init__(self, interval, function, args=()):
        self.interval, self.function, self.args = interval, function, args
        self.started = self.cancelled = False
        self.daemon = False
        FakeTimer.made.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.function(*self.args)


@pytest.fixture(autouse=True)
def safe_process(monkeypatch):
    """Record exits and relaunches instead of doing them; reset the module state."""
    calls = {"exit": [], "popen": []}
    FakeTimer.made = []
    monkeypatch.setattr(owner_controls.threading, "Timer", FakeTimer)
    monkeypatch.setattr(owner_controls.os, "_exit", lambda code: calls["exit"].append(code))
    monkeypatch.setattr(
        owner_controls.subprocess, "Popen", lambda cmd, cwd=None: calls["popen"].append(cmd)
    )
    monkeypatch.setattr(owner_controls.sys, "argv", ["run_web.py", "--front-door", "native"])
    monkeypatch.setattr(owner_controls, "_exit_handler", None)
    monkeypatch.setattr(owner_controls, "_watchdog", None)
    monkeypatch.setattr(owner_controls, "_relaunched", False)
    return calls


def test_relaunch_command_keeps_arguments_and_one_restart_flag(monkeypatch):
    monkeypatch.setattr(
        owner_controls.sys, "argv", ["run_web.py", "--restart", "--front-door", "native"]
    )
    cmd = owner_controls.relaunch_command()
    assert cmd[1:] == ["run_web.py", "--front-door", "native", "--restart"]


def test_with_a_handler_the_process_is_not_killed(safe_process):
    asked = []
    owner_controls.register_exit_handler(asked.append)

    owner_controls.request_exit("restart")

    assert asked == ["restart"]
    assert safe_process == {"exit": [], "popen": []}
    watchdog = FakeTimer.made[-1]
    assert watchdog.started and watchdog.daemon
    assert watchdog.interval == owner_controls.CLEAN_EXIT_TIMEOUT_SECONDS


def test_without_a_handler_the_old_hard_exit_still_runs(safe_process):
    owner_controls.request_exit("shutdown")
    assert safe_process == {"exit": [0], "popen": []}

    owner_controls.request_exit("restart")
    assert safe_process["exit"] == [0, 0]
    assert len(safe_process["popen"]) == 1


def test_handler_that_fails_falls_back_to_the_hard_exit(safe_process):
    def broken(_action):
        raise RuntimeError("server object gone")

    owner_controls.register_exit_handler(broken)
    owner_controls.request_exit("shutdown")
    assert safe_process["exit"] == [0]
    assert FakeTimer.made[-1].cancelled


def test_watchdog_forces_the_exit_and_relaunches_only_once(safe_process):
    owner_controls.register_exit_handler(lambda _action: None)
    owner_controls.request_exit("restart")
    # The clean stop got as far as relaunching, then the old process would not end.
    owner_controls.relaunch()

    FakeTimer.made[-1].fire()

    assert safe_process["exit"] == [0]
    assert len(safe_process["popen"]) == 1


def test_clearing_the_handler_leaves_the_watchdog_armed():
    owner_controls.register_exit_handler(lambda _action: None)
    owner_controls.request_exit("shutdown")
    owner_controls.register_exit_handler(None)
    assert not FakeTimer.made[-1].cancelled


@pytest.mark.asyncio
async def test_schedule_owner_action_calls_request_exit_after_the_delay(monkeypatch):
    asked = []
    monkeypatch.setattr(owner_controls, "request_exit", asked.append)

    result = owner_controls.schedule_owner_action("restart", delay_seconds=0.0)

    assert result["action"] == "restart" and result["delay_seconds"] == 0.3
    assert "same port" in result["message"]
    assert asked == []
    await asyncio.sleep(0.45)
    assert asked == ["restart"]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["restart", "shutdown"])
async def test_owner_exit_runs_app_shutdown_and_closes_the_memory_store(
    tmp_path, safe_process, action
):
    """End to end on a real uvicorn server: the store is closed before any relaunch."""
    config = make_config(tmp_path)
    system = WitsV3System(config)
    system.memory_manager = MemoryManager(config, FakeEmbedder())
    await system.memory_manager.initialize()
    await system.memory_manager.add_memory(type="NOTE", source="t", content_text="before exit")
    wal = Path(config.memory_manager.sqlite_path + "-wal")
    assert wal.exists()

    order: list[str] = []

    @asynccontextmanager
    async def lifespan(_app):
        yield
        # FastAPI's shutdown: skipped by the old os._exit path.
        order.append("app shutdown")
        assert system.memory_manager.backend.db is not None

    app = FastAPI(lifespan=lifespan)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
    )

    async def owner_types_the_command():
        while not server.started:
            await asyncio.sleep(0.01)
        owner_controls.request_exit(action)

    trigger = asyncio.create_task(owner_types_the_command())
    restart_requested, owner_action = await asyncio.wait_for(
        run_web.serve_until_stopped(server, system, auto_reload=False), timeout=20
    )
    await trigger

    assert (restart_requested, owner_action) == (False, action)
    assert order == ["app shutdown"]
    assert system.memory_manager.backend.db is None
    assert not wal.exists()
    # Nothing was killed and nothing relaunched yet: main() relaunches after this returns.
    assert safe_process == {"exit": [], "popen": []}
    assert owner_controls._exit_handler is None


@pytest.mark.asyncio
async def test_system_shutdown_closes_memory_even_if_serving_fails(tmp_path):
    config = make_config(tmp_path)
    system = WitsV3System(config)
    system.memory_manager = MemoryManager(config, FakeEmbedder())
    await system.memory_manager.initialize()

    class BrokenServer:
        should_exit = False

        async def serve(self):
            raise OSError("port already in use")

    with pytest.raises(OSError):
        await run_web.serve_until_stopped(BrokenServer(), system, auto_reload=False)

    assert system.memory_manager.backend.db is None
    assert owner_controls._exit_handler is None
