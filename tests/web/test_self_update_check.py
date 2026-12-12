"""Tests for web/self_update_check.py. git, pip, nvidia-smi and the network are all faked."""

import os
import subprocess

import pytest

from core import self_update, turn_metrics
from core.config import WitsV3Config
from web import owner_controls, self_update_check

OLD, NEW = "a" * 40, "b" * 40
READY = self_update.UpdatePlan("ready", "update waiting", OLD, NEW, ("core/x.py",), True)


def _config(enabled=True):
    config = WitsV3Config()
    config.self_update.enabled = enabled
    return config


@pytest.fixture
def world(monkeypatch, tmp_path):
    """An idle app with an update waiting; records every action instead of doing it."""
    calls = {"check": 0, "apply": 0, "rollback": [], "exit": [], "relaunch": [], "lines": []}

    def check(require_clean=False):
        calls["check"] += 1
        assert require_clean is True
        return READY

    def apply(plan):
        calls["apply"] += 1
        return self_update.ApplyResult(True, "updated", merged=True)

    def rollback(record):
        calls["rollback"].append(record)
        return True, f"back on {OLD[:7]}"

    async def push(line):
        calls["lines"].append(line)
        return True

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(self_update, "check", check)
    monkeypatch.setattr(self_update, "apply", apply)
    monkeypatch.setattr(self_update, "rollback", rollback)
    monkeypatch.setattr(self_update, "pending_path", lambda: tmp_path / "self_update.json")
    monkeypatch.setattr(self_update_check, "gpu_busy", lambda threshold: False)
    monkeypatch.setattr(self_update_check, "send_owner_line", push)
    monkeypatch.setattr(self_update_check.asyncio, "sleep", no_sleep)
    monkeypatch.setattr(self_update_check, "_updating", False)
    monkeypatch.setattr(owner_controls, "clean_exit_available", lambda: True)
    monkeypatch.setattr(owner_controls, "request_exit", calls["exit"].append)
    monkeypatch.setattr(owner_controls, "extend_watchdog", lambda seconds: None)
    monkeypatch.setattr(
        owner_controls, "relaunch", lambda force=False: calls["relaunch"].append(force)
    )
    monkeypatch.setattr(turn_metrics, "_active_turn_ids", set())
    return calls


@pytest.mark.asyncio
async def test_disabled_by_default_does_nothing(world):
    assert await self_update_check.run_once(WitsV3Config()) == "disabled"
    assert self_update_check.start(WitsV3Config()) is None
    assert world["check"] == 0 and world["exit"] == []


@pytest.mark.asyncio
async def test_skips_while_a_turn_is_running(world):
    turn = turn_metrics.start_turn("web", "s1", 5)
    assert turn_metrics.active_turns() == 1
    assert await self_update_check.run_once(_config()) == "busy"
    assert world["check"] == 0 and world["apply"] == 0 and world["exit"] == []
    await turn_metrics.finish_turn(turn, "ok")
    assert turn_metrics.active_turns() == 0
    assert await self_update_check.run_once(_config()) == "restarting"


@pytest.mark.asyncio
async def test_skips_while_the_gpu_is_busy(world, monkeypatch):
    monkeypatch.setattr(self_update_check, "gpu_busy", lambda threshold: True)
    assert await self_update_check.run_once(_config()) == "busy"
    assert world["check"] == 0 and world["exit"] == []


def test_gpu_that_cannot_be_read_counts_as_busy(monkeypatch):
    def missing(cmd, **_kwargs):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(self_update_check.subprocess, "run", missing)
    assert self_update_check.gpu_busy(20) is True

    def reading(value):
        return lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=f"{value}\n")

    monkeypatch.setattr(self_update_check.subprocess, "run", reading(3))
    assert self_update_check.gpu_busy(20) is False
    monkeypatch.setattr(self_update_check.subprocess, "run", reading(85))
    assert self_update_check.gpu_busy(20) is True


@pytest.mark.asyncio
async def test_skips_without_the_clean_restart_path(world, monkeypatch):
    monkeypatch.setattr(owner_controls, "clean_exit_available", lambda: False)
    assert await self_update_check.run_once(_config()) == "no clean restart path"
    assert world["check"] == 0


@pytest.mark.asyncio
async def test_refused_plan_is_not_applied(world, monkeypatch):
    refused = self_update.UpdatePlan("refused", "the folder is on branch 'x', not main")
    monkeypatch.setattr(self_update, "check", lambda require_clean=False: refused)
    assert await self_update_check.run_once(_config()) == "refused"
    assert world["apply"] == 0 and world["exit"] == []


@pytest.mark.asyncio
async def test_update_records_previous_commit_then_restarts_cleanly(world):
    assert await self_update_check.run_once(_config()) == "restarting"
    assert world["apply"] == 1 and world["exit"] == ["restart"]
    record = self_update.read_pending()
    assert record["previous"] == OLD and record["updated_to"] == NEW
    assert record["pid"] == os.getpid()
    assert self_update_check.updating() is True  # auto-reload stays out of the way


@pytest.mark.asyncio
async def test_failed_pip_rolls_back_without_a_restart(world, monkeypatch):
    failed = self_update.ApplyResult(False, "pip install failed", merged=True, pip_ran=True)
    monkeypatch.setattr(self_update, "apply", lambda plan: failed)
    assert await self_update_check.run_once(_config()) == "failed"
    assert world["rollback"][0]["previous"] == OLD and world["exit"] == []
    assert self_update_check.updating() is False
    assert "failed" in world["lines"][0]


class FakeChild:
    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


@pytest.mark.asyncio
async def test_healthy_restart_keeps_the_update_and_pushes_one_line(world, monkeypatch):
    async def up(url, timeout_seconds):
        assert url == "http://127.0.0.1:8000/api/status"
        return True

    monkeypatch.setattr(self_update_check, "healthy", up)
    self_update.write_pending(READY)
    child = FakeChild()
    assert await self_update_check.supervise_restart(child, _config()) == "healthy"
    assert world["rollback"] == [] and world["relaunch"] == [] and not child.terminated
    assert world["lines"] == [f"WITS updated to {NEW[:7]}"]
    assert self_update.read_pending() is None


@pytest.mark.asyncio
async def test_failed_health_check_rolls_back_and_restarts_again(world, monkeypatch):
    async def down(url, timeout_seconds):
        return False

    monkeypatch.setattr(self_update_check, "healthy", down)
    self_update.write_pending(READY)
    child = FakeChild()
    assert await self_update_check.supervise_restart(child, _config()) == "rolled back"
    assert child.terminated
    assert world["rollback"][0]["previous"] == OLD
    assert world["rollback"][0]["updated_to"] == NEW
    assert world["relaunch"] == [True]
    assert "failed its health check" in world["lines"][0]
    assert self_update.read_pending() is None


@pytest.mark.asyncio
async def test_ordinary_restart_is_left_alone(world, monkeypatch):
    async def never(url, timeout_seconds):
        raise AssertionError("no health check for an ordinary restart")

    monkeypatch.setattr(self_update_check, "healthy", never)
    assert await self_update_check.supervise_restart(None, _config()) == "not an update"
    # A record written by another process (a crashed earlier run) is not acted on either.
    self_update.write_pending(READY)
    record = self_update.read_pending()
    record["pid"] = -1
    self_update.pending_path().write_text(__import__("json").dumps(record), encoding="utf-8")
    assert await self_update_check.supervise_restart(None, _config()) == "not an update"
    assert world["rollback"] == []
