"""Tests for run_web's --front-door option (in memory only, survives restarts)."""

import pytest

import run_web
from core.config import WitsV3Config


def test_native_is_the_default_front_door():
    # Reason: the owner made native the default on December 8, 2026, in code and in config.yaml.
    from pathlib import Path

    import yaml

    repo = Path(__file__).resolve().parents[2]
    data = yaml.safe_load((repo / "config.yaml").read_text("utf-8"))

    assert WitsV3Config().conversation.front_door == "native"
    assert data["conversation"]["front_door"] == "native"


def test_front_door_default_keeps_config_value():
    config = WitsV3Config()
    before = config.conversation.front_door
    args = run_web.build_parser().parse_args([])

    assert args.front_door == ""
    assert run_web.apply_front_door(config, args) == before
    assert config.conversation.front_door == before


@pytest.mark.parametrize("choice", ["legacy", "native"])
def test_front_door_flag_overrides_config_in_memory(choice):
    config = WitsV3Config()
    args = run_web.build_parser().parse_args(["--front-door", choice])

    assert run_web.apply_front_door(config, args) == choice
    assert config.conversation.front_door == choice


def test_front_door_rejects_unknown_value():
    with pytest.raises(SystemExit):
        run_web.build_parser().parse_args(["--front-door", "other"])


def test_owner_restart_flag_is_accepted_with_front_door():
    # Reason: web/owner_controls.py relaunches with the same arguments plus --restart.
    args = run_web.build_parser().parse_args(["--front-door", "native", "--restart"])

    assert args.front_door == "native"
    assert args.restart is True


def test_auto_reload_restart_passes_the_same_arguments(monkeypatch):
    seen = {}
    monkeypatch.setattr(run_web.sys, "argv", ["run_web.py", "--front-door", "native"])
    monkeypatch.setattr(run_web.time, "sleep", lambda _s: None)
    monkeypatch.setattr(run_web.os, "execv", lambda exe, argv: seen.update(exe=exe, argv=argv))

    run_web._restart_process()

    assert seen["argv"][1:] == ["run_web.py", "--front-door", "native"]


def test_front_door_flag_writes_no_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = WitsV3Config()
    args = run_web.build_parser().parse_args(["--front-door", "native"])

    run_web.apply_front_door(config, args)

    assert list(tmp_path.iterdir()) == []
