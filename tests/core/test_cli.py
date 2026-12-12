"""Tests for the single ``wits`` command (core/cli.py): parsing, dispatch, old entry points."""

import importlib
import inspect
import os
import sys
import types
from pathlib import Path

import pytest

from core import cli

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def entry(monkeypatch):
    """Stand-in entry scripts that record how they were called; process state is restored."""
    calls: list[tuple] = []

    async def web_main(argv=None):
        calls.append(("run_web.main", argv, list(sys.argv), os.getcwd()))
        return 0

    async def run_main():
        calls.append(("run.main", None, list(sys.argv), os.getcwd()))
        return 0

    async def run_test_mode():
        calls.append(("run.run_test_mode", None, list(sys.argv), os.getcwd()))
        return 1

    async def background_main():
        calls.append(("run_background_agent.main", None, list(sys.argv), os.getcwd()))

    fakes = {
        "run_web": types.SimpleNamespace(main=web_main),
        "run": types.SimpleNamespace(main=run_main, run_test_mode=run_test_mode),
        "run_background_agent": types.SimpleNamespace(main=background_main),
    }
    # Reason: import_module returns what sys.modules holds, so the real scripts (and the
    # system they would start) are never loaded here.
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)
    # Reason: main() changes the working directory, sys.argv and sys.path on purpose;
    # monkeypatch puts all three back after each test.
    monkeypatch.chdir(Path.cwd())
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return calls


def test_web_passes_flags_through_unchanged(entry):
    assert cli.main(["web", "--front-door", "native"]) == 0
    name, argv, sys_argv, cwd = entry[0]
    assert name == "run_web.main"
    assert argv == ["--front-door", "native"]
    assert sys_argv == [str(ROOT / "run_web.py"), "--front-door", "native"]
    assert Path(cwd) == ROOT


def test_web_help_goes_to_run_web_own_parser(entry):
    assert cli.main(["web", "--help"]) == 0
    assert entry[0][1] == ["--help"]


def test_web_restart_flag_is_accepted(entry):
    cli.main(["web", "--restart"])
    assert entry[0][1] == ["--restart"]


def test_cli_calls_run_main_with_script_argv(entry):
    assert cli.main(["cli"]) == 0
    name, _argv, sys_argv, cwd = entry[0]
    assert name == "run.main"
    assert sys_argv == [str(ROOT / "run.py")]
    assert Path(cwd) == ROOT


def test_cli_test_flag_reaches_run_py_through_sys_argv(entry):
    cli.main(["cli", "--test"])
    assert entry[0][2] == [str(ROOT / "run.py"), "--test"]


def test_test_runs_self_check_and_returns_its_exit_code(entry):
    assert cli.main(["test"]) == 1
    name, _argv, sys_argv, _cwd = entry[0]
    assert name == "run.run_test_mode"
    assert sys_argv == [str(ROOT / "run.py"), "--test"]


def test_background_calls_its_main_and_none_means_zero(entry):
    assert cli.main(["background"]) == 0
    assert entry[0][0] == "run_background_agent.main"
    assert entry[0][2] == [str(ROOT / "run_background_agent.py")]


def test_relaunch_command_points_at_the_script_not_the_wits_launcher(entry):
    """After ``wits web``, an owner restart starts run_web.py again, as it always did."""
    from web import owner_controls

    cli.main(["web", "--front-door", "legacy"])
    assert owner_controls.relaunch_command() == [
        sys.executable,
        str(ROOT / "run_web.py"),
        "--front-door",
        "legacy",
        "--restart",
    ]


def test_keyboard_interrupt_is_a_clean_exit(entry, monkeypatch, capsys):
    def interrupted(coro):
        coro.close()
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.asyncio, "run", interrupted)
    assert cli.main(["cli"]) == 0
    assert "Goodbye" in capsys.readouterr().out


def test_missing_entry_script_is_reported(entry, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    assert cli.main(["web"]) == 2
    assert "pip install -e ." in capsys.readouterr().err
    assert entry == []


@pytest.mark.parametrize("argv", [[], ["nope"], ["mcp"], ["update"]])
def test_missing_or_unknown_command_exits_with_usage(entry, argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    assert entry == []


def test_top_level_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out


def test_cli_help_does_not_start_the_cli(entry, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["cli", "--help"])
    assert exc.value.code == 0
    assert "run.py" in capsys.readouterr().out
    assert entry == []


def test_every_command_names_an_existing_entry_script():
    for command in cli.COMMANDS.values():
        assert (ROOT / command.script).is_file()


@pytest.mark.parametrize("module_name", ["run", "run_web", "run_background_agent"])
def test_old_entry_points_still_import_and_expose_main(module_name, monkeypatch):
    # Reason: run_background_agent.py sets environment variables when imported; they must
    # not leak into the rest of the suite.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    module = importlib.import_module(module_name)
    assert inspect.iscoroutinefunction(module.main)


def test_run_web_main_still_takes_argv_and_run_keeps_self_check():
    run = importlib.import_module("run")
    run_web = importlib.import_module("run_web")
    assert "argv" in inspect.signature(run_web.main).parameters
    assert inspect.iscoroutinefunction(run.run_test_mode)


def test_setup_py_registers_the_wits_console_script():
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    assert '"wits=core.cli:main"' in setup_text
