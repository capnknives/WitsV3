"""The single ``wits`` command (roadmap item 2.3).

``wits web``, ``wits cli``, ``wits test`` and ``wits background`` start the same code as
``run_web.py``, ``run.py``, ``run.py --test`` and ``run_background_agent.py``. Nothing is
copied here: each subcommand calls the entry script's own ``main``. The scripts stay, and
the PC's ``.bat`` and ``.ps1`` files keep calling them.

``wits update`` (item 2.11) is the one subcommand with no script of its own: it runs
``core/self_update.py``. A new subcommand is one more entry in ``COMMANDS``.

Run as ``wits ...`` after ``pip install -e .``, or as ``python -m core.cli ...`` from the
project folder.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

Runner = Callable[[list[str]], Awaitable[int | None]]


async def _run_web(args: list[str]) -> int | None:
    return await importlib.import_module("run_web").main(args)


async def _run_cli(_args: list[str]) -> int | None:
    # Reason: run.py has no parser. It reads --test and --restart from sys.argv, which
    # _enter_script has already set, so the flags reach it unchanged.
    return await importlib.import_module("run").main()


async def _run_test(_args: list[str]) -> int | None:
    # Reason: run.py decides test mode once, at import. Calling the self-check directly
    # does not depend on when run.py was first imported.
    return await importlib.import_module("run").run_test_mode()


async def _run_background(_args: list[str]) -> int | None:
    return await importlib.import_module("run_background_agent").main()


async def _run_update(args: list[str]) -> int | None:
    return await importlib.import_module("core.self_update").run_update_command(args)


@dataclass(frozen=True)
class Command:
    """One ``wits`` subcommand.

    Attributes:
        script: The entry script at the project root that this subcommand stands for.
        help: One line for ``wits --help``.
        runner: Calls the script's own entry function with the passed-through arguments.
        extra_args: Arguments put in front of the user's, as the script would see them.
        own_help: True when the script has its own parser, so ``--help`` goes to it.
    """

    script: str
    help: str
    runner: Runner
    extra_args: tuple[str, ...] = ()
    own_help: bool = False


COMMANDS: dict[str, Command] = {
    "web": Command(
        "run_web.py",
        "start the web UI (same as: python run_web.py)",
        _run_web,
        own_help=True,
    ),
    "cli": Command("run.py", "start the terminal chat (same as: python run.py)", _run_cli),
    "test": Command(
        "run.py",
        "run the non-interactive self-check (same as: python run.py --test)",
        _run_test,
        extra_args=("--test",),
    ),
    "background": Command(
        "run_background_agent.py",
        "start the background agent (same as: python run_background_agent.py)",
        _run_background,
    ),
    "update": Command(
        "core/self_update.py",
        "fast-forward this folder to origin/main (--check only reports)",
        _run_update,
        own_help=True,
    ),
}


def build_parser() -> argparse.ArgumentParser:
    """The top-level parser: one subcommand, everything after it is passed through."""
    parser = argparse.ArgumentParser(
        prog="wits",
        description="Start WitsV3. Options after the subcommand go to it unchanged.",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", metavar="command", required=True)
    for name, command in COMMANDS.items():
        subparsers.add_parser(
            name,
            help=command.help,
            description=command.help,
            # Reason: a script with its own parser must get --help itself, or its options
            # (run_web.py --front-door) would never be listed.
            add_help=not command.own_help,
            allow_abbrev=False,
        )
    return parser


def _enter_script(command: Command, args: list[str]) -> None:
    """Make the process look as if the entry script had been started directly.

    Reason: the restart paths (run_web._restart_process, web/owner_controls.relaunch,
    run.WitsV3System._restart_system) start ``sys.executable sys.argv[0] ...`` again.
    ``wits`` is an .exe launcher on Windows, which Python cannot run as a script, so
    sys.argv[0] has to be the real entry script. A restart then takes the same path as
    before this command existed.

    The working directory moves to the project folder for the same reason the .bat
    launcher does it: config.yaml and var/ are found relative to it.
    """
    os.chdir(PROJECT_ROOT)
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    sys.argv = [str(PROJECT_ROOT / command.script), *command.extra_args, *args]


def main(argv: list[str] | None = None) -> int:
    """Parse ``wits <command> [options]`` and run that entry point.

    Args:
        argv: Arguments without the program name; ``sys.argv[1:]`` when None.

    Returns:
        The exit code of the entry point that ran.
    """
    namespace, passthrough = build_parser().parse_known_args(argv)
    command = COMMANDS[namespace.command]

    if not (PROJECT_ROOT / command.script).is_file():
        print(
            f"wits: {command.script} was not found in {PROJECT_ROOT}.\n"
            "Install from the WitsV3 folder with:  pip install -e .",
            file=sys.stderr,
        )
        return 2

    _enter_script(command, passthrough)
    try:
        code = asyncio.run(command.runner(passthrough))
    except KeyboardInterrupt:
        print("\nGoodbye!")
        return 0
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
