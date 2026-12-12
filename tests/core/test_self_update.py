"""Tests for core/self_update.py. No git or pip runs: subprocess.run is replaced."""

import subprocess
import sys

import pytest

from core import cli, self_update
from core.config import WitsV3Config

OLD, NEW = "a" * 40, "b" * 40


class FakeRepo:
    """Answers the git and pip commands self_update runs, and records them."""

    def __init__(self, **state):
        self.state = {
            "branch": "main",
            "head": OLD,
            "fetched": NEW,
            "fast_forward": True,
            "changed": ["core/x.py"],
            "edited": [],
            "untracked": [],
            "fetch_ok": True,
            "pip_ok": True,
        }
        self.state.update(state)
        self.commands: list[list[str]] = []

    def run(self, cmd, **_kwargs):
        self.commands.append(list(cmd))
        s = self.state
        code, out = 0, ""
        if cmd[0] == sys.executable:
            code = 0 if s["pip_ok"] else 1
        else:
            args = cmd[3:]  # after: git -c core.quotepath=off
            if args[:2] == ["rev-parse", "--abbrev-ref"]:
                out = s["branch"]
            elif args == ["rev-parse", "HEAD"]:
                out = s["head"]
            elif args == ["rev-parse", "FETCH_HEAD"]:
                out = s["fetched"]
            elif args[0] == "fetch":
                code = 0 if s["fetch_ok"] else 1
            elif args[0] == "merge-base":
                code = 0 if s["fast_forward"] else 1
            elif args == ["diff", "--name-only", "HEAD"]:
                out = "\n".join(s["edited"])
            elif args[:2] == ["diff", "--name-only"]:
                out = "\n".join(s["changed"])
            elif args[0] == "ls-files":
                out = "\n".join(s["untracked"])
            elif args[0] == "merge":
                s["head"] = args[-1]
            elif args[0] == "reset":
                s["head"] = args[-1]
        return subprocess.CompletedProcess(cmd, code, stdout=out + "\n", stderr="")

    def ran(self, *words):
        return [c for c in self.commands if all(w in c for w in words)]


@pytest.fixture(autouse=True)
def no_real_commands(monkeypatch):
    """A test that forgets the fake repo fails instead of running git or pip."""

    def refuse(cmd, **_kwargs):
        raise AssertionError(f"real command in a test: {cmd}")

    monkeypatch.setattr(self_update.subprocess, "run", refuse)


@pytest.fixture
def repo(monkeypatch):
    def make(**state):
        fake = FakeRepo(**state)
        monkeypatch.setattr(self_update.subprocess, "run", fake.run)
        return fake

    return make


def test_off_by_default():
    assert WitsV3Config().self_update.enabled is False


def test_ready_plan_changes_nothing(repo):
    fake = repo()
    plan = self_update.check()
    assert plan.state == "ready" and plan.old == OLD and plan.new == NEW and plan.tree_clean
    assert fake.ran("fetch", "origin", "main")
    assert not fake.ran("merge") and not fake.ran("reset") and not fake.ran("pip")


def test_refuses_when_not_on_main(repo):
    fake = repo(branch="claude/work")
    plan = self_update.check()
    assert plan.state == "refused" and "not main" in plan.message
    assert not fake.ran("fetch")


def test_refuses_when_fetch_fails(repo):
    fake = repo(fetch_ok=False)
    plan = self_update.check()
    assert plan.state == "refused" and "fetch" in plan.message
    assert not fake.ran("merge")


def test_refuses_non_fast_forward(repo):
    fake = repo(fast_forward=False)
    plan = self_update.check()
    assert plan.state == "refused" and "fast-forward" in plan.message
    assert self_update.apply(plan).ok is False
    assert not fake.ran("merge")


def test_up_to_date_is_not_an_update(repo):
    assert repo(fetched=OLD) and self_update.check().state == "current"


@pytest.mark.parametrize("where", ["edited", "untracked"])
def test_refuses_local_changes_in_files_the_update_touches(repo, where):
    repo(**{where: ["core/x.py"]})
    plan = self_update.check()
    assert plan.state == "refused" and "core/x.py" in plan.message


def test_unrelated_edit_is_allowed_by_hand_but_not_on_schedule(repo):
    repo(edited=["notes.md"])
    by_hand = self_update.check()
    assert by_hand.state == "ready" and by_hand.tree_clean is False
    assert self_update.check(require_clean=True).state == "refused"


def test_apply_fast_forwards_to_the_exact_commit_without_pip(repo):
    fake = repo()
    result = self_update.apply(self_update.check())
    assert result.ok and result.merged and not result.pip_ran
    assert fake.ran("merge", "--ff-only", NEW)
    assert not fake.ran("pip")
    assert not [c for c in fake.commands if "--force" in c or "-f" in c or "reset" in c]


def test_requirements_change_runs_pip_with_this_interpreter(repo):
    fake = repo(changed=["core/x.py", "requirements.txt"])
    result = self_update.apply(self_update.check())
    assert result.ok and result.pip_ran
    assert fake.ran("pip") == [[sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]]


def test_failed_pip_is_reported(repo):
    repo(changed=["requirements.txt"], pip_ok=False)
    result = self_update.apply(self_update.check())
    assert result.ok is False and result.merged and "pip install failed" in result.message


def test_rollback_resets_to_the_recorded_commit_only(repo):
    fake = repo(head=NEW)
    record = {"previous": OLD, "updated_to": NEW, "tree_clean": True}
    assert self_update.rollback(record) == (True, f"back on {OLD[:7]}")
    assert fake.ran("reset") == [["git", "-c", "core.quotepath=off", "reset", "--hard", OLD]]


@pytest.mark.parametrize(
    "record, state",
    [
        ({"previous": OLD, "updated_to": NEW, "tree_clean": False}, {"head": NEW}),
        ({"previous": "main", "updated_to": NEW, "tree_clean": True}, {"head": NEW}),
        ({"previous": OLD, "updated_to": NEW, "tree_clean": True}, {"head": "c" * 40}),
        ({"previous": OLD, "updated_to": NEW, "tree_clean": True}, {"head": NEW, "branch": "x"}),
        (
            {"previous": OLD, "updated_to": NEW, "tree_clean": True},
            {"head": NEW, "edited": ["core/x.py"]},
        ),
    ],
)
def test_rollback_refusals_never_reset(repo, record, state):
    fake = repo(**state)
    assert self_update.rollback(record)[0] is False
    assert not fake.ran("reset")


def test_pending_record_round_trip(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(self_update, "pending_path", lambda: tmp_path / "var" / "u.json")
    repo(changed=["requirements.txt"])
    self_update.write_pending(self_update.check())
    record = self_update.read_pending()
    assert record["previous"] == OLD and record["updated_to"] == NEW
    assert record["tree_clean"] is True and record["requirements_changed"] is True
    self_update.clear_pending()
    assert self_update.read_pending() is None


def test_wits_update_check_only_reports(repo, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_enter_script", lambda command, args: None)
    fake = repo()
    assert cli.main(["update", "--check"]) == 0
    assert "update waiting" in capsys.readouterr().out
    assert not fake.ran("merge")


def test_wits_update_refusal_exits_1(repo, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_enter_script", lambda command, args: None)
    repo(branch="dev")
    assert cli.main(["update"]) == 1
    assert "refused" in capsys.readouterr().out


def test_wits_update_applies_and_reports_restart_line(repo, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_enter_script", lambda command, args: None)
    monkeypatch.setattr(self_update, "ask_running_app_to_restart", lambda: "RESTART LINE")
    fake = repo()
    assert cli.main(["update"]) == 0
    assert fake.ran("merge", "--ff-only", NEW)
    assert "RESTART LINE" in capsys.readouterr().out


def test_restart_request_never_prints_the_token(monkeypatch):
    import httpx

    sent = {}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, json=json)
        return httpx.Response(200)

    class Web:
        port, auto_reload = 8000, False

    class Config:
        web_ui = Web()

    monkeypatch.setattr("core.config.load_config", lambda: Config())
    monkeypatch.setattr(self_update, "_port_open", lambda port: True)
    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setenv("WITSV3_WEB_TOKEN", "s3cret-token")
    line = self_update.ask_running_app_to_restart()
    assert "s3cret-token" not in line and "restart" in line
    assert sent["url"] == "http://127.0.0.1:8000/api/owner/restart"
    assert sent["headers"] == {"Authorization": "Bearer s3cret-token"}
    assert sent["json"] == {"confirm": "RESTART"}

    monkeypatch.delenv("WITSV3_WEB_TOKEN")
    sent.clear()
    assert "restart it yourself" in self_update.ask_running_app_to_restart() and not sent
    Web.auto_reload = True
    assert "auto-reload" in self_update.ask_running_app_to_restart() and not sent
