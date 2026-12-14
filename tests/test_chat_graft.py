"""Exercise the chat CLI and real turn loop with a scripted decoder and guest."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from torch import nn

from neural_vm import graft_bundle as bundle
from neural_vm import graft_python_pins as micro
from neural_vm.graft import GraftedLinux, Session
from neural_vm.graft_workspace import WorkspaceResult


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    script = importlib.import_module("chat_graft")
    engine = Mock()
    session = Session(Mock(_engine=engine))
    language = SimpleNamespace(use_qwen=True, generate=Mock())
    model = GraftedLinux.__new__(GraftedLinux)
    nn.Module.__init__(model)
    model.engine = engine
    model.language = language
    model.open = Mock(return_value=session)
    monkeypatch.setattr(GraftedLinux, "load", Mock(return_value=model))
    monkeypatch.setattr(script.torch, "set_num_threads", Mock())

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["chat_graft.py", *args])
        return script.main()

    return SimpleNamespace(run=run, model=model, session=session)


def reply(text):
    return WorkspaceResult(b"raw console", text, "console", 1234, 0.5, 1)


@pytest.mark.parametrize("trace", [False, True])
def test_answers_are_separate_from_optional_ordered_guest_trace(chat, tmp_path, capsys, trace):
    path = tmp_path / "session.pt"
    chat.model.language.generate.side_effect = [
        "linux\ncat /tmp/list",
        "linux\ncat /tmp/fallback",
        "Two items.",
    ]
    chat.model.engine.execute.side_effect = [reply("missing"), reply("milk\nbread")]
    args = ["--trace"] if trace else []
    assert chat.run("--ask", "How many?", "--session", str(path), *args) == 0
    out, err = capsys.readouterr()
    assert out == "Two items.\n"
    lines = err.splitlines()
    assert lines[0].startswith("Workspace ready")
    assert lines[1:] == (
        [
            "  Linux $ cat /tmp/list",
            "  returned 'missing' in 0.5s (1,234 transitions)",
            "  Linux $ cat /tmp/fallback",
            "  returned 'milk\\nbread' in 0.5s (1,234 transitions)",
        ]
        if trace
        else []
    )
    chat.model.open.assert_called_once_with(None)
    chat.session.workspace.save.assert_called_once_with(path)


def test_no_guest_budget_prints_direct_answers_but_never_runs_or_traces_calls(chat, capsys):
    chat.model.language.generate.side_effect = ["Hello!", "linux\npwd"]
    assert chat.run("--max-calls", "0", "--trace", "--ask", "Hi", "--ask", "Where?") == 1
    out, err = capsys.readouterr()
    assert out == "Hello!\n"
    assert "turn limit" in err and "pwd" not in err
    chat.model.engine.execute.assert_not_called()
    chat.session.workspace.discard.assert_not_called()


@pytest.mark.parametrize(
    "vm, expected",
    [(None, 30_000_000), (bundle.VM, 30_000_000), (micro.VM, 100_000_000)],
)
def test_default_step_budget_follows_the_kernel_for_chat_and_forced_calls(chat, vm, expected):
    if vm is not None:
        chat.model._vm = vm
    chat.model.language.generate.side_effect = ["linux\npwd", "/tmp"]
    chat.model.engine.execute.return_value = reply("/tmp")
    assert chat.run("--ask", "Where?") == 0
    execute = chat.model.engine.execute
    execute.assert_called_once_with(chat.session.workspace, "pwd", max_steps=expected)
    chat.model.invoke(chat.session, "linux\nls")
    execute.assert_called_with(chat.session.workspace, "ls", max_steps=expected)
    chat.model.invoke(chat.session, "linux\nls", max_steps=1234)
    execute.assert_called_with(chat.session.workspace, "ls", max_steps=1234)


@pytest.mark.parametrize("vm", [bundle.VM, micro.VM])
def test_guest_budget_and_clean_shell_override(chat, tmp_path, vm):
    ready = tmp_path / "ready.pt"
    chat.model._vm = vm
    chat.model.language.generate.side_effect = ["linux\npython -c 'print(42)'", "42"]
    chat.model.engine.execute.return_value = reply("42")
    assert chat.run("--ready", str(ready), "--max-steps", "80000000", "--ask", "Compute.") == 0
    assert GraftedLinux.load.call_args.args[1] == ready
    chat.model.engine.execute.assert_called_once_with(
        chat.session.workspace, "python -c 'print(42)'", max_steps=80_000_000
    )


@pytest.mark.parametrize(
    "args",
    [
        ("--max-steps", "0"),
        ("--session", str(bundle.READY)),
        ("--session", str(micro.READY)),
        ("--session", "clean.pt", "--ready", "clean.pt"),
    ],
)
def test_rejects_bad_step_limit_or_snapshot_overwrite(chat, args):
    with pytest.raises(SystemExit) as exc:
        chat.run(*args)
    assert exc.value.code == 2
    GraftedLinux.load.assert_not_called()


def test_context_overflow_after_a_write_preserves_last_saved_turn(chat, tmp_path, capsys):
    path = tmp_path / "session.pt"
    path.write_bytes(b"existing")
    chat.session.workspace.save.side_effect = lambda dest: dest.write_text(
        chat.model.engine.execute.call_args.args[1]
    )
    chat.model.language.generate.side_effect = [
        "linux\npwd",
        "/tmp",
        "linux\necho more >> data",
        ValueError("insufficient remaining context"),
    ]
    chat.model.engine.execute.side_effect = [reply("/tmp"), reply("")]
    assert chat.run("--session", str(path), "--ask", "Where?", "--ask", "Append.") == 1
    out, err = capsys.readouterr()
    assert out == "/tmp\n" and "insufficient remaining context" in err
    assert "echo more" not in err
    chat.model.open.assert_called_once_with(path)
    chat.session.workspace.save.assert_called_once_with(path)
    chat.session.workspace.discard.assert_called_once_with()
    assert path.read_text() == "pwd"
    assert chat.session.chat[-1] == ("assistant", "/tmp")


def test_interactive_prompts_stay_off_stdout(chat, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", Mock(side_effect=["Hi", "/clear", "/quit"]))
    chat.model.language.generate.return_value = "Hello!"
    assert chat.run() == 0
    out, err = capsys.readouterr()
    assert out == "Hello!\n" and "you> " in err
    assert not chat.session.chat


@pytest.mark.parametrize("limit", ["-1", "17"])
def test_invalid_budget_rejected_before_loading(chat, limit):
    with pytest.raises(SystemExit) as exc:
        chat.run("--max-calls", limit)
    assert exc.value.code == 2
    GraftedLinux.load.assert_not_called()
