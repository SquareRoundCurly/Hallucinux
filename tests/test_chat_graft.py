"""Exercise the chat CLI and real turn loop with a scripted decoder and guest."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from torch import nn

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
