"""Integration contracts with tiny substitutes. Live execution has a separate evaluator."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from torch import nn

from neural_vm.graft import GraftedLinux, Session, parse_call
from neural_vm.graft_workspace import WorkspaceResult


def graft(*outputs):
    model = GraftedLinux.__new__(GraftedLinux)
    nn.Module.__init__(model)
    model.engine = Mock()
    model.engine.open.return_value = Mock(_engine=model.engine)
    histories = []
    replies = iter(outputs)

    def decode(messages):
        histories.append(messages.copy())
        return next(replies)

    model.language = SimpleNamespace(generate=decode)
    return model, histories


def observation(text, status="console"):
    return WorkspaceResult(b"raw console", text, status, 321, 0.1, 23)


@pytest.mark.parametrize("routed", [False, True])
def test_qwen_has_room_to_verify_an_edit_by_default(routed):
    read = "linux\ncat /tmp/notes"
    model, _ = graft(read, "linux\necho a b > /tmp/notes", read, "Saved.")
    if routed:
        model.language.workspace = SimpleNamespace(use_qwen=True)
    else:
        model.language.use_qwen = True
    model.engine.execute.side_effect = [observation("a\nb"), observation(""), observation("a b")]
    turn = model.turn(model.open(), "Join the lines.")
    assert turn.answer == "Saved." and len(turn.calls) == 3


@pytest.mark.parametrize("line", ["", " ", "\n", "pwd\n", "pwd\rls", "a\0b", "é" * 81])
def test_command_is_one_printable_line_with_a_byte_limit(line):
    with pytest.raises(ValueError, match="malformed"):
        parse_call("linux\n" + line)
    assert parse_call("linux\n" + "é" * 80) == "é" * 80
    assert parse_call(" ls") is None


def test_generated_line_passes_unchanged_and_real_observation_conditions_the_next_decode():
    first = "linux\n  whoami  "
    second = "linux\ncat x"
    model, histories = graft(first, second, "answer", "done")
    model.engine.execute.side_effect = [observation("someone"), observation("bytes\nobserved")]
    session = model.open()
    seen = []
    result = model.turn(session, "question", observe=seen.append, max_steps=1234)
    assert result.answer == "answer"
    assert seen == ["  whoami  ", "cat x"]
    assert seen == [item.command for item in result.calls]
    assert model.engine.execute.call_args_list == [
        call(session.workspace, line, max_steps=1234) for line in seen
    ]
    assert histories[0] == [("user", "question")]
    assert histories[1] == [*histories[0], ("assistant", first), ("tool", "someone")]
    assert histories[2] == [*histories[1], ("assistant", second), ("tool", "bytes\nobserved")]
    assert not model.turn(session, "linux\npwd").calls
    assert histories[3] == [*histories[2], ("assistant", "answer"), ("user", "linux\npwd")]
    assert model.open("saved.pt").chat == []


def test_limits_foreign_workspace_and_malformed_commands_never_invoke():
    model, histories = graft("linux\nls", "linux\nls\npwd", " ")
    session = model.open()
    with pytest.raises(ValueError, match="different"):
        model.turn(Session(SimpleNamespace(_engine=object())), "hi")
    with pytest.raises(ValueError, match="empty"):
        model.turn(session, " ")
    with pytest.raises(ValueError, match="limit"):
        model.turn(session, "hi", max_calls=True)
    assert not histories
    with pytest.raises(RuntimeError, match="limit"):
        model.turn(session, "hi", max_calls=0)
    with pytest.raises(ValueError, match="malformed"):
        model.turn(session, "hi")
    with pytest.raises(ValueError, match="empty"):
        model.turn(session, "hi")
    with pytest.raises(ValueError, match="frame"):
        model.invoke(session, "pwd")
    assert session.chat == []
    model.engine.execute.assert_not_called()


def test_interrupted_output_never_becomes_a_tool_message():
    model, histories = graft("linux\npwd")
    session = model.open()
    model.engine.execute.return_value = observation("partial", "step_limit")
    with pytest.raises(RuntimeError, match="step_limit"):
        model.turn(session, "where?")
    assert len(histories) == 1
    assert not session.chat


def test_failed_answer_after_mutation_discards_guest():
    model, _ = graft("linux\necho x > f", "")
    session = model.open()
    model.engine.execute.return_value = observation("")
    with pytest.raises(ValueError, match="empty"):
        model.turn(session, "write")
    assert not session.chat
    session.workspace.discard.assert_called_once_with()
