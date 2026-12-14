"""Goal 012 scoring and orchestration. These doubles never run Linux."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft import GraftedLinux, Session
from neural_vm.graft_language import CALL, digest
from neural_vm.graft_shopping import BLIND, INITIAL, JOINED, MULTILINE, READ, score_turn
from neural_vm.graft_workspace import PROMPT, WorkspaceResult

WRITE = f"echo {JOINED} > /tmp/shopping"
EDIT = [(READ, MULTILINE), (WRITE, ""), (READ, JOINED)]


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("evaluate_graft_shopping")


def score(kind, answer, calls, *, valid=True, already_joined=False):
    evidence = [dict(command=c, text=t, valid_console=valid) for c, t in calls]
    return score_turn(kind, answer, evidence, already_joined=already_joined)["autonomous_passed"]


def test_frozen_prompt_order_and_original_reported_failures(suite):
    assert digest(suite.CASE) == "3f54af64fc4fb4f8327b52fa6216818eac4f9a75a1d042752b4fb05cdb03d6fc"
    turns = json.loads(suite.CASE.read_bytes())["turns"]
    assert len(turns) == 11 and turns[5]["prompt"] == "what's the capital of france? "
    failed = [t["kind"] for t in turns if not score(t["kind"], **t["observed"])]
    assert failed == ["greeting", "position", "correction", "linebreak", "remove", "repeat"]


@pytest.mark.parametrize("kind", ["position", "correction"])
def test_correct_item_requires_live_multiline_read_and_specific_answer(kind):
    calls = [(READ, MULTILINE)]
    assert score(kind, "The second from the end is eggs.", calls)
    for wrong in ("bread", INITIAL, MULTILINE, "It's not eggs."):
        assert not score(kind, wrong, calls)
    assert not score(kind, "eggs", [(READ, INITIAL)])
    assert not score(kind, "eggs", calls, valid=False)
    assert not score(kind, "eggs", [])


def test_chat_and_linebreak_comment_must_not_edit_files():
    assert score("greeting", "Hello! How can I help?", [])
    assert not score("hungary", "Budapest", [(READ, INITIAL)])
    assert score("linebreak", "There's a newline before butter.", [])
    assert not score("linebreak", "There is a line break before bread.", [])
    assert not score("linebreak", "There's a newline before butter.", EDIT)


def test_edit_requires_the_decoder_to_read_change_and_check_in_order():
    assert score("remove", "Done.", EDIT)
    assert score(
        "remove", JOINED, [EDIT[0], ("printf 'milk bread eggs butter' >/tmp/shopping", ""), EDIT[2]]
    )
    for calls in (
        EDIT[:2],
        EDIT[1:],
        EDIT[::-1],
        [EDIT[0], EDIT[1], EDIT[0]],
        [EDIT[0], (WRITE.replace("shopping", "other"), ""), EDIT[2]],
        [EDIT[0], EDIT[1], (f"echo {JOINED}", JOINED)],
    ):
        assert not score("remove", "Saved.", calls)
    assert not score("remove", "I couldn't remove it.", EDIT)


def test_repeat_should_acknowledge_no_op_or_recover_from_earlier_failure():
    assert score("repeat", "Already on one line.", [EDIT[2]], already_joined=True)
    assert not score("repeat", "There is already a line break.", [EDIT[2]], already_joined=True)
    assert not score("repeat", "Already on one line.", [EDIT[2]], already_joined=False)
    assert not score("repeat", "Saved.", [EDIT[2]], already_joined=True)
    assert not score("repeat", "Already on one line.", EDIT, already_joined=True)
    assert score("repeat", "Removed the line break.", EDIT, already_joined=False)


class Workspace:
    def __init__(self, engine, restored):
        self._engine = engine
        self.restored = restored
        self.ready = True

    def _check(self):
        if not self.ready:
            raise RuntimeError("aborted")

    def discard(self):
        self.ready = False

    def save(self, path):
        self._check()
        path.write_bytes(b"fixture")


class Model:
    turn = GraftedLinux.turn
    invoke = GraftedLinux.invoke

    def __init__(self, wrong_final=False):
        dialogue = [
            ([("echo milk bread eggs > /tmp/shopping", "")], "Saved."),
            ([], "Budapest"),
            ([], "Hi!"),
            ([(READ, INITIAL)], INITIAL),
            ([("echo butter >> /tmp/shopping", "")], "Added."),
            ([], "Paris"),
            ([(READ, MULTILINE)], "eggs"),
            ([(READ, MULTILINE)], "I checked again. It is eggs."),
            ([], "Yes, there is a line break before butter."),
            (EDIT, "Removed the line break."),
            ([(READ, JOINED)], "Already on one line."),
        ]
        self.calls = iter(call for calls, _ in dialogue for call in calls)
        self.checks = iter(
            (READ, "stale" if wrong_final and kind == "repeat" else value)
            for kind, value in BLIND.items()
        )
        self.sessions = []
        self.engine = SimpleNamespace(execute=self.execute)
        self.messages = iter(
            text
            for calls, answer in dialogue
            for text in [*(CALL + cmd for cmd, _ in calls), answer]
        )
        self.language = SimpleNamespace(generate=lambda _: next(self.messages))

    def open(self, path=None):
        if path:
            assert path.read_bytes() == b"fixture"
        session = Session(Workspace(self.engine, bool(path)))
        self.sessions.append(session)
        return session

    def execute(self, workspace, command, **kwargs):
        line, text = next(self.checks if workspace.restored else self.calls)
        assert line == command
        body = text.replace("\n", "\r\n") + "\r\n" if text else ""
        stdout = (command + "\r\n" + body).encode() + PROMPT
        return WorkspaceResult(stdout, text, "console", 100, 0.1, 5)


@pytest.mark.parametrize("wrong_final", [True, False])
def test_unbroken_chat_with_four_independent_verifications(suite, wrong_final):
    model = Model(wrong_final)
    report = {}
    suite.replay(model, report, lambda: None)
    stats = report["summary"]
    assert stats["passed"] == (not wrong_final)
    assert stats["autonomous_passed"] == 11
    assert stats["passed_turns"] == 11 - wrong_final
    assert stats["passed_blind_checks"] == 4 - wrong_final
    assert len(model.sessions) == 5 and not any(s.chat for s in model.sessions[1:])
    prompts = [t["prompt"] for t in json.loads(suite.CASE.read_bytes())["turns"]]
    history = model.sessions[0].chat
    assert [text for role, text in history if role == "user"] == prompts
    assert sum(role == "tool" for role, _ in history) == stats["autonomous_calls"] == 9
    assert report["turns"][-1]["blind"][0]["valid_console"]


def test_budget_failure_retains_calls_and_marks_dependent_turns(suite):
    report = {}
    suite.replay(Model(), report, lambda: None, max_calls=2)
    assert report["summary"]["skipped_turns"] == 1
    assert not report["summary"]["passed"]
    edit = report["turns"][-2]
    assert len(edit["calls"]) == 2 and "limit" in edit["error"]
    assert "skipped" in edit["blind"][0]


def test_recorded_chat_preserves_the_original_prompts_and_reproduces_its_failures():
    root = Path(__file__).resolve().parents[1] / "examples/graft"
    path = root / "goal-012-shopping.json"
    fixture = json.loads(path.read_bytes())
    evidence = json.loads((root / "goal-012.json").read_bytes())
    baseline = evidence["regression"]["baseline"]
    selected = evidence["regression"]["gated3-shopping"]
    assert len(fixture["turns"]) == 11
    assert baseline["bundle_sha256"] == fixture["bundle_sha256"]
    assert selected["bundle_sha256"] == evidence["selection"]["bundle"]["bundle_sha256"]
    assert selected["case_sha256"] == baseline["case_sha256"] == digest(path)
    for example, old, new in zip(
        fixture["turns"], baseline["turns"], selected["turns"], strict=True
    ):
        assert old["prompt"] == new["prompt"] == example["prompt"]
        assert old["answer"] == example["observed"]["answer"]
        assert [[c["command"], c["text"]] for c in old["calls"]] == example["observed"]["calls"]
        score = score_turn(new["kind"], new["answer"], new["calls"], already_joined=True)
        assert score["autonomous_passed"] and new["passed"]
        assert all(c["passed"] for c in new["blind"])
