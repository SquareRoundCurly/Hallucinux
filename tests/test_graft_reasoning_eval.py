"""Fixture isolation, gold-prefix scoring and independent checks without a large model."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft import GraftedLinux, Session
from neural_vm.graft_reasoning_eval import RESERVED, answer_matches, trials
from neural_vm.graft_workspace import PROMPT, WorkspaceResult


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("evaluate_graft_reasoning")


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("dev", "99443d514c9cdefb1d433e6ca349956c5c1c0634ad52d1c46476e5f995aae891"),
        ("test", "e2013b8ba1d1917cfcc66978152d8822cf8efa9861a1fd2fc72ac4186c6ef9a9"),
    ],
)
def test_frozen_trials_have_matched_counterfactuals(suite, split, expected):
    cases = trials(split)
    assert suite.cases_digest(cases) == expected
    for case in cases:
        assert any(path in case.turns[0].prompt for path in RESERVED)
    unchanged, changed = (case.transcript() for case in cases[-2:])
    assert unchanged[:-2] == changed[:-2]
    assert unchanged[-2][0] == changed[-2][0] == "tool"
    assert unchanged[-2] != changed[-2] and unchanged[-1] != changed[-1]
    assert all(
        value == reply.split()[-2]
        for (_, reply), (_, value) in [c[-2:] for c in (unchanged, changed)]
    )


def test_actual_contents_and_disjoint_paths(suite, tmp_path):
    dev, test = trials("dev"), trials("test")
    assert {t.checks[0][0] for t in dev}.isdisjoint(t.checks[0][0] for t in test)
    text = dev[0].turns[0]
    assert answer_matches(text, text.answer)
    assert not answer_matches(text, text.answer.splitlines()[0])
    assert not answer_matches(text, text.answer.replace("\n", " "))
    assert answer_matches(dev[1].turns[1], "Budapest!")
    assert answer_matches(dev[1].turns[1], "Hungary's capital is Budapest.")
    assert not answer_matches(dev[1].turns[1], "France's capital is Budapest.")
    assert not answer_matches(dev[1].turns[1], "Paris!")
    assert answer_matches(dev[0].turns[1], "There are four items.")
    assert answer_matches(dev[1].turns[0], "The second item is pen.")
    assert not answer_matches(dev[1].turns[0], "The third item is pen.")
    assert not answer_matches(dev[1].turns[0], "chalk pen tape glue")
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps({"chat": [["user", "Read /tmp/safe."]]}))
    assert suite.audit_training(path)["rows"] == 1
    path.write_text(json.dumps({"chat": test[-1].transcript()}))
    with pytest.raises(ValueError, match="held-out path"):
        suite.audit_training(path)


class Answers:
    def __init__(self, cases):
        self.responses = {}
        for case in cases:
            chat = case.transcript()
            for i, (role, text) in enumerate(chat):
                if role == "assistant":
                    self.responses[tuple(chat[:i])] = text

    def generate(self, chat, **kwargs):
        return self.responses[tuple(chat)]

    def base_digest(self):
        return "fixture"


def test_conditional_answers_keep_failed_pairs_and_hide_targets(suite):
    answers = importlib.import_module("evaluate_graft_answers")
    cases = trials("dev")[-2:]
    samples = [dict(chat=c.transcript(), family="challenge", pair="same") for c in cases]
    language = Answers(cases)
    language.responses[tuple(samples[1]["chat"][:-1])] = samples[0]["chat"][-1][1]
    result = answers.evaluate(language, samples)
    assert result["groups"]["all"] == {"n": 2, "exact": 1}
    assert result["pairs"] == 1 and result["both_exact"] == 0
    assert result["failures"][0]["index"] == 1
    with pytest.raises(ValueError, match="incomplete pairs"):
        answers.evaluate(language, samples[:1])


def test_offline_script_scores_stale_answer_on_changed_contents(suite, monkeypatch, tmp_path):
    cases = trials("dev")
    language = Answers(cases)
    prefix = tuple(cases[-1].transcript()[:-1])
    language.responses[prefix] = cases[-2].turns[-1].answer
    monkeypatch.setattr(suite, "load_decoder", lambda *args: language)
    monkeypatch.setattr(suite.torch, "set_num_threads", lambda _: None)
    adapter, output = tmp_path / "adapter.pt", tmp_path / "results.json"
    adapter.write_text("fixture")
    monkeypatch.setattr(sys, "argv", ["run", "--adapter", str(adapter), "--output", str(output)])
    suite.main()
    report = json.loads(output.read_text())
    counts = report["summary"]
    assert report["complete"] and report["config"]["mode"] == "greedy"
    assert counts["passed_turns"] == 11 and counts["passed"] == 3
    assert counts["by_kind"]["correction"] == dict(turns=2, answers=1, passed=1, calls=2)
    assert not counts["paired_correction"] and "autonomous_calls" not in counts
    with pytest.raises(SystemExit):
        suite.main()


class Workspace:
    def __init__(self, engine, path):
        self._engine = engine
        self.contents = path.read_text() if path else None

    def _check(self):
        pass

    def save(self, path):
        path.write_text(self.contents)


class Guest:
    invoke = GraftedLinux.invoke
    turn = GraftedLinux.turn

    def __init__(self, case):
        self.engine = SimpleNamespace(execute=self.execute)
        self.language = Answers([case])
        self.sessions = []
        self.stale = False

    def open(self, path=None):
        session = Session(Workspace(self.engine, path))
        if path and self.stale:
            session.workspace.contents = "stale"
        self.sessions.append(session)
        return session

    def execute(self, workspace, command, **kwargs):
        # A tiny test double for the three exact command formats in the trials.
        if command.startswith("cat "):
            text = workspace.contents
        else:
            payload, operator, _ = command.removeprefix("echo ").rsplit(" ", 2)
            workspace.contents = (
                workspace.contents + "\n" + payload if operator == ">>" else payload
            )
            text = ""
        body = (text.replace("\n", "\r\n") + "\r\n").encode() if text else b""
        raw = command.encode() + b"\r\n" + body + PROMPT
        return WorkspaceResult(raw, text, "console", 61, 0.3, 10)


@pytest.mark.parametrize("split", ["dev", "test"])
def test_live_separates_setup_hidden_edits_and_blind_reads(suite, split):
    rows = []
    for case in trials(split):
        guest = Guest(case)
        row = dict(name=case.name, turns=[])
        suite.live(guest, case, row, lambda: None, max_calls=4)
        original, restored = guest.sessions
        assert original.chat == case.transcript() and restored.chat == []
        assert row["passed"] and row["blind"][0]["passed"]
        rows.append(row)
    counts = suite.totals(rows, "live")
    assert counts["paired_correction"] and counts["passed_turns"] == 12
    assert counts["forced_setup_calls"] == 8 and counts["autonomous_calls"] == 15
    assert counts["passed_blind_checks"] == 4 and counts["failed_fixtures"] == 0


def test_correct_edit_needs_independent_snapshot_result(suite):
    case = trials("dev")[1]
    guest = Guest(case)
    guest.stale = True
    row = dict(name=case.name, turns=[])
    suite.live(guest, case, row, lambda: None, max_calls=4)
    assert row["autonomous_passed"] and not row["blind_passed"] and not row["passed"]


def test_no_op_claim_without_a_read_is_a_false_confirmation(suite):
    case = trials("dev")[0]
    guest = Guest(case)
    guest.language.responses[tuple(case.transcript()[:-3])] = "Already on one line."
    row = dict(name=case.name, turns=[])
    suite.live(guest, case, row, lambda: None, max_calls=4)
    assert not row["passed"] and row["turns"][-1]["false_confirmation"]


def test_premature_success_fails_even_with_correct_final_contents(suite):
    case = trials("dev")[1]
    guest = Guest(case)
    history = case.transcript()
    # Omit the assistant's verification read and its tool reply. The actual
    # guest file can be correct even though the model never checked the edit.
    before = len(history) - len(list(case.turns[-1].messages())) - 3
    assert history[before] == ("assistant", "linux\ncat /tmp/harbor")
    del history[before : before + 2]
    for i, (role, text) in enumerate(history):
        if role == "assistant":
            guest.language.responses[tuple(history[:i])] = text
    row = dict(name=case.name, turns=[])
    suite.live(guest, case, row, lambda: None, max_calls=4)
    assert row["blind_passed"] and not row["passed"]
    assert row["turns"][2]["false_confirmation"] and not row["turns"][2]["calls_passed"]
