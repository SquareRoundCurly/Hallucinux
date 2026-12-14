"""Long-dialogue evaluator checks on tiny doubles with no guest or pretrained model."""

import importlib.util
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
import torch

from neural_vm.graft import GraftedLinux, Session
from neural_vm.graft_language import CALL, END, ChatCodec
from neural_vm.graft_scenarios import NAMES, scenarios
from neural_vm.graft_workspace import PROMPT, WorkspaceResult

SPEC = importlib.util.spec_from_file_location(
    "evaluate_graft_scenarios",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_graft_scenarios.py",
)
suite = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(suite)


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        ("dev", "88163134ffba4a2e26be5467d62b4214f9529cbd0ac956c73cd1441b26f99f97"),
        ("test", "7f012ecc824233de17b871e916d7ed30d7c3fb4afa8c053abd9970bc5141f381"),
        ("transfer", "2f43dce9606012cf74ef6497cf22a96991e522cf03a8de89695126ffae761a50"),
    ],
)
def test_frozen_default_case_digest(split, expected):
    assert suite.cases_digest(scenarios(split)) == expected


def test_separate_keys_and_both_post_copy_targets():
    assert not set(NAMES["dev"]) & set(NAMES["test"])
    seen = set()
    for split in NAMES:
        cases = tuple(scenarios(split))
        assert tuple(scenarios(split)) == cases
        assert tuple(scenarios(split, 999)) != cases
        assert len(cases) == len({case.name for case in cases}) == 10
        assert sum(len(c.turns) for c in cases) == 85
        assert sum(len(t.calls) for c in cases for t in c.turns) == 84
        assert sum(len(c.checks) for c in cases) == 22
        for i, case in enumerate(cases):
            assert case.index == i and 8 <= len(case.turns) <= 15
            assert sum(t.kind == "ticket" and not t.calls for t in case.turns) == 1
            assert all(
                cmd.startswith(("cat /tmp/", "ls -1 --color=never ")) for cmd, _ in case.checks
            )
            chat = case.transcript()
            for j, (role, _) in enumerate(chat):
                if role == "assistant":
                    assert tuple(chat[:j]) not in seen
                    seen.add(tuple(chat[:j]))
            for t in case.turns:
                for command, _ in t.calls:
                    assert suite._writes(command) is not None
                    assert suite._wrong_file(t, command) is False
                    paths = re.findall(r"/tmp/([a-z]+)", command)
                    assert set(paths) <= set(NAMES[split])
            if i < 4:
                copy = next(t for t in case.turns if t.kind == "copy_number")
                src = copy.calls[0][0].split()[-1]
                dst = copy.calls[1][0].split()[-1]
                edit = next(t for t in case.turns if t.kind == "post_copy_edit")
                assert edit.calls[0][0].split()[-1] == (dst if i % 2 else src)
                assert {x for x, _ in case.checks} == {"cat " + src, "cat " + dst}
                assert len({x for _, x in case.checks}) == 2
    shopping = tuple(scenarios("dev"))[4]
    assert shopping.turns[0].calls == (("echo milk bread eggs > /tmp/shopping", ""),)
    assert shopping.turns[2].calls == (("echo butter >> /tmp/shopping", ""),)
    assert shopping.turns[3].answer == "milk bread eggs\nbutter"
    assert shopping.checks[0] == ("cat /tmp/shopping", shopping.turns[3].answer)


def test_audit_catches_prefixes_and_reserved_paths(tmp_path):
    path = tmp_path / "train.jsonl"
    cases = tuple(scenarios("dev"))
    path.write_text(json.dumps({"chat": [["user", "hello"], ["assistant", "hi"]]}))
    assert suite.audit_training(path, cases)["rows"] == 1
    path.write_text(json.dumps({"chat": [["user", "Read /tmp/" + NAMES["test"][0]]]}))
    with pytest.raises(ValueError, match="held-out path"):
        suite.audit_training(path, cases)
    nested = "Read /tmp/dir/" + NAMES["transfer"][-1]
    path.write_text(json.dumps({"chat": [["user", nested]]}))
    with pytest.raises(ValueError, match="held-out path"):
        suite.audit_training(path, cases)
    path.write_text(json.dumps({"chat": cases[4].transcript()}))
    with pytest.raises(ValueError, match="prefix"):
        suite.audit_training(path, cases)


class Teacher:
    def __init__(self):
        vocab = {}
        self.codec = ChatCodec.__new__(ChatCodec)
        self.codec.special = {1, END}
        self.codec.prefix = {
            r: [1, i] for i, r in enumerate(("user", "system", "assistant", "tool"), 3)
        }
        self.codec.newline = [10]

        def encode(s, **kwargs):
            return SimpleNamespace(ids=[vocab.setdefault(w, len(vocab) + 11) for w in s.split()])

        self.codec.bpe = SimpleNamespace(encode=encode)
        self.embedding = torch.zeros(1)

    def __call__(self, ids, positions):
        batch, index = positions
        targets = ids[batch, index + 1]
        assert int(targets[-1]) == END
        targets[-1] = 0
        return torch.nn.functional.one_hot(targets, 512)


def test_teacher_scores_only_shifted_assistant_tokens_including_ends():
    language = Teacher()
    row = dict(turns=[])
    case = next(scenarios("dev"))
    suite.offline(language, case, row, greedy=False)
    summary = suite.summary([row], "teacher")
    assert summary["messages"] == sum(role == "assistant" for role, _ in case.transcript())
    assert summary["exact_messages"] == summary["messages"] - 1
    assert summary["exact_tokens"] == summary["tokens"] - 1
    assert summary["passed_turns"] == 7 and not row["passed"]
    assert row["turns"][-1]["messages"][-1]["first_mismatch"]["expected_id"] == END
    language.route = True
    with pytest.raises(ValueError, match="routed models"):
        suite.teacher_scores(language, case)


class Responses:
    def __init__(self, cases):
        self.by_prefix = {}
        for case in cases:
            chat = case.transcript()
            for i, (role, text) in enumerate(chat):
                if role == "assistant":
                    self.by_prefix[tuple(chat[:i])] = text

    def generate(self, chat, *, max_tokens):
        assert max_tokens == 48
        if hasattr(self, "decision"):
            self.decision(chat)
        result = self.by_prefix[tuple(chat)]
        if isinstance(result, BaseException):
            raise result
        return result

    def base_digest(self):
        return "example"


def test_greedy_uses_gold_history_after_mistake_and_logs_the_expert():
    case = next(scenarios("dev"))
    language = Responses([case])
    first, second = list(language.by_prefix)[:2]
    language.by_prefix[first] = CALL + "echo 123 > /tmp/wrong"
    language.by_prefix[second] = ValueError("unterminated generation")
    language.decision = lambda _: ("workspace", True)
    row = dict(turns=[])
    suite.offline(language, case, row, greedy=True)
    stats = suite.summary([row], "greedy")
    assert stats["passed_turns"] == 7
    assert stats["predicted_wrong_file_commands"] == 1
    assert stats["exact_messages"] == stats["messages"] - 2
    assert "wrong_file_mutations" not in stats
    assert row["turns"][0]["messages"][0]["routes"] == [
        dict(expert="workspace", current_turn_only=True)
    ]


def console(line, text):
    payload = (text.replace("\n", "\r\n") + "\r\n").encode() if text else b""
    stdout = b"\x1b[6n" + line.encode() + b"\r\n" + payload + PROMPT
    return WorkspaceResult(stdout, text, "console", 2118, 0.1, 4)


class FakeWorkspace:
    def __init__(self, engine, restored):
        self._engine = engine
        self.restored = restored
        self.ready = True

    def _check(self):
        if not self.ready:
            raise RuntimeError("discarded")

    def save(self, path):
        self._check()
        path.write_bytes(b"fixture")

    def discard(self):
        self.ready = False


class Guest:
    turn = GraftedLinux.turn
    invoke = GraftedLinux.invoke

    def __init__(self, case):
        self.engine = SimpleNamespace(execute=self.execute)
        self.commands = iter(pair for step in case.turns for pair in step.calls)
        self.checks = iter(case.checks)
        self.sessions = []
        self.generated = iter(text for role, text in case.transcript() if role == "assistant")
        self.language = SimpleNamespace(generate=self.generate, base_digest=lambda: "base")

    def generate(self, history):
        return next(self.generated)

    def open(self, path=None):
        if path:
            assert path.read_bytes() == b"fixture"
        session = Session(FakeWorkspace(self.engine, bool(path)))
        self.sessions.append(session)
        return session

    def execute(self, workspace, command, **kwargs):
        line, text = next(self.checks if workspace.restored else self.commands)
        assert line == command
        return console(command, text)

    def check_vm(self):
        return "frozen"


@pytest.mark.parametrize("split", NAMES)
def test_live_transcript_and_independent_forced_restores_are_separate(split):
    for case in scenarios(split):
        model = Guest(case)
        row = dict(turns=[])
        suite.live(model, case, row, lambda: None, max_calls=2)
        assert row["passed"] and row["autonomous_passed"] and row["blind_passed"]
        assert model.sessions[0].chat == case.transcript()
        assert len(model.sessions) == 1 + len(case.checks)
        assert all(not s.chat for s in model.sessions[1:])
        assert all(c["stdout_hex"] and c["valid_console"] for c in row["blind"])
        stats = suite.summary([row], "live")
        assert stats["false_confirmations"] == stats["wrong_file_mutations"] == 0
        assert stats["autonomous_calls"] == sum(len(t.calls) for t in case.turns)
        assert stats["passed_blind_checks"] == len(case.checks)


def test_wrong_state_fails_even_after_perfect_generations():
    case = next(scenarios("dev"))
    model = Guest(case)
    model.checks = iter([(case.checks[0][0], "stale"), case.checks[1]])
    row = dict(turns=[])
    suite.live(model, case, row, lambda: None, max_calls=2)
    assert row["autonomous_passed"] and not row["passed"] and not row["blind_passed"]
    assert row["blind"][0]["text"] == "stale"


def test_wrong_file_empty_success_and_unexecuted_claim_fail():
    case = next(scenarios("dev"))
    model = Guest(case)
    bad = "echo 17761 > /tmp/other"
    model.commands = iter([(bad, "")])
    model.generated = iter([CALL + bad, "Saved.", "Saved."])
    session = model.open()
    result = suite.live_turn(model, session, case.turns[0], 2)
    assert result["false_confirmation"] and result["wrong_file_mutations"] == 1
    assert not result["passed"] and result["calls"][0]["command"] == bad
    skipped = suite.live_turn(model, session, case.turns[1], 2)
    assert skipped["false_confirmation"] and not skipped["calls"]
    assert skipped["wrong_file_mutations"] == 0 and not skipped["passed"]


def test_rename_direction_matters_and_unknown_syntax_stays_unclassified():
    case = tuple(scenarios("dev"))[4]
    move = next(t for t in case.turns if t.kind == "rename")
    _, src, dst = move.calls[0][0].split()
    assert suite._wrong_file(move, f"mv {dst} {src}")
    assert suite._wrong_file(move, f"mv {src} {dst} && pwd") is None


def test_blind_call_keeps_failure_bytes_without_leaking_into_next_restore():
    case = next(scenarios("dev"))
    model = Guest(case)
    original = model.engine.execute

    def interrupted(workspace, command, **options):
        result = original(workspace, command, **options)
        if command == case.checks[0][0]:
            return replace(result, status="step_limit", stdout=b"partial")
        return result

    model.engine.execute = interrupted
    row = dict(blind=[])
    suite.verify_files(model, model.open(), case.checks, row, lambda: None)
    failed, recovered = row["blind"]
    assert not failed["passed"] and "step_limit" in failed["error"]
    assert failed["failed_calls"][0]["stdout_hex"] == b"partial".hex()
    assert recovered["passed"] and model.sessions[-1] is not model.sessions[-2]


def test_aborted_generation_keeps_real_command_and_marks_all_dependents():
    case = next(scenarios("dev"))
    model = Guest(case)
    answers = iter([CALL + case.turns[0].calls[0][0], None])

    def generate(history):
        result = next(answers)
        if result is None:
            raise ValueError("unterminated generation")
        return result

    model.language.generate = generate
    row = dict(turns=[])
    suite.live(model, case, row, lambda: None, max_calls=2)
    assert not row["passed"] and row["turns"][0]["calls"][0]["valid_console"]
    stats = suite.summary([row], "live")
    assert stats["autonomous_calls"] == 1 and stats["skipped_turns"] == 7
    assert stats["skipped_blind_checks"] == len(case.checks) and not stats["passed"]


@pytest.mark.parametrize(
    "change",
    [
        dict(stdout=b"neural-linux# "),
        dict(text="forged"),
        dict(steps=0),
        dict(host_calls=0),
        dict(status="step_limit"),
    ],
)
def test_console_requires_fresh_framed_bytes_and_guest_progress(change):
    line = "cat /tmp/left"
    assert not suite._observed(line, replace(console(line, "1234"), **change))["valid_console"]


@pytest.mark.parametrize("split", ["dev", "transfer"])
def test_resume_preserves_completed_shards_and_interruption(monkeypatch, tmp_path, split):
    monkeypatch.setattr(suite.torch, "set_num_threads", lambda _: None)
    adapter = tmp_path / "model.pt"
    adapter.write_bytes(b"synthetic adapter")
    output = tmp_path / "nested" / "report.json"
    cases = tuple(scenarios(split))[4:6]
    language = Responses(cases)
    first_of_second = (("user", cases[1].turns[0].prompt),)
    language.by_prefix[first_of_second] = KeyboardInterrupt()
    monkeypatch.setattr(suite, "load_decoder", lambda *args: language)
    argv = [
        "run",
        "--split",
        split,
        "--adapter",
        str(adapter),
        "--output",
        str(output),
        "--greedy",
        "--start",
        "4",
        "--count",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(KeyboardInterrupt):
        suite.main()
    partial = json.loads(output.read_text())
    assert partial["current"]["index"] == 5 and partial["summary"]["passed"] == 1
    with pytest.raises(SystemExit):
        suite.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    monkeypatch.setattr(suite, "load_decoder", lambda *args: Responses(cases[1:]))
    assert suite.main() == 0
    complete = json.loads(output.read_text())
    assert complete["config"]["split"] == split
    assert complete["complete"] and complete["summary"]["passed"] == 2
    assert [row["index"] for row in complete["scenarios"]] == [4, 5]
    assert complete["interrupted"] == [partial["current"]]
    assert suite.main() == 0
    adapter.write_bytes(b"changed")
    with pytest.raises(SystemExit):
        suite.main()


def test_live_shard_binds_bundle_and_keeps_failed_scores(monkeypatch, tmp_path):
    monkeypatch.setattr(suite.torch, "set_num_threads", lambda _: None)
    bundle = tmp_path / "fake.nvm"
    with ZipFile(bundle, "x") as archive:
        archive.writestr("manifest.json", json.dumps(dict(adapter_sha256="hash")))
    ready = tmp_path / "ready"
    ready.write_bytes(b"ready")
    output = tmp_path / "scores.json"
    case = tuple(scenarios("dev"))[4]
    model = Guest(case)
    model.checks = iter((command, "unexpected") for command, _ in case.checks)
    monkeypatch.setattr(suite.GraftedLinux, "load", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "--live",
            "--bundle",
            str(bundle),
            "--ready",
            str(ready),
            "--output",
            str(output),
            "--start",
            "4",
            "--count",
            "1",
            "--max-calls",
            "3",
        ],
    )
    assert suite.main() == 0
    report = json.loads(output.read_text())
    assert report["complete"] and report["vm_before"] == report["vm_after"] == "frozen"
    assert report["config"]["adapter_sha256"] == "hash"
    assert report["config"]["max_calls"] == 3
    assert report["summary"]["passed"] == 0
    assert report["summary"]["passed_turns"] == 8
    assert report["summary"]["passed_blind_checks"] == 0
