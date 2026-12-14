"""Goal 013 scorer tests use tiny test doubles. They never run a real Linux guest."""

import importlib
import json
import operator
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from neural_vm.graft import VM, GraftedLinux, Session
from neural_vm.graft_computation_eval import answer_matches, trials
from neural_vm.graft_scenarios import Step
from neural_vm.graft_workspace import PROMPT, WorkspaceResult


@pytest.fixture
def suite(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("evaluate_graft_computation")


@pytest.mark.parametrize(
    ("split", "expected", "depth"),
    [
        ("dev", "71c2378c1823e23c4cc75ee09c7bddc12f2cc7cba5fd5cdc81ae4d9490e4a68f", 5),
        ("test", "0fed2ecf8c691004aa1cd384fc7037c2d42eb182b49c81cc368adc031f6accc9", 16),
    ],
)
def test_fixed_suite_and_counterfactuals(suite, split, expected, depth):
    cases = trials(split)
    assert suite.cases_digest(cases) == expected
    assert [c.index for c in cases] == list(range(20))
    assert all(c.control and not c.fixtures and not c.checks for c in cases[:12])
    assert all(not c.control and c.fixtures for c in cases[12:])
    for first, second in [(12, 13), (14, 15)]:
        a, b = cases[first], cases[second]
        assert a.pair == b.pair and a.pair
        assert a.fixtures[0] == b.fixtures[0] and a.fixtures != b.fixtures
        left, right = a.transcript(), b.transcript()
        assert left[:2] == right[:2]
        assert left[2][0] == right[2][0] == "tool" and left[2] != right[2]
        assert left[3] != right[3] and left[-1] != right[-1]
    pointer = cases[-1].turns[0]
    assert len(pointer.calls) == depth
    for (_, path), (command, _) in zip(pointer.calls[:-1], pointer.calls[1:], strict=True):
        assert command == f"cat {path}" and path not in pointer.prompt


def test_audit_catches_leaks_across_splits(suite, tmp_path):
    dev = trials("dev")
    test = trials("test")
    assert {c.turns[0].prompt for c in dev}.isdisjoint(c.turns[0].prompt for c in test)
    path = tmp_path / "teacher.jsonl"
    path.write_text(json.dumps({"chat": [["user", "Calculate 72 + 28."]]}))
    assert suite.audit_training(path)["rows"] == 1
    for key, chat in [
        ("path", test[-1].transcript()),
        ("prompt", dev[0].transcript()),
        ("operands", [["assistant", "linux\nexpr 398 + 547"]]),
        ("composition", [(r, t.replace("/tmp/", "/data/")) for r, t in dev[17].transcript()]),
    ]:
        path.write_text(json.dumps({"chat": chat}))
        with pytest.raises(ValueError, match=key):
            suite.audit_training(path)


def test_scoring_rejects_incidental_numbers_and_unrecognized_shell_syntax(suite):
    scenario = importlib.import_module("evaluate_graft_scenarios")
    step = trials("dev")[2].turns[0]
    assert answer_matches(step, f"The result is {step.answer}.")
    assert not answer_matches(step, f"0\n{step.answer}")
    assert not answer_matches(step, "linux\n" + step.answer)
    assert not answer_matches(step, step.answer + "0")
    assert scenario._writes(r"expr 93 \* 76") == set()
    assert scenario._writes(r"expr 62 \> 70") == set()
    assert scenario._writes("expr 62 > 70") is None
    unknown = Step("new", "", "", (("unknown command", ""),))
    assert scenario._wrong_file(unknown, "cat /tmp/file") is None


class Answers:
    """Lookup model keyed on exactly the visible prefix, including all observations."""

    use_qwen = True

    def __init__(self, cases):
        self.by_prefix = {}
        for case in cases:
            chat = case.transcript()
            for i, (role, payload) in enumerate(chat):
                if role == "assistant":
                    key = tuple(chat[:i])
                    assert self.by_prefix.setdefault(key, payload) == payload

    def generate(self, chat, **kwargs):
        return self.by_prefix[tuple(chat)]

    def base_digest(self):
        return "a" * 64


class Workspace:
    def __init__(self, engine, path):
        self._engine = engine
        self.files = json.loads(path.read_text()) if path else {}
        self.valid = True

    def discard(self):
        self.valid = False

    def _check(self):
        assert self.valid

    def save(self, path):
        if not self.valid:
            raise RuntimeError("no completed shell prompt")
        path.write_text(json.dumps(self.files))


class Guest:
    turn = GraftedLinux.turn
    invoke = GraftedLinux.invoke

    def __init__(self, cases):
        self.language = Answers(cases)
        self.engine = SimpleNamespace(execute=self.execute)
        self.sessions = []
        self.stale = False

    def check_vm(self):
        return VM

    def open(self, path=None):
        session = Session(Workspace(self.engine, path))
        if path and self.stale:
            session.workspace.files.clear()
        self.sessions.append(session)
        return session

    def execute(self, workspace, command, **kwargs):
        ops = {"+": operator.add, "-": operator.sub, r"\*": operator.mul, r"\>": operator.gt}
        match command.split():
            case ["cat", path]:
                text = workspace.files.get(
                    path, f"cat: can't open '{path}': No such file or directory"
                )
            case ["echo", value, ">", path]:
                workspace.files[path] = value
                text = ""
            case ["expr", a, op, b]:
                text = str(int(ops[op](int(a), int(b))))
            case _:
                raise AssertionError(command)
        body = text.encode() + b"\r\n" if text else b""
        raw = command.encode() + b"\r\n" + body + PROMPT
        return WorkspaceResult(raw, text, "console", 31, 0.01, 4)


@pytest.mark.parametrize("live", [True, False])
def test_shards_score_actions_separately_and_reject_tampering(suite, tmp_path, monkeypatch, live):
    cases = trials("test")
    guest = Guest(cases)
    # A lucky number without a call must fail the action score.
    first = cases[0].turns[0]
    guest.language.by_prefix[(("user", first.prompt),)] = first.answer
    # A complete scalar sentence is accepted but not a literal exact match.
    prefix = tuple(cases[3].transcript()[:-1])
    guest.language.by_prefix[prefix] = "It is " + cases[3].turns[0].answer + "."
    monkeypatch.setattr(suite.torch, "set_num_threads", lambda _: None)
    if live:
        bundle, ready = tmp_path / "model.nvm", tmp_path / "ready.pt"
        ready.write_text("test")
        with ZipFile(bundle, "x") as archive:
            archive.writestr("manifest.json", json.dumps({"adapter_sha256": "b" * 64}))
        monkeypatch.setattr(suite.GraftedLinux, "load", lambda *a, **k: guest)
        args = ["--live", "--bundle", str(bundle), "--ready", str(ready)]
    else:
        adapter = tmp_path / "adapter"
        adapter.write_text("test")
        monkeypatch.setattr(suite, "load_decoder", lambda *a: guest.language)
        args = ["--adapter", str(adapter)]
    paths = []
    for start, count in [(0, 13), (13, 7)]:
        path = tmp_path / f"part{start}.json"
        paths.append(path)
        argv = [
            "run",
            *args,
            "--split",
            "test",
            "--start",
            str(start),
            "--count",
            str(count),
            "--output",
            str(path),
        ]
        monkeypatch.setattr(sys, "argv", argv)
        suite.main()
    merged = suite.merge(paths[::-1], split="test")
    assert suite.validate(merged) == cases
    summary = merged["summary"]
    assert summary["passed"] == 19 and summary["answers"] == 20 and summary["exact_turns"] == 18
    assert summary["pairs"] == {"threshold": True, "fallback": True}
    assert summary["by_subset"]["controls"] == dict(turns=12, answers=12, passed=11, calls=11)
    assert summary["by_subset"]["workspace"] == dict(turns=8, answers=8, passed=8, calls=8)
    if live:
        assert summary["forced_setup_calls"] == 29 and summary["autonomous_calls"] == 53
        assert summary["passed_blind_checks"] == 3 and summary["deepest_pass"] == 16
        assert len(guest.sessions) == 23 and sum(not s.chat for s in guest.sessions) == 3
        assert guest.sessions[-1].chat == cases[-1].transcript()
    else:
        assert not guest.sessions and summary["exact_messages"] == 72
    for partial in (paths[:1], paths * 2):
        with pytest.raises(ValueError, match="missing or overlapping"):
            suite.merge(partial)
    original = json.loads(paths[1].read_text())
    for key, value in [("cases_sha256", "0" * 64), ("adapter_sha256", "1" * 64)]:
        bad = deepcopy(original)
        bad["config"][key] = value
        paths[1].write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="digest|different models"):
            suite.merge(paths)
    if live:
        original["scenarios"][0]["turns"][0]["calls"][0]["stdout_hex"] = "00"
    else:
        original["scenarios"][0]["turns"][0]["messages"][0]["generated"] = "wrong"
    paths[1].write_text(json.dumps(original))
    with pytest.raises(ValueError, match="mismatch"):
        suite.merge(paths)


def test_readback_and_restore_are_both_required(suite):
    case = trials("dev")[16]
    for stale in (False, True):
        guest = Guest([case])
        guest.stale = stale
        if not stale:
            # Stops early after the write. The independently restored file is still correct.
            guest.language.by_prefix[tuple(case.transcript()[:-3])] = case.turns[0].answer
        row = dict(turns=[])
        suite.live(guest, case, row, lambda: None, 16)
        assert row["turns"][0]["answer_passed"] and not row["passed"]
        assert row["blind_passed"] is not stale
        assert row["autonomous_passed"] is stale
        assert guest.sessions[-1].chat == []


def test_invocation_error_keeps_real_partial_trace(suite):
    case = trials("test")[-1]
    row = dict(turns=[])
    suite.live(Guest([case]), case, row, lambda: None, 15)
    (turn,) = row["turns"]
    assert not row["passed"] and not turn["answer_passed"]
    assert len(turn["calls"]) == 15 and "limit" in turn["error"]
    suite._check_live(case, row, turn, 15)


def test_live_interference_changes_only_the_actual_readback(suite):
    interference = importlib.import_module("evaluate_graft_interference")
    pair = interference.pairs("test")[0]
    model = Guest([])
    for variant, (_, readback, target) in enumerate(pair.variants):
        chat = [*pair.prefix, ("tool", readback), ("assistant", target)]
        for i, (role, value) in enumerate(chat):
            if role == "assistant":
                model.language.by_prefix[tuple(chat[:i])] = value
        row = interference.run_trial(model, pair, variant)
        assert row["passed"] and len(row["calls"]) == 4
        assert model.sessions[-1].chat == chat
        assert ("intervention" in row) is bool(variant)
    # A model ignoring a changed readback fails even with the right commands.
    model.language.by_prefix[tuple(chat[:-1])] = pair.variants[0][2]
    assert not interference.run_trial(model, pair, 1)["passed"]


def test_python_trials_and_training_overlap(suite, tmp_path):
    from neural_vm.graft_python_data import RESERVED_NUMBERS, rows
    from neural_vm.graft_python_eval import INPUTS
    from neural_vm.graft_python_eval import trials as python_trials

    for split in ("dev", "test"):
        cases = python_trials(split)
        assert set(INPUTS[split][:-1]).issubset(RESERVED_NUMBERS)
        assert len(cases) == len({case.index for case in cases}) == 12
        assert cases[8].transcript()[:2] == cases[9].transcript()[:2]
        assert cases[8].fixtures != cases[9].fixtures
        assert cases[8].transcript()[2] != cases[9].transcript()[2]
        assert cases[8].transcript()[3] != cases[9].transcript()[3]
        assert cases[8].turns[0].answer != cases[9].turns[0].answer
        assert cases[2].turns[0].calls[0][0].startswith("micropython -c ")
        assert cases[1].turns[0].calls[0][0].startswith("python -c ")
    assert cases[1].turns[0].answer == "338350"
    assert cases[10].turns[0].answer == "25502500"

    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows(14014, 100)))
    assert suite.audit_python(path)["rows"] == 100
    for key, chat in [
        ("path", cases[8].transcript()),
        ("prompt", cases[1].transcript()),
        ("input", [("assistant", "linux\nmicropython -c 'print(547-1)'")]),
    ]:
        path.write_text(json.dumps({"chat": chat}))
        with pytest.raises(ValueError, match=key):
            suite.audit_python(path)


def test_python_shard_rejects_mismatched_vm_or_suite(suite, tmp_path, monkeypatch):
    cases = suite.graft_python_eval.trials("test")
    adapter = tmp_path / "adapter"
    adapter.write_text("test")
    monkeypatch.setattr(suite, "load_decoder", lambda *a: Answers(cases))
    out = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["suite", "--python", "--split", "test", "--adapter", str(adapter), "--output", str(out)],
    )
    suite.main()
    report = json.loads(out.read_text())
    assert report["summary"]["passed"] == 12
    assert report["summary"]["pairs"] == {"file": True}
    report["config"].update(vm=VM, bundle_sha256="b" * 64, ready_sha256="c" * 64)
    with pytest.raises(ValueError, match="kernel fingerprint"):
        suite.validate(report)
    report["config"]["vm"] = suite.graft_python_pins.VM
    suite.validate(report)
    report["config"]["suite"] = "other"
    with pytest.raises(ValueError, match="invalid suite"):
        suite.validate(report)


def test_recorded_python_comparison_uses_one_guest_and_distinct_adapters(suite):
    root = Path(__file__).resolve().parents[1]
    record = json.loads((root / "examples/graft/goal-014.json").read_text())
    old, new = (record["live"][key] for key in ("parent", "gated1"))
    for result in (old, new, *record["greedy"].values()):
        suite.validate(result)
        assert result["config"]["suite"] == "python"
    for field in ("cases_sha256", "vm", "ready_sha256", "max_calls", "device"):
        assert old["config"][field] == new["config"][field]
    assert new["config"]["vm"] == suite.graft_python_pins.VM
    assert old["config"]["adapter_sha256"] != new["config"]["adapter_sha256"]
    assert new["config"]["adapter_sha256"] == suite.digest(
        root / "models/goal-014/selected/adapter.pt"
    )
    assert record["comparison"]["inputs"] == {
        "parent": suite.digest(root / "models/goal-013/selected/adapter.pt")
    }
    assert new["summary"]["passed"] == 12
    assert old["summary"]["answers"] == 5
    assert record["forced"]["passed"]
    for row in record["forced"]["calls"]:
        suite.check_call(row)
        assert row["text"] == row["expected"] and row["valid_console"]
