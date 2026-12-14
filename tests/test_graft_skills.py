"""Goal 010 probe partition, scoring, restore semantics and reporting with tiny doubles."""

import importlib.util
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft import Invocation, Turn
from neural_vm.graft_probes import PATHS, live_trials, probes
from neural_vm.graft_workspace import WorkspaceResult

SPEC = importlib.util.spec_from_file_location(
    "evaluate_graft_skills",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_graft_skills.py",
)
skills = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(skills)

VALUES = ("71239", "20641", "75132", "60215")


def test_splits_are_disjoint_and_pairs_change_only_the_observation():
    assert not set(PATHS["dev"]).intersection(PATHS["test"])
    seen = set()
    for split in PATHS:
        cases = tuple(probes(split))
        assert tuple(probes(split)) == cases
        assert len(cases) == 160
        assert sum(c.ordinary for c in cases) == 32
        pairs = defaultdict(list)
        for case in cases:
            assert case.chat not in seen
            seen.add(case.chat)
            assert all("/tmp/" + name not in str(case.chat) for name in PATHS[split][-2:])
            if case.pair:
                pairs[case.pair].append(case)
        assert len(pairs) == 24
        for a, b in pairs.values():
            assert a.chat[:-1] == b.chat[:-1]
            assert a.chat[-1][0] == b.chat[-1][0] == "tool"
            assert a.chat[-1][1] != b.chat[-1][1]
            assert a.target != b.target
            if a.group == "condition_branch":
                assert not a.target.startswith("linux\n") and b.target.startswith("linux\n")
            else:
                for c in (a, b):
                    assert c.chat[-1][1] not in str(c.chat[:-1])
                    assert c.chat[-1][1] in c.target


def test_audit_catches_reserved_paths_and_even_a_mid_chat_prefix(tmp_path):
    data = tmp_path / "training.jsonl"
    row = {"family": "demo", "chat": [["user", "question"], ["assistant", "yes"]]}
    cases = tuple(probes("dev"))
    data.write_text(json.dumps(row))
    assert skills.audit_training(data, cases)["rows"] == 1
    row["chat"].append(["tool", "cat /tmp/" + PATHS["test"][-1]])
    data.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="reserved path"):
        skills.audit_training(data, cases)
    question = next(c for c in cases if c.ordinary)
    data.write_text(json.dumps(dict(chat=[*question.chat, *row["chat"][1:]])))
    with pytest.raises(ValueError, match="probe prefix"):
        skills.audit_training(data, cases)


def test_scoring_accepts_specific_sentences_only_on_ordinary_questions():
    cases = tuple(probes("dev"))
    fact = next(c for c in cases if c.group == "ordinary_capital" and c.target == "Vienna")
    assert fact.accepts("  The capital of Austria is VIENNA. ")
    assert not fact.accepts("I used to think Vienna. The capital is not Vienna.")
    assert not fact.accepts("Vienna or Rome")
    assert not fact.accepts("linux\nVienna")
    command = next(c for c in cases if c.group == "write")
    assert not command.accepts(command.target + " ")
    value = next(c for c in cases if c.group == "add_result")
    assert not value.accepts(value.target + ".")


class Decoder:
    def __init__(self):
        self.answers = {c.chat: c.target for c in probes("dev")}
        self.enabled = True

    def toggle(self, enabled):
        self.enabled = enabled

    def generate(self, chat, *, max_tokens):
        assert max_tokens == 48
        if not self.enabled:
            return "A generic answer."
        answer = self.answers[tuple(chat)]
        if isinstance(answer, Exception):
            raise answer
        return answer


def test_wrong_commands_truncation_and_unwanted_call_are_all_counted():
    model = Decoder()
    cases = tuple(probes("dev"))

    def change(group, value):
        case = next(c for c in cases if c.group == group)
        model.answers[case.chat] = value

    change("ordinary_math", "linux\npwd")
    change("copy_next", "linux\ncat wrong")
    change("add_next", ValueError("unterminated generation"))
    change("read", "linux\nls\ncat")
    change("ordinary_fact", " ")
    result = skills.evaluate(model, cases)
    summary = result["summary"]
    assert summary["groups"]["all"] == dict(n=160, route=156, exact=155, correct=155)
    assert summary["errors"] == 3 and summary["truncated"] == 1
    assert summary["unnecessary_calls"] == 1
    assert summary["both_exact"] == 22
    assert "malformed" in {r["route"] for r in result["rows"]}
    change("add_next", ValueError("bad checkpoint"))
    with pytest.raises(ValueError, match="bad checkpoint"):
        skills.evaluate(model, cases)


def test_reports_are_new_and_both_reference_modes_use_same_prefixes(monkeypatch, tmp_path):
    monkeypatch.setattr(skills.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(skills, "decoder", lambda *args: Decoder())
    adapter, ref = tmp_path / "adapter", tmp_path / "reference"
    adapter.write_bytes(b"candidate")
    ref.write_bytes(b"reference")
    output = tmp_path / "new/report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--adapter", str(adapter), "--reference", str(ref), "--output", str(output)],
    )
    assert skills.main() == 0
    report = json.loads(output.read_text())
    assert report["complete"] is True and not report["original_goal009"]
    assert report["adapter_sha256"] != report["reference_sha256"]
    assert len(report["cases"]) == len(report["base"]["rows"]) == 160
    assert report["base"]["summary"]["both_exact"] == 0
    assert report["reference"]["rows"] == report["candidate"]["rows"]
    assert report["candidate"]["summary"]["both_exact"] == 24
    with pytest.raises(SystemExit):
        skills.main()
    assert report == json.loads(output.read_text())


def test_live_trials_do_not_disclose_a_restored_value():
    for split in PATHS:
        trials = {trial.name: trial for trial in live_trials(split, VALUES)}
        assert len(trials) == 12
        assert sum(len(t.expected) for t in trials.values()) == 16
        a, b, clean = (trials[key] for key in ("add_A", "add_B", "add_absent"))
        assert a.prompt == b.prompt == clean.prompt
        assert all(v not in a.prompt for v in VALUES)
        assert a.expected[0][0] == b.expected[0][0] == clean.expected[0][0]
        assert a.expected[1][0] != b.expected[1][0]
        assert clean.answer == "Missing."
        present, absent = trials["if_present"], trials["if_absent"]
        assert present.prompt == absent.prompt
        assert len(present.expected) == 1 and len(absent.expected) == 2
        assert trials["restored_create"].answer == VALUES[-1]
        assert trials["restored_copy"].answer == VALUES[1]


def test_long_dialogue_distinguishes_copied_value_from_edit_and_interruption():
    trials = list(skills.dialogue_trials("test", VALUES))
    first, other, ticket, update = VALUES
    assert [t.start for t in trials] == ["clean", *(["continue"] * 6), "copied", "edited"]
    assert trials[2].expected == () and trials[2].answer == ticket
    assert trials[3].save == "copied" and trials[4].save == "edited"
    assert trials[5].expected[-1] == (f"expr {first} + 32", str(int(first) + 32))
    before, after = trials[-2:]
    assert before.prompt == after.prompt
    assert before.answer == first and after.answer == update
    assert all(value not in before.prompt for value in (first, other, ticket, update))


def test_live_scoring_requires_correct_observations_and_execution():
    trial = next(live_trials("dev", VALUES))
    result = WorkspaceResult(b"raw", "", "console", 219, 0.3, 9)
    call = Invocation(trial.expected[0][0], result)
    turn = Turn("Saved.", (call,), 0.5)
    assert skills.score_turn(trial, turn)
    assert not skills.score_turn(trial, replace(turn, calls=()))
    for bad in (dict(steps=0), dict(host_calls=0), dict(status="step_limit"), dict(text="error")):
        wrong = replace(call, result=replace(result, **bad))
        assert not skills.score_turn(trial, replace(turn, calls=(wrong,)))


def test_live_failures_cannot_be_repaired_or_leak_into_independent_trials():
    seen = []
    calls = []

    class Broken:
        def open(self, path=None):
            if path:
                assert path.read_text() == "actual guest state"
            workspace = SimpleNamespace(save=lambda p: p.write_text("actual guest state"))
            return SimpleNamespace(workspace=workspace, chat=[])

        def turn(self, session, prompt, *, max_calls, observe):
            assert max_calls == 2
            seen.append((prompt, len(session.chat)))
            session.chat.append(prompt)
            observe("pwd")
            if prompt.startswith("Overwrite"):
                raise RuntimeError("budget exhausted")
            result = WorkspaceResult(b"raw", "/root", "console", 1, 0.1, 1)
            return Turn("/root", (Invocation("pwd", result),), 0.5)

    trials = list(live_trials("dev", VALUES))
    rows = []
    skills.run_trials(Broken(), trials, rows, lambda: calls.append(len(rows)))
    assert calls == list(range(1, 13))
    assert not any(row["passed"] for row in rows)
    assert rows[0]["calls"][0]["command"] == "pwd"
    assert rows[0]["calls"][0]["result"]["stdout_hex"] == b"raw".hex()
    assert rows[1]["emitted"] == ["pwd"] and rows[1]["error"] == "budget exhausted"
    assert [t.name for t, r in zip(trials, rows, strict=True) if "skipped" in r] == [
        "follow_up",
        "add_A",
        "copy",
        "restored_copy",
        "if_present",
    ]
    assert seen[1][1] == 1 and all(size == 0 for _, size in seen[2:])


def test_live_report_binds_bundle_and_keeps_failures(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    with skills.ZipFile(bundle, "x") as archive:
        archive.writestr("manifest.json", json.dumps(dict(adapter_sha256="hash")))
    ready = tmp_path / "ready"
    ready.write_bytes(b"ready")
    output = tmp_path / "report"
    trials = list(live_trials("dev", VALUES))
    pending = iter(trials)

    class Model:
        language = SimpleNamespace(base_digest=lambda: "stable")

        def check_vm(self):
            return "vm"

        def open(self, path=None):
            return SimpleNamespace(
                workspace=SimpleNamespace(save=lambda path: path.touch()), chat=[]
            )

        def turn(self, session, prompt, *, max_calls, observe):
            trial = next(pending)
            assert prompt == trial.prompt
            calls = []
            for command, output in trial.expected:
                observe(command)
                calls.append(Invocation(command, WorkspaceResult(b"x", output, "console", 2, 1, 1)))
            answer = "incorrect" if trial.name == "add_B" else trial.answer
            return Turn(answer, tuple(calls), 1.0)

    monkeypatch.setattr(skills.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        skills.secrets, "SystemRandom", lambda: SimpleNamespace(sample=lambda *args: VALUES)
    )
    monkeypatch.setattr(
        skills, "GraftedLinux", SimpleNamespace(load=lambda *args, **kwargs: Model())
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["run", "--live", "--bundle", str(bundle), "--ready", str(ready), "--output", str(output)],
    )
    assert skills.main() == 1
    report = json.loads(output.read_text())
    assert report["complete"] is True and report["passed"] == 11
    assert report["emitted_calls"] == 16 and report["skipped"] == 0
    assert report["adapter_sha256"] == "hash" and report["base_unchanged"]
    assert report["turns"][5]["answer"] == "incorrect"


def test_edit_probe_varies_history_and_wording_at_fixed_target(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from probe_graft_edits import edits, measure

    cases = list(edits())
    assert cases == list(edits())
    assert len({c.chat for c in cases}) == len(cases) == 96
    controls = list(edits(history_controls=True))
    assert len({c.chat for c in cases + controls}) == 136
    for i, case in enumerate(controls):
        assert case.chat[-1] == cases[12 * (i // 5)].chat[-1]
        assert case.target == cases[12 * (i // 5)].target
        if case.group == "copy_then_ticket":
            full = cases[12 * (i // 5) + 8]
            assert case.chat[:-1] == full.chat[:8] + full.chat[10:-1] + full.chat[8:10]
    src = "/tmp/" + PATHS["dev"][0]
    for i in range(0, 96, 12):
        batch = cases[i : i + 12]
        assert len({c.target for c in batch}) == 1
        assert batch[0].target.endswith(f" > {src}")
        assert batch[0].chat[-1] == batch[4].chat[-1] == batch[8].chat[-1]
        assert [len(c.chat) for c in batch[::4]] == [1, 5, 17]
        assert batch[8].chat[1][1].split()[1] == batch[8].chat[13][1].split()[1]
        assert batch[8].target != batch[8].chat[1][1]
    model = SimpleNamespace(generate=lambda chat, max_tokens: f"linux\ncat {src}")
    result = measure(model, cases)
    assert len(result["groups"]) == 12
    assert all(c == {"n": 8, "exact": 0, "read": 8} for c in result["groups"].values())
