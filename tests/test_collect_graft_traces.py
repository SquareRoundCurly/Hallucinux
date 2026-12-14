"""Collector protocol checks with an isolated fake console. No pretrained inputs."""

import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from neural_vm.graft import VM
from neural_vm.graft_data import HELD_OUT_NAMES
from neural_vm.graft_workspace import PROMPT, WorkspaceResult


@pytest.fixture
def collect(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    collector = importlib.import_module("collect_graft_traces")
    monkeypatch.setattr(collector, "verify", lambda engine: None)
    return collector


class FixtureEngine:
    model_sha256 = VM

    def __init__(self, *, stop=None, bad=None):
        self.stop, self.bad = stop, bad
        self.commands = []
        self.sessions = 0

    def open(self):
        self.sessions += 1
        return {}

    def execute(self, files, command, *, max_steps):
        assert max_steps == 30_000_000
        assert HELD_OUT_NAMES.isdisjoint(re.findall(r"/tmp/([a-z]+)", command))
        if self.stop == len(self.commands):
            raise KeyboardInterrupt
        self.commands.append(command)
        if command.startswith("echo "):
            value, path = re.fullmatch(r"echo (\d{2,6}) > (/tmp/[a-z]+)", command).groups()
            files[path] = value
            text = ""
        elif command.startswith("cat "):
            path = re.fullmatch(r"cat (/tmp/[a-z]+)", command)[1]
            text = files.get(path, f"cat: can't open '{path}': No such file or directory")
        else:
            a, b = re.fullmatch(r"expr (\d{2,6}) \+ (\d{1,2})", command).groups()
            text = str(int(a) + int(b))
        if self.bad == len(self.commands):
            text = "unexpected"
        data = (command + "\r\n" + (text + "\r\n" if text else "")).encode() + PROMPT
        return WorkspaceResult(data, text, "console", 222, 0.1, 21)


def test_training_mixture_respects_two_digit_partition(collect):
    a, b = collect._pair_pools(True)["add_plain"][0]
    c, d = collect._pair_pools(False)["add_carry"][0]
    live = [
        {"episode": i, "chat": [("assistant", f"linux\nexpr {x} + {y}")]}
        for i, (x, y) in enumerate([(a, b), (b, a), (c, d), (d, c), (45678, b)])
    ]
    assert collect.partition_live(live) == (live[2:], [0, 1])


def test_dialogues_keep_distinct_files_and_hide_intervening_writes(collect, tmp_path):
    directory = tmp_path / "long"
    header = collect.manifest(27010, 4, dialogue=True)
    stats = collect.run(FixtureEngine(), directory, header, False)
    rows, _ = collect.authentic(directory)
    assert stats["calls"] == 38 and stats["hidden_calls"] == 4
    for i, row in enumerate(rows):
        steps = collect.dialogue_steps(27010, i)
        assert sum(role == "user" for role, _ in row["chat"]) == 6
        if i >= 2:
            assert steps[3].command not in str(row["chat"])
        copied, _, edit, after, addition, read = steps[-6:]
        assert copied.expected == after.expected == addition.command.split()[1]
        assert read.expected == edit.command.split()[1] != copied.expected
    with pytest.raises(ValueError, match="manifest"):
        collect.read_log(directory, collect.manifest(27010, 4))


def test_training_episodes_and_hidden_intervening_write(collect, tmp_path):
    engine = FixtureEngine()
    header = collect.manifest(7010, 48)
    assert header == collect.manifest(7010, 48) != collect.manifest(7011, 48)
    traces = tmp_path / "run"
    result = collect.run(engine, traces, header, False)
    chats, stats = collect.authentic(traces)
    assert stats == result and result["calls"] == len(engine.commands) == 148
    assert engine.sessions == len(chats) == 48
    assert result["hidden_calls"] == 28 and result["model_sha256"] == VM
    assert sum(role == "tool" for row in chats for role, _ in row["chat"]) == 120
    details = collect.read_log(traces, header)
    for row in chats:
        selected = [d for d in details if row["episode"] == d["episode"]]
        assert 2 <= len(selected) <= 5
        visible = [d["text"] for d in selected if not d["hidden"]]
        assert [s for role, s in row["chat"] if role == "tool"] == visible
        if row["family"] == "live_changed":
            first, intervening, read = selected
            assert intervening["hidden"] and not first["hidden"]
            assert first["command"].split()[1] != read["text"] == intervening["command"].split()[1]
            assert row["chat"][-1] == ("assistant", read["text"])
            assert intervening["command"] not in str(row["chat"])
        if row["family"] == "live_copy_changed":
            assert selected[3]["command"].split()[1] == selected[2]["text"] == selected[-1]["text"]
        if row["family"] == "live_read_add_changed":
            assert selected[-1]["command"].split()[1] == selected[-2]["text"]
    before = len(engine.commands)
    assert collect.run(engine, traces, header, True) == result
    assert len(engine.commands) == before
    with pytest.raises(FileExistsError):
        collect.run(engine, traces, header, False)


def test_resume_uses_fresh_guest_and_never_replaces_previous_bytes(collect, tmp_path):
    traces = tmp_path / "run"
    header = collect.manifest(7, 3)
    engine = FixtureEngine(stop=3)
    with pytest.raises(KeyboardInterrupt):
        collect.run(engine, traces, header, False)
    prefix = (traces / "calls.jsonl").read_bytes()
    with pytest.raises(ValueError, match="incomplete"):
        collect.authentic(traces)
    with pytest.raises(ValueError, match="manifest"):
        collect.run(FixtureEngine(), traces, collect.manifest(8, 3), True)
    resumed = FixtureEngine()
    report = collect.run(resumed, traces, header, True, 2)
    assert report["completed_through"] == 2 and resumed.sessions == 1
    assert resumed.commands[0] == engine.commands[-1]
    assert len((traces / "rechecks.jsonl").read_bytes().splitlines()) == 1
    assert (traces / "calls.jsonl").read_bytes().startswith(prefix)
    final = collect.run(resumed, traces, header, True)
    assert final["episodes"] == 3 and final["calls"] == 8
    logs = traces / "calls.jsonl"
    logs.write_bytes(logs.read_bytes().replace(b'"seconds":0.1', b'"seconds":0.9', 1))
    with pytest.raises(ValueError, match="digest"):
        collect.authentic(traces)


def test_unexpected_guest_bytes_survive_for_diagnosis_only(collect, tmp_path):
    header = collect.manifest(7, 2)
    traces = tmp_path / "run"
    with pytest.raises(ValueError, match="unexpected neural"):
        collect.run(FixtureEngine(bad=2), traces, header, False)
    assert not (traces / "summary.json").exists()
    last = json.loads((traces / "calls.jsonl").read_bytes().splitlines()[-1])
    assert b"unexpected" in bytes.fromhex(last["stdout_hex"])
    with pytest.raises(ValueError, match="unexpected neural"):
        collect.run(FixtureEngine(), traces, header, True)


def test_mixed_data_repeats_complete_chats_and_preserves_validation(collect, tmp_path):
    from generate_graft_data import generate
    from train_graft import load_corpus

    args = SimpleNamespace(
        data=tmp_path / "base",
        traces=tmp_path / "trace",
        out=tmp_path / "mixture",
        copies=3,
        seed=18,
    )
    generate(args.data, 20, 200, 30, 0.2)
    collect.run(FixtureEngine(), args.traces, collect.manifest(43, 12), False)
    report = collect.mix(args)
    assert report["sampled_chats"] == 36 and report["episodes"] == 12
    train, check, _ = load_corpus(args.out)
    assert len(train) == 236 and len(check) == 30
    assert (args.data / "validation.jsonl").read_bytes() == (
        args.out / "validation.jsonl"
    ).read_bytes()
    assert [r["episode"] for r in train if r["family"].startswith("live_")].count(1) == 3
    with pytest.raises(FileExistsError):
        collect.mix(args)
    original = (args.out / "train.jsonl").read_bytes()
    args.out = tmp_path / "repeat"
    collect.mix(args)
    assert original == (args.out / "train.jsonl").read_bytes()
