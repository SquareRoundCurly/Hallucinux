"""Offline evaluation contracts with a fake decoder, no guest or pretrained weights."""

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "evaluate_graft_language",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_graft_language.py",
)
evaluation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluation)


class Fake:
    def __init__(self):
        self.enabled = False
        self.calls = []
        self.answers = {tuple(chat): target for _, chat, target, _ in evaluation.probes()}

    def toggle(self, enabled):
        self.enabled = enabled

    def generate(self, chat, *, max_tokens):
        assert max_tokens == 30
        self.calls.append((self.enabled, chat))
        return self.answers[tuple(chat)] if self.enabled else "A generic answer."


def test_probe_splits_isolate_name_template_and_observation_changes():
    cases = list(evaluation.probes())
    assert len(cases) == len({tuple(chat) for _, chat, _, _ in cases}) == 50
    assert Counter(split for split, *_ in cases) == {
        "name_read": 6,
        "name_write": 6,
        "novel_read": 6,
        "novel_write": 6,
        "pronoun": 6,
        "observation": 6,
        "conflict": 6,
        "ordinary": 8,
    }
    pairs = defaultdict(list)
    by_target = defaultdict(set)
    for split, chat, target, pair in cases:
        if pair:
            assert chat[-1] == ("tool", target)
            assert all(target not in text for _, text in chat[:-1])
            assert chat[-2] == ("assistant", f"linux\ncat /tmp/{pair}")
            pairs[pair].append((chat[:-1], target))
        elif split != "ordinary":
            assert chat[-1][0] == "user"
            assert target.startswith("linux\n")
            by_target[target].add(split)
    assert set(pairs) == evaluation.RESERVED_NAMES
    for (chat_a, a), (chat_b, b) in pairs.values():
        assert chat_a == chat_b and a != b
    for action, splits in by_target.items():
        if action.startswith("linux\ncat"):
            assert splits == {"name_read", "novel_read", "pronoun"}
        else:
            assert splits == {"name_write", "novel_write"}


def test_identical_greedy_inputs_with_and_without_adapter():
    model = Fake()
    result = evaluation.compare(model)
    assert len(model.calls) == 100
    assert model.enabled
    assert [prompt for enabled, prompt in model.calls if enabled] == [
        prompt for enabled, prompt in model.calls if not enabled
    ]
    baseline = result["base"]["summary"]
    tuned = result["tuned"]["summary"]
    assert baseline["both_answers_exact"] == 0
    assert tuned["both_answers_exact"] == 6
    assert baseline["splits"]["ordinary"] == {
        "n": 8,
        "exact": 0,
        "route": 8,
        "unnecessary_calls": 0,
        "fact_match": 0,
    }
    assert baseline["splits"]["pronoun"]["route"] == 0
    assert all(v["exact"] == v["route"] == v["n"] for v in tuned["splits"].values())


def test_wrong_commands_partial_pairs_and_invalid_predictions_are_not_repaired():
    model = Fake()
    model.toggle(True)
    chats = list(model.answers)
    model.answers[chats[0]] = "linux\ncat /tmp/other"
    model.answers[chats[1]] = "linux\npwd\n"
    model.answers[chats[2]] = ""
    model.answers[chats[6]] = model.answers[chats[5]]
    model.answers[chats[-2]] = "CAT!"
    model.answers[chats[-1]] = "linux\npwd"
    report = evaluation.evaluate(model)
    assert report["rows"][0]["route"] == "call"
    assert not report["rows"][0]["exact"]
    assert report["rows"][1]["route"] == "malformed"
    assert report["rows"][2]["route"] == "invalid"
    assert report["summary"]["both_answers_exact"] == 5
    assert report["summary"]["splits"]["ordinary"] == {
        "n": 8,
        "route": 7,
        "exact": 6,
        "fact_match": 7,
        "unnecessary_calls": 1,
    }


def test_truncation_counts_and_unrelated_errors_propagate():
    class Broken(Fake):
        reason = "unterminated generation"

        def generate(self, chat, *, max_tokens):
            raise ValueError(self.reason)

    model = Broken()
    summary = evaluation.evaluate(model)["summary"]
    assert summary["n"] == summary["truncated"] == 50
    assert all(v["exact"] == v["route"] == 0 for v in summary["splits"].values())
    model.reason = "wrong base"
    with pytest.raises(ValueError, match="wrong base"):
        evaluation.compare(model)
    assert model.enabled


def test_cli_checks_identity_and_saves_raw_predictions(tmp_path, monkeypatch):
    weights = object()
    adapter = tmp_path / "adapter.pt"
    adapter.write_bytes(b"fixture")
    output = tmp_path / "evidence" / "report.json"
    payload = dict(
        format=evaluation.FORMAT,
        revision=evaluation.REVISION,
        kernel=evaluation.VM,
        weights=weights,
        rank=7,
        layers=3,
    )

    class Decoder(Fake):
        def __init__(self, base, *, device, rank, layers):
            assert (base, device, rank, layers) == (tmp_path, "cpu", 7, 3)
            super().__init__()

        def restore(self, tensors):
            assert tensors is weights

        def eval(self):
            return self

    def load(path, *, weights_only, map_location):
        assert path == adapter and weights_only and map_location == "cpu"
        return payload

    monkeypatch.setattr(evaluation, "Language", Decoder)
    monkeypatch.setattr(evaluation.torch, "load", load)
    monkeypatch.setattr(evaluation.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate", "--base", str(tmp_path), "--adapter", str(adapter), "--output", str(output)],
    )
    evaluation.main()
    report = json.loads(output.read_text())
    assert len(report["base"]["rows"]) == len(report["tuned"]["rows"]) == 50
    assert report["tuned"]["rows"][0]["generated"] == "linux\ncat /tmp/cedar"
    payload["revision"] = "mismatch"
    with pytest.raises(SystemExit):
        evaluation.main()
