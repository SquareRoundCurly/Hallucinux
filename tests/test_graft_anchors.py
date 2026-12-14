"""Use a tiny deterministic stand-in. No pretrained weights or guest are loaded."""

import hashlib
import importlib
import json
import random
from itertools import islice
from pathlib import Path

import pytest
import torch

from neural_vm.graft_language import END, START
from neural_vm.graft_language_audit import EXPLANATIONS, PASSAGES


@pytest.fixture
def anchors(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("generate_graft_anchors")


class Codec:
    def prompt(self, chat):
        return [80, 81] if chat[0][1] == "short" else [80, 80, 80, 83]

    def render(self, tokens):
        if START in tokens or END in tokens:
            raise ValueError("control token")
        return "".join(map(chr, tokens))

    def tokens(self, text):
        return [100] if text == "z" else list(map(ord, text))


class Teacher:
    codec = Codec()
    embedding = torch.empty(0)

    def __init__(self):
        self.calls = []
        self.enabled = True

    def eval(self):
        return self

    def toggle(self, enabled):
        self.enabled = enabled

    def base_digest(self):
        return "teacher-digest"

    def __call__(self, ids, positions):
        assert not self.enabled and not torch.is_grad_enabled()
        rows, last = positions
        self.calls.append((ids.tolist(), last.tolist()))
        # Shorter prompt generates A and END, longer prompt generates BCD...
        table = {81: 65, 65: END, 83: 66, 66: 67, 67: 68, END: END}
        next_ids = [table[t] for t in ids[rows, last].tolist()]
        scores = torch.zeros(len(rows), 128)
        scores[rows, next_ids] = 1
        return scores


def test_batch_positions_match_independent_decoding_with_early_end(anchors):
    model = Teacher()
    model.toggle(False)
    batch = anchors.greedy(model, ["short", "long"], "cpu", 3)
    assert batch == [[65, END, END], [66, 67, 68]]
    assert [last for _, last in model.calls] == [[1, 3], [2, 4], [3, 5]]
    assert model.calls[0][0][0] == [80, 81, END, END]
    assert [anchors.greedy(model, [p], "cpu", 3)[0] for p in ("short", "long")] == batch
    with pytest.raises(ValueError, match="context"):
        anchors.greedy(model, ["long"], "cpu", anchors.CONTEXT)


def test_continuations_are_lossless_and_exclude_commands_and_held_out_text(anchors):
    guard = anchors.exclusions()

    def decode(text):
        return anchors.continuation(Codec(), list(map(ord, text)), guard)

    assert decode("ABC") == (("ABC", False), None)
    assert anchors.continuation(Codec(), [65, END, START], guard) == (("A", True), None)
    assert anchors.continuation(Codec(), [START, END], guard) == (None, "invalid_tokens")
    assert decode("z") == (None, "roundtrip")
    for text in ("", "  ", "\ufffd", "bad\x00", "linux\npwd", "cat /tmp/x", "echo 42", "<tool>"):
        assert decode(text)[0] is None
    for text in (
        "Name the capital of Ireland.",
        "What is the opposite of up? One word.",
        "What is the largest animal on Earth?",
        EXPLANATIONS[0][0] + " Use one short sentence.",
        PASSAGES[0][1],
        PASSAGES[0][2],
    ):
        assert decode(text) == (None, "held_out")


def test_local_prompts_are_unique_reproducible_and_audited(anchors):
    state = random.getstate()
    samples = list(islice(anchors.prompts(1016), 300))
    assert len({anchors.normalize(q) for q in samples}) == 300
    assert samples == list(islice(anchors.prompts(1016), 300))
    assert samples != list(islice(anchors.prompts(1017), 300))
    assert random.getstate() == state
    guard = anchors.exclusions()
    for pool in (
        samples,
        anchors._NAMES,
        anchors._TONES,
        anchors._ITEMS,
        anchors._EVENTS,
        anchors._ACTIVITIES,
        anchors._TEMPLATES,
        anchors._SITUATIONS,
    ):
        assert all(anchors.reject(q, guard) is None for q in pool)


def test_manifest_and_replacement_of_bad_continuations(anchors, monkeypatch, tmp_path):
    model = Teacher()
    monkeypatch.setattr(anchors, "Language", lambda base, device: model)
    # The first response fails roundtrip. Replenish with a fresh prompt.
    batches = iter(([[122, END], [65, END]], [[66, 67], [68, END]]))

    def fake_greedy(teacher, prompts, device, max_tokens):
        assert not teacher.enabled and len(prompts) == max_tokens == 2
        return next(batches)

    monkeypatch.setattr(anchors, "greedy", fake_greedy)
    out = tmp_path / "anchors"
    with torch.random.fork_rng(devices=[]):
        info = anchors.generate(out, None, count=3, batch_size=2, max_tokens=2, device="cpu")
    payload = (out / "anchors.jsonl").read_bytes()
    records = [json.loads(row) for row in payload.splitlines()]
    assert info == json.loads((out / "manifest.json").read_text())
    assert info["format"] == "neural-vm.anchors.v1" and info["revision"] == anchors.REVISION
    assert info["sha256"] == hashlib.sha256(payload).hexdigest()
    assert info["base_sha256"] == "teacher-digest" and info["adapters"] is False
    assert info["attempts"] == 4 and info["rejected"] == {"roundtrip": 1}
    assert info["count"] == len(records) == 3 and info["complete"] == 2 and info["truncated"] == 1
    assert [r["complete"] for r in records] == [True, False, True]
    assert all(r["family"] == "anchor" and r["chat"][0][0] == "user" for r in records)
    assert [r["chat"][1] for r in records] == [["assistant", s] for s in ("A", "BC", "D")]
    with pytest.raises(FileExistsError):
        anchors.generate(out, None)
    with pytest.raises(ValueError, match="tokens"):
        anchors.generate(tmp_path / "bad", None, max_tokens=33)
