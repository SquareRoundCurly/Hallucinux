"""Verify Qwen gate inputs, the two full-history routes and frozen projection aliases."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neural_vm.graft_language import Language, Projection
from neural_vm.graft_router import ROUTES, RoutedLanguage, Router


@pytest.fixture
def train(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("train_graft_qwen_router")


class TinyQwen(Language):
    def __init__(self):
        nn.Module.__init__(self)
        self.use_qwen = True
        self.codec = SimpleNamespace(tokens=lambda text: list(text.encode()))
        self.rank, self.layers = 2, 1
        self.embedding = nn.Parameter(torch.randn(256, 896), requires_grad=False)
        block = nn.Module()
        block.qkv = Projection(torch.eye(4), self.rank, torch.arange(4, dtype=torch.float32))
        block.out = Projection(torch.eye(4), self.rank)
        block.down = Projection(torch.eye(4), self.rank)
        self.blocks = nn.ModuleList([block])

    def generate(self, chat, *, max_tokens):
        return chat, self.rank


@pytest.mark.parametrize(("route", "rank"), [("base", 0), ("workspace", 2)])
def test_full_history_routes_and_frozen_qkv_bias(train, route, rank):
    language = TinyQwen()
    gate = train.binary_gate(language.embedding.shape[1])
    with torch.no_grad():
        gate.classifier[-1].weight.zero_()
        gate.classifier[-1].bias[ROUTES.index(route)] = 2
    model = RoutedLanguage(language, dict(mode="gated", routes=ROUTES, router=gate.state_dict()))
    assert model.router.project.in_features == 896
    base = model.base.blocks[0]
    original = language.blocks[0]
    assert base.qkv.bias is original.qkv.bias and not base.qkv.bias.requires_grad
    assert base.out.bias is base.down.bias is None
    assert base.qkv.weight is original.qkv.weight
    assert model.base.base_digest() == model.workspace.base_digest()
    torch.testing.assert_close(base.qkv(torch.zeros(1, 4))[0], original.qkv.bias)
    chat = [
        ("user", "Read my list"),
        ("assistant", "linux\ncat /tmp/list"),
        ("tool", "rice"),
        ("assistant", "rice"),
        ("user", "Check it"),
    ]
    assert model.decision(chat) == (route, False)
    chat.extend([("assistant", "linux\ncat /tmp/list"), ("tool", "tea")])
    assert model.generate(chat) == (chat, rank)
    with pytest.raises(ValueError, match="invalid router tensor"):
        Router().restore(gate.state_dict())


def test_inactive_routes_are_unavailable_during_training(train):
    gate = train.binary_gate(896)
    samples = [([1], (False, False)), ([2, 3], (True, True))]
    embedding = torch.randn(4, 896, dtype=torch.bfloat16)
    output = gate(embedding, *gate.batch(samples, "cpu"))
    probs = output.softmax(1)
    assert torch.all(probs[:, (1, 3)] == 0) and torch.all(probs[:, (0, 2)] > 0)
    torch.nn.functional.cross_entropy(output, torch.tensor([0, 2])).backward()
    assert embedding.grad is None
    assert torch.count_nonzero(gate.classifier[-1].weight.grad[(1, 3), :]) == 0


def test_labels_use_gold_commands_but_features_stop_at_each_user_request(train):
    chat = [
        ("user", "Hi there"),
        ("assistant", "Hi!"),
        ("user", "Open my notes"),
        ("assistant", "linux\ncat /tmp/notes"),
        ("tool", "stale"),
        ("assistant", "stale"),
        ("user", "Thanks"),
        ("assistant", "You are welcome"),
    ]
    rows = list(train.supervised([dict(chat=chat)]))
    assert rows == [
        ("Hi there", (False, False), "base"),
        ("Open my notes", (True, False), "workspace"),
        ("Thanks", (True, True), "base"),
    ]
    chat[4] = ("tool", "unseen")
    assert rows == list(train.supervised([dict(chat=chat)]))
    with pytest.raises(ValueError, match="missing gold"):
        list(train.supervised([dict(chat=chat[:-1])]))


def test_held_out_prompts_and_validation_remain_separate(train):
    flags = (False, False)
    positives = [("Show list", flags, "workspace"), ("Good morning", flags, "base")]
    valid = [("Read file", flags, "workspace"), ("Thanks", flags, "base")]
    overlap = ("SHOW LIST!", (True, True), "workspace")
    kept, scored = train.disjoint(positives * 20, valid + [overlap], {"hello"})
    assert kept == positives * 3 and scored == valid
    reserved = ("Hello!", flags, "base")
    for training, validation in ((positives + [reserved], valid), (positives, valid + [reserved])):
        with pytest.raises(ValueError, match="reserved shopping"):
            train.disjoint(training, validation, {"hello"})


def test_optional_contrasts_cover_both_sides_without_regression_prompts(train):
    examples = list(train.paired_examples(12015, 200))
    assert examples == list(train.paired_examples(12015, 200))
    assert examples != list(train.paired_examples(12016, 200))
    base = [text for text, _, label in examples if label == "base"]
    workspace = [text for text, _, label in examples if label == "workspace"]
    assert len(base) == 600 and len(workspace) == 400
    for cue in ("/tmp", "second", "list", "items"):
        assert any(cue in text for text in base)
        assert any(cue in text for text in workspace)
    prompts = json.loads(train.REGRESSION.read_bytes())["turns"]
    reserved = {train._normalize(t["prompt"]) for t in prompts}
    assert not reserved.intersection(train._normalize(text) for text, _, _ in examples)


def test_development_calibration_excludes_shopping_and_rejects_overlap(train):
    calibration = importlib.import_module("calibrate_graft_qwen_router")
    assert calibration.threshold([1.0, -2.0, 3.0, 6.0], [False, False, True, True]) == 2.0
    with pytest.raises(ValueError, match="separating"):
        calibration.threshold([2.0, 1.0], [False, True])
    import json

    reserved = {
        train._normalize(t["prompt"]) for t in json.loads(train.REGRESSION.read_bytes())["turns"]
    }
    from neural_vm.graft_computation_eval import trials

    original = list(calibration.development_inputs())
    inputs = list(calibration.development_inputs(computation=True))
    assert inputs[: len(original)] == original
    requested = {chat[-1][1] for chat, label in inputs if label}
    assert all(c.turns[0].prompt in requested for c in trials("dev"))
    assert all(c.turns[0].prompt not in requested for c in trials("test"))
    assert {label for _, label in inputs} == {True, False}
    for chat, _ in inputs:
        assert chat[-1][0] == "user"
        assert train._normalize(chat[-1][1]) not in reserved
