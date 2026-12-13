"""Language-side training and autoregression without the optional model downloads."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neural_vm.graft_language import CONTEXT, END, ChatCodec, Language, Projection

SPEC = importlib.util.spec_from_file_location(
    "train_graft", Path(__file__).resolve().parents[1] / "scripts/train_graft.py"
)
training = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training)


def codec():
    c = ChatCodec.__new__(ChatCodec)
    c.bpe = SimpleNamespace(
        encode=lambda s, **_: SimpleNamespace(ids=[ord(t) for t in s]),
        decode=lambda ids, **_: "".join(map(chr, ids)),
    )
    c.special = {1, END}
    c.prefix = {r: [1, i] for i, r in enumerate(("user", "assistant", "tool", "system"), 3)}
    c.newline = [10]
    return c


def test_shifted_training_targets_are_assistant_payloads_and_terminators_only():
    c = codec()
    samples = [
        [("user", "ask"), ("assistant", "x"), ("tool", "data"), ("assistant", "ab")],
        [("user", "hi"), ("assistant", "c")],
    ]
    encoded = [tuple(map(torch.tensor, c.encode(s))) for s in samples]
    inputs, positions, targets = training.batch(encoded, "cpu")
    assert targets.tolist() == [ord("x"), END, ord("a"), ord("b"), END, ord("c"), END]
    assistant = c.prefix["assistant"][-1]
    assert inputs[positions].tolist() == [
        assistant,
        ord("x"),
        assistant,
        ord("a"),
        ord("b"),
        assistant,
        ord("c"),
    ]
    assert c.prompt(samples[0]) == [*encoded[0][0].tolist(), *c.prefix["assistant"]]


def test_framing_keeps_control_tokens_out_of_messages():
    c = codec()
    for role in ["user", "tool", "assistant"]:
        with pytest.raises(ValueError, match="control token"):
            c.prompt([(role, "data\x02")])
    with pytest.raises(ValueError, match="context limit"):
        c.prompt([("user", "x" * CONTEXT)])
    with pytest.raises(ValueError, match="control token"):
        c.render([1])


def small_model():
    decoder = Language.__new__(Language)
    nn.Module.__init__(decoder)
    decoder.layer = Projection(torch.eye(4), 2)
    return decoder


def test_optimizer_changes_only_the_adapter_and_export_round_trips():
    model = small_model()
    saved = model.base_digest()
    x = torch.eye(4)
    assert torch.equal(model.layer(x), x)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model.layer(x).square().sum().backward()
    assert model.layer.weight.grad is None
    optimizer.step()
    actual = model.layer(x)
    assert not torch.equal(actual, x)
    model.toggle(False)
    assert torch.equal(model.layer(x), x)
    restored = small_model()
    weights = model.adapter()
    restored.restore(weights)
    assert torch.equal(restored.layer(x), actual)
    assert restored.base_digest() == model.base_digest() == saved
    weights["layer.a"].zero_()
    weights["layer.b"].fill_(float("nan"))
    with pytest.raises(ValueError, match="invalid adapter"):
        restored.restore(weights)
    assert torch.equal(restored.layer(x), actual)
    with pytest.raises(ValueError, match="names"):
        restored.restore({})


def test_generate_uses_greedy_tokens_until_end_and_rejects_truncation():
    model = small_model()
    model.codec = codec()
    model.embedding = torch.zeros(1)
    prompt = [("user", "question")]
    prefix = model.codec.prompt(prompt)
    outputs = [ord("a"), ord("b"), END]

    def predict(ids):
        i = ids.shape[1] - len(prefix)
        assert ids.tolist() == [prefix + outputs[:i]]
        logits = torch.zeros(1, 128)
        logits[0, outputs[i]] = 1
        return logits

    model.forward = predict
    assert model.generate(prompt, max_tokens=3) == "ab"
    with pytest.raises(ValueError, match="unterminated"):
        model.generate(prompt, max_tokens=2)
    with pytest.raises(ValueError, match="context"):
        model.generate(prompt, max_tokens=CONTEXT)
