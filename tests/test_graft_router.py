"""A deterministic miniature backbone keeps these tests independent of the model files."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from neural_vm.graft import FORMAT, VM, GraftedLinux, check_identity, restore_language
from neural_vm.graft_language import Language, Projection, digest
from neural_vm.graft_pins import REVISION
from neural_vm.graft_router import ROUTED, ROUTES, Router

SPEC = importlib.util.spec_from_file_location(
    "package_graft_router", Path(__file__).resolve().parents[1] / "scripts/package_graft_router.py"
)
packer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(packer)


class Tiny(Language):
    def __init__(self):
        nn.Module.__init__(self)
        self.codec = SimpleNamespace(tokens=lambda text: list(text.encode()))
        self.rank, self.layers = 2, 1
        self.embedding = nn.Parameter(torch.randn(256, 576), requires_grad=False)
        block = nn.Module()
        for name in ("qkv", "out", "down"):
            setattr(block, name, Projection(torch.eye(4), self.rank))
        self.blocks = nn.ModuleList([block])

    def generate(self, chat, *, max_tokens):
        return chat, max_tokens


def weights(route="workspace_turn", mode="experts"):
    router = Router()
    with torch.no_grad():
        router.classifier[-1].weight.zero_()
        router.classifier[-1].bias.zero_()
        router.classifier[-1].bias[ROUTES.index(route)] = 1
    spec = dict(rank=2, layers=1, weights=Tiny().adapter())
    return dict(
        format=ROUTED,
        mode=mode,
        revision=REVISION,
        kernel=VM,
        router=router.state_dict(),
        routes=ROUTES,
        context=spec if mode == "experts" else None,
        rank=2,
        layers=1,
        weights=Tiny().adapter(),
    )


def test_gate_features_fixed_after_invocation_and_padding_invariant():
    m = Tiny()
    gate = Router().eval()
    first = [
        ("user", "old"),
        ("assistant", "linux\nabc"),
        ("tool", "5"),
        ("assistant", "5"),
        ("user", "go"),
    ]
    sample = gate.inputs(m.codec, first)
    assert sample == (list(b"go"), (True, True))
    assert gate.inputs(m.codec, first + [("assistant", "linux\nread"), ("tool", "abc")]) == sample
    score = gate(m.embedding, *gate.batch([sample], "cpu"))[0]
    batch = gate(m.embedding, *gate.batch([sample, (list(b"longer"), (False, False))], "cpu"))
    torch.testing.assert_close(batch[0], score)
    with pytest.raises(ValueError):
        gate.inputs(m.codec, [("tool", "empty")])
    with pytest.raises(ValueError):
        gate.inputs(m.codec, [("user", "")])


@pytest.mark.parametrize("route", ROUTES)
def test_selected_expert_has_private_weights_and_keeps_current_observations(route):
    chat = [
        ("user", "old"),
        ("assistant", "5"),
        ("user", "new"),
        ("assistant", "linux\nq"),
        ("tool", "6"),
    ]
    src = Tiny()
    sha = src.base_digest()
    model = restore_language(src, weights(route))
    assert model.route(chat) == route.removesuffix("_turn")
    assert model.generate(chat, max_tokens=5) == (chat[2:] if route.endswith("_turn") else chat, 5)
    assert model.workspace.embedding is model.context.embedding is model.base.embedding
    assert model.base.blocks[0].out.weight is model.context.blocks[0].out.weight
    assert model.workspace.blocks[0].out.a is not model.context.blocks[0].out.a
    assert model.base.blocks[0].out.rank == 0
    assert model.base_digest() == sha == model.context.base_digest() == model.base.base_digest()
    with pytest.raises(RuntimeError, match="for_chat"):
        model(torch.tensor([[1]]))
    vm = SimpleNamespace(language=model, check_vm=lambda: VM)
    exported = GraftedLinux.export_adapter(vm)
    again = restore_language(Tiny(), exported)
    assert again.decision(chat) == model.decision(chat)
    torch.testing.assert_close(again.context.adapter(), model.context.adapter())


def test_gated_only_enables_one_head():
    model = restore_language(Tiny(), weights("context", mode="gated"))
    assert not hasattr(model, "context")
    assert model.for_chat([("user", "a")]) is model.workspace


@pytest.mark.parametrize("key", ["shape", "nan", "routes", "mode", "missing", "context", "kernel"])
def test_corrupt_branch_rejected(key):
    state = weights()
    if key == "shape":
        state["router"]["conv.bias"] = torch.zeros(99)
    elif key == "nan":
        state["router"]["conv.bias"][0] = float("nan")
    elif key == "missing":
        del state["router"]["conv.bias"]
    elif key == "context":
        state[key]["layers"] = 2
    else:
        state[key] = "bad"
    with pytest.raises(ValueError):
        check_identity(state)
        restore_language(Tiny(), state)


def test_packer_checks_training_record(tmp_path):
    payload = {
        k: v for k, v in weights().items() if k not in ("context", "mode", "routes", "router")
    }
    payload.update(format=FORMAT)
    path = tmp_path / "adapter.pt"
    torch.save(payload, path)
    meta = dict(
        revision=REVISION,
        rank=2,
        layers=1,
        vm_before=VM,
        vm_after=VM,
        base_before="same",
        base_after="same",
        adapter_sha256=digest(path),
    )
    report = tmp_path / "training.json"
    report.write_text(json.dumps(meta))
    result, inputs = packer.combine("shared", tmp_path, None, None)
    assert result["format"] == FORMAT and inputs["workspace"] == digest(path)
    with pytest.raises(ValueError):
        packer.combine("experts", tmp_path, None, None)
    report.write_text(json.dumps(dict(meta, vm_after="changed")))
    with pytest.raises(ValueError, match="inconsistent"):
        packer.checkpoint(tmp_path)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="identity"):
        packer.checkpoint(tmp_path)


def test_private_workspace_tokenization_preserves_standard_gate_and_context():
    state = weights()
    state["separate_spaces"] = True
    src = Tiny()
    special = SimpleNamespace(tokens=lambda text: [1])
    src.codec.spaced = lambda: special
    standard = src.codec
    model = restore_language(src, state)
    assert model.workspace.codec is special
    assert model.codec is model.base.codec is model.context.codec is standard
    assert GraftedLinux.export_adapter(SimpleNamespace(language=model, check_vm=lambda: VM))[
        "separate_spaces"
    ]
    state["separate_spaces"] = "yes"
    with pytest.raises(ValueError, match="tokenization"):
        restore_language(Tiny(), state)


def test_experts_require_an_actual_recall_adapter():
    payload = weights()
    payload["context"] = None
    with pytest.raises(ValueError, match="context expert"):
        restore_language(Tiny(), payload)
