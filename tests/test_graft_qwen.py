"""Small independent checks for bias, positions, causality and adapter identity."""

import pytest
import torch
from torch import nn

from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft import FORMAT, VM, check_identity
from neural_vm.graft_language import Block, Language
from neural_vm.graft_pins import REVISION


def tiny():
    gen = torch.Generator().manual_seed(12012)

    def weight(*shape):
        return torch.randn(*shape, generator=gen) * 0.03

    w = {
        "input_layernorm.weight": torch.ones(128),
        "post_attention_layernorm.weight": torch.ones(128),
        "self_attn.o_proj.weight": weight(128, 128),
        "mlp.gate_proj.weight": weight(256, 128),
        "mlp.up_proj.weight": weight(256, 128),
        "mlp.down_proj.weight": weight(128, 256),
    }
    for k, width in zip("qkv", (128, 64, 64), strict=True):
        w[f"self_attn.{k}_proj.weight"] = weight(width, 128)
        w[f"self_attn.{k}_proj.bias"] = weight(width)
    m = Language.__new__(Language)
    nn.Module.__init__(m)
    m.use_qwen = True
    m.embedding = nn.Parameter(weight(32, 128), requires_grad=False)
    m.norm = nn.Parameter(torch.ones(128), requires_grad=False)
    m.blocks = nn.ModuleList([Block(w, 4, use_qwen=True) for _ in range(2)])
    theta = torch.outer(torch.arange(16), 1e6 ** (-torch.arange(0, 64, 2) / 64))
    m.cos, m.sin = theta.cos(), theta.sin()
    return m, w


def test_qwen_bias_and_cached_decoding_match_causal_full_prefix():
    m, weights = tiny()
    x = torch.tensor([[5, 6, 8, 3, 4, 2, 1]])
    cache = {}
    b = m.blocks[0]
    assert b.eps == 1e-6
    assert b.widths == [128, 64, 64]
    assert not b.qkv.bias.requires_grad
    torch.testing.assert_close(
        b.qkv.bias, torch.cat([weights[f"self_attn.{k}_proj.bias"] for k in "qkv"])
    )
    torch.testing.assert_close(m(x[:, :3], cache=cache), m(x[:, :3]))
    for i in range(3, x.shape[1]):
        cached = m(x[:, i : i + 1], cache=cache)
        torch.testing.assert_close(cached, m(x[:, : i + 1]), atol=1e-6, rtol=1e-5)
    assert set(cache) == {0, 1}
    with pytest.raises(ValueError, match="one new token"):
        m(x[:, :2], cache=cache)
    frozen = m.base_digest()
    m(x).sum().backward()
    assert b.qkv.b.grad.abs().max() > 0
    assert b.qkv.bias.grad is None
    assert frozen == m.base_digest()


@pytest.mark.parametrize("fmt,revision", [(FORMAT, qwen.REVISION), (qwen.FORMAT, REVISION)])
def test_wrong_backbone_rejected(fmt, revision):
    check_identity(dict(format=qwen.FORMAT, revision=qwen.REVISION, kernel=VM))
    with pytest.raises(ValueError, match="identity"):
        check_identity(dict(format=fmt, revision=revision, kernel=VM))


def test_preserved_adapter_matches_frozen_live_runs():
    import json
    from pathlib import Path

    from neural_vm.graft_language import digest

    root = Path(__file__).resolve().parents[1]
    evidence = json.loads((root / "examples/graft/goal-012.json").read_bytes())
    selection = evidence["selection"]
    checkpoint = root / "models/goal-012" / selection["name"]
    manifest = json.loads((checkpoint / "bundle.json").read_bytes())
    assert len(manifest.pop("manifest_date_time")) == 6
    assert manifest == selection["bundle"]
    assert manifest["revision"] == qwen.REVISION
    assert manifest["base_sha256"] == qwen.FILES
    assert manifest["adapter_sha256"] == digest(checkpoint / "adapter.pt")
    assert manifest["inputs"]["workspace"] == evidence["training"]["trial2"]["adapter_sha256"]
    assert manifest["inputs"]["gate"] == evidence["training"]["gate3"]["sha256"]
    for row in evidence["live_transfer"]:
        assert row["complete"] and row["config"]["mode"] == "live"
        assert row["config"]["bundle_sha256"] == manifest["bundle_sha256"]
        assert row["config"]["vm"] == VM
        assert row["base_sha256"] == manifest["base_cpu"]
    assert evidence["conditional_answers"]["adapter_sha256"] == manifest["adapter_sha256"]
