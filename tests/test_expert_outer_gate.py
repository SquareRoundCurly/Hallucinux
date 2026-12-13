"""Outer tensor gates preserve expert results and legacy checkpoint behavior."""

import copy

import pytest
import torch

from neural_vm.float_experts import FloatExperts
from neural_vm.integer_experts import IntegerExperts


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value):
    return [(value >> bit) & 1 for bit in range(64)]


@pytest.mark.parametrize("kind", ("float", "integer"))
def test_outer_gate_matches_per_expert_network_for_mixed_and_inactive_batches(kind):
    if kind == "float":
        constructor = FloatExperts
        operations = ("nop", "f64.promote_f32", "f32.neg")
        left_values, right_values = (0, 0, 0), (0, 0x3F800000, 0x3F800000)
    else:
        constructor = IntegerExperts
        operations = ("nop", "i32.mul", "i32.div_s")
        left_values, right_values = (0, 0xFFFFFFFF, 1 << 31), (0, 2, 0xFFFFFFFF)
    baseline = constructor(
        operations, conditional=True, circuit_backend="compact", outer_gate=False
    )
    gated = constructor(operations, conditional=True, circuit_backend="compact")
    assert gated.outer_gate and not baseline.outer_gate
    assert baseline.state_dict().keys() == gated.state_dict().keys()
    assert all(
        torch.equal(value, gated.state_dict()[name])
        for name, value in baseline.state_dict().items()
    )
    left = torch.tensor([bits(value) for value in left_values], dtype=torch.float64)
    right = torch.tensor([bits(value) for value in right_values], dtype=torch.float64)
    opcode = torch.tensor([1, 2, 3], dtype=torch.float64)
    with torch.inference_mode():
        expected = baseline(opcode, left, right)
        assert torch.equal(gated(opcode, left, right), expected)
        assert torch.count_nonzero(gated(torch.ones(3, dtype=torch.float64), left, right)) == 0
        restored = constructor.from_payload(gated.tensor_payload())
        assert restored.outer_gate
        assert torch.equal(restored(opcode, left, right), expected)


@pytest.mark.parametrize(
    "constructor,operation", ((FloatExperts, "f32.neg"), (IntegerExperts, "i32.mul"))
)
def test_legacy_outer_gate_metadata_and_default_resolution(constructor, operation):
    model = constructor((operation,), conditional=True, outer_gate=False)
    payload = model.tensor_payload()
    del payload["outer_gate"]
    restored = constructor.from_payload(payload)
    assert not restored.outer_gate
    assert restored.conditional
    assert not constructor((operation,), conditional=False).outer_gate
    assert constructor((operation,), conditional=False, outer_gate=True).outer_gate
    with pytest.raises(ValueError, match="gate"):
        constructor((operation,), outer_gate="yes")
    corrupt = copy.deepcopy(payload)
    corrupt["outer_gate"] = 1
    with pytest.raises(ValueError, match="gate"):
        constructor.from_payload(corrupt)


def test_pinned_v3_per_expert_gating_round_trips_with_original_identity(tmp_path):
    import wasmtime

    from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
    from neural_vm.kernel_compiler import compile_kernel_wasm
    from neural_vm.kernel_neural import compile_kernel_model

    source = """(module (func (export "main") (result i32)
      f32.const 0 f32.const 1 f32.lt i32.const 17 i32.mul))"""
    ir = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))
    options = dict(
        circuit_backend="compact", integer_schedule="conditional", float_schedule="conditional"
    )
    gated = compile_kernel_model(ir, **options)
    original = compile_kernel_model(ir, outer_gate=False, **options)
    assert model_fingerprint(gated) != model_fingerprint(original)
    for model, enabled in ((original, False), (gated, True)):
        path = tmp_path / "model.pt"
        save_kernel_model(model, path)
        payload = torch.load(path, weights_only=True)
        for bank in ("float_experts", "integer_experts"):
            assert ("outer_gate" in payload[bank]) is enabled
        restored = load_kernel_model(path)
        assert restored.float_experts.outer_gate is enabled
        assert restored.integer_experts.outer_gate is enabled
        assert model_fingerprint(restored) == model_fingerprint(model)
