"""Fixed-wire equivalence, tensor opcode routing, conditional skipping and restore."""

import copy
import random
from io import BytesIO

import pytest
import torch

from neural_vm import circuit, float_experts
from neural_vm.float_circuits import build_float_circuit
from neural_vm.float_experts import FixedWireCircuit, FloatExperts


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value, width=64):
    return [(value >> bit) & 1 for bit in range(width)]


@pytest.mark.parametrize(
    "operation,width",
    (
        ("div", 32),
        ("sqrt", 32),
        ("gt", 32),
        ("lt", 32),
        ("demote_f64", 32),
        ("add", 64),
        ("sub", 64),
        ("mul", 64),
        ("div", 64),
        ("sqrt", 64),
        ("eq", 64),
        ("gt", 64),
        ("lt", 64),
        ("promote_f32", 64),
    ),
)
def test_fixed_wire_network_matches_every_retained_sparse_float_circuit(operation, width):
    sparse = build_float_circuit(operation, width)
    fixed = FixedWireCircuit(sparse)
    rng = random.Random(8118 + width)
    inputs = torch.tensor(
        [[rng.randrange(2) for _ in range(sparse.input_width)] for _ in range(3)],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        assert torch.equal(fixed(inputs), sparse(inputs))
    assert all(not parameter.requires_grad for parameter in fixed.parameters())
    assert {name for name, _ in fixed.named_buffers()} == {
        "sources",
        "destinations",
        "write_wires",
        "layer_sizes",
        "read_sources",
        "read_destinations",
    }


@pytest.mark.parametrize("conditional", (False, True))
def test_mixed_batch_routing_unary_binary_padding_and_nonfloat_zeros(conditional):
    operations = (
        "i32.add",
        "f32.neg",
        "f64.promote_f32",
        "f32.lt",
        "f32.demote_f64",
        "f64.reinterpret_i64",
    )
    model = FloatExperts(operations, conditional=conditional)
    opcode = torch.tensor([1, 2, 3, 4, 5, 6, 0], dtype=torch.float64)
    left = torch.tensor(
        [bits(0), bits(0), bits(0), bits(0x3F800000), bits(0), bits(0), bits(0)],
        dtype=torch.float64,
    )
    right = torch.tensor(
        [
            bits(0),
            bits(0x3F800000),
            bits(0x3F800000),
            bits(0x40000000),
            bits(0x3FF0000030000000),
            bits(0xFFFFFFFFFFFFFFFF),
            bits(0),
        ],
        dtype=torch.float64,
    )
    wanted = torch.tensor(
        [bits(value) for value in (0, 0xBF800000, 0x3FF0000000000000, 1, 0x3F800002, 0, 0)],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        assert torch.equal(model(opcode, left, right), wanted)
    assert len(model.experts) == 4


def test_conditional_deep_expert_really_skips_wire_operations_when_inactive():
    model = FloatExperts(("i32.add", "f64.div"), conditional=True)
    left = torch.tensor([bits(0x4018000000000000)], dtype=torch.float64)
    right = torch.tensor([bits(0x4008000000000000)], dtype=torch.float64)
    active = torch.tensor([2], dtype=torch.float64)
    inactive = torch.tensor([1], dtype=torch.float64)
    with torch.inference_mode():
        assert torch.equal(
            model(active, left, right),
            torch.tensor([bits(0x4000000000000000)], dtype=torch.float64),
        )
        assert torch.count_nonzero(model(inactive, left, right)) == 0
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as inactive_profile:
            result = model(inactive, left, right)
        assert torch.count_nonzero(result) == 0
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as active_profile:
            result = model(active, left, right)
    inactive_names = {event.key for event in inactive_profile.key_averages()}
    active_names = {event.key for event in active_profile.key_averages()}
    assert "aten::index_select" not in inactive_names
    assert "aten::scatter_add" not in inactive_names
    assert "aten::index_select" in active_names
    assert "aten::scatter_add" in active_names
    assert torch.equal(result, torch.tensor([bits(0x4000000000000000)], dtype=torch.float64))


def test_expert_payload_restores_without_float_sparse_or_wire_constructors(monkeypatch):
    model = FloatExperts(("f32.neg", "i32.add", "f64.promote_f32"), conditional=True)
    stream = BytesIO()
    torch.save(model.tensor_payload(), stream)
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restore or runtime called a float/wire builder")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(float_experts, "build_float_circuit", forbidden)
    monkeypatch.setattr(FixedWireCircuit, "__init__", forbidden)
    monkeypatch.setattr(FloatExperts, "__init__", forbidden)
    restored = FloatExperts.from_payload(payload)
    left = torch.zeros((2, 64), dtype=torch.float64)
    right = torch.tensor([bits(0x3F800000), bits(0x3F800000)], dtype=torch.float64)
    with torch.inference_mode():
        result = restored(torch.tensor([1, 3], dtype=torch.float64), left, right)
    assert torch.equal(
        result, torch.tensor([bits(0xBF800000), bits(0x3FF0000000000000)], dtype=torch.float64)
    )


def test_empty_expert_list_handles_nonfloat_programs():
    model = FloatExperts(("i32.add", "f32.const", "f64.store", "f64.reinterpret_i64"))
    values = torch.ones((2, 64), dtype=torch.float64)
    assert len(model.experts) == 0
    assert (
        torch.count_nonzero(model(torch.tensor([1, 2], dtype=torch.float64), values, values)) == 0
    )
    restored = FloatExperts.from_payload(model.tensor_payload())
    assert len(restored.experts) == 0


def test_fixed_wire_payload_validates_topology_and_metadata():
    model = FixedWireCircuit(build_float_circuit("demote_f64", 32))
    payload = model.tensor_payload()
    bad = copy.deepcopy(payload)
    bad["tensors"]["sources"][0] = model.residual_width
    with pytest.raises(ValueError, match="index out of bounds"):
        FixedWireCircuit.from_payload(bad)
    bad = copy.deepcopy(payload)
    bad["tensors"]["write_wires"][1] = bad["tensors"]["write_wires"][0]
    with pytest.raises(ValueError, match="unique"):
        FixedWireCircuit.from_payload(bad)
    bad = copy.deepcopy(payload)
    bad["tensors"]["layer_sizes"][0, 0] += 1
    with pytest.raises(ValueError, match="sizes"):
        FixedWireCircuit.from_payload(bad)
    bad = copy.deepcopy(payload)
    bad["tensors"]["coefficients"] = bad["tensors"]["coefficients"].to(torch.float32)
    with pytest.raises(ValueError, match="tensor"):
        FixedWireCircuit.from_payload(bad)


def test_expert_payload_validates_opcode_bindings():
    model = FloatExperts(("i32.add", "f32.abs"), conditional=False)
    payload = model.tensor_payload()
    payload["experts"][0]["opcode"] = torch.tensor(1.0, dtype=torch.float64)
    with pytest.raises(ValueError, match="opcode"):
        FloatExperts.from_payload(payload)
    with pytest.raises(ValueError, match="Boolean"):
        FloatExperts(("f32.abs",), conditional="yes")
