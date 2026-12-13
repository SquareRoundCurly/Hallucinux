"""Dead-neuron/liveness compaction preserves frozen circuits and CPU states."""

import copy
import random
from io import BytesIO

import pytest
import torch
import wasmtime
from torch import nn

from neural_vm import circuit
from neural_vm.circuit import Circuit, CompiledCircuit, sparse_matrix
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.float_circuits import build_float_circuit
from neural_vm.float_experts import FixedWireCircuit, FloatExperts
from neural_vm.integer_experts import IntegerExperts
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.word_circuits import build_word_circuit


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_dead_branches_inputs_and_weighted_readout_are_preserved_exactly():
    graph = Circuit(4)
    a = graph.linear((0, 2), (1, -1), bias=1)
    b = graph.linear((a, 1), (2, 1), bias=-1)
    dead = 3
    for index in range(120):
        dead = graph.linear((dead, 0.5), bias=index + 1)
    source = graph.compile([b, a, b])
    source.readout = nn.Parameter(
        sparse_matrix(3, source.residual_width, [(0, b, 2), (0, a, -1), (1, a, 1), (2, b, 0.5)]),
        requires_grad=False,
    )
    compact = CompactCircuit(source)
    inputs = torch.tensor([[2, 3, 5, 99], [-2, 1, 0, -7], [0, 0, 0, 0]], dtype=torch.float64)
    assert torch.equal(compact(inputs), source(inputs))
    assert compact.statistics()["pruned_neurons"] >= 120
    assert compact.statistics()["retained_input_wires"] == 3
    assert compact.statistics()["layers"] == 2
    assert all(not parameter.requires_grad for parameter in compact.parameters())


def test_identity_and_constant_only_circuits_need_no_live_history():
    for outputs_kind in ("identity", "constant"):
        graph = Circuit(5)
        source = graph.compile([4, 1, 4] if outputs_kind == "identity" else [graph.zero, graph.one])
        compact = CompactCircuit(source)
        inputs = torch.arange(20, dtype=torch.float64).reshape(4, 5)
        assert torch.equal(compact(inputs), source(inputs))
        restored = CompactCircuit.from_payload(compact.tensor_payload())
        assert torch.equal(restored(inputs), source(inputs))
        if outputs_kind == "identity":
            assert compact.biases.numel() == 0
            assert len(compact.bounds) == 0
        else:
            assert compact.input_wires.numel() == 0


def test_lifetimes_keep_shared_inputs_until_their_final_consumer():
    graph = Circuit(3)
    value = 0
    for _ in range(80):
        value = graph.linear((value, 1), (1, 1), bias=-1)
    source = graph.compile([value, 0, 2])
    compact = CompactCircuit(source)
    inputs = torch.tensor([[2, 1, 7], [1, 2, 9], [0, 0, -3]], dtype=torch.float64)
    assert torch.equal(compact(inputs), source(inputs))
    assert compact.residual_width < 8
    assert (
        compact.statistics()["live_wire_layer_sum"]
        < source.residual_width * len(source.layers) // 10
    )


@pytest.mark.parametrize("seed", range(4))
def test_seeded_affine_relu_graphs_match_with_shared_dependencies(seed):
    rng = random.Random(8200 + seed)
    graph = Circuit(8)
    available = list(range(8))
    for _ in range(70):
        parents = rng.sample(available, min(4, len(available)))
        available.append(
            graph.linear(
                *[(parent, rng.choice((-2, -1, 1, 2))) for parent in parents],
                bias=rng.randrange(-3, 4),
            )
        )
    source = graph.compile(rng.sample(available, 7))
    compact = CompactCircuit(source)
    inputs = torch.tensor(
        [[rng.randrange(-3, 4) for _ in range(8)] for _ in range(12)], dtype=torch.float64
    )
    assert torch.equal(compact(inputs), source(inputs))


@pytest.mark.parametrize(
    "kind,operation,width",
    (("word", "div_s", 64), ("word", "mul", 32), ("float", "add", 64), ("float", "sqrt", 64)),
)
def test_deep_arithmetic_matches_sparse_and_full_residual_fixed_wire(kind, operation, width):
    builder = build_word_circuit if kind == "word" else build_float_circuit
    source = builder(operation, width)
    compact = CompactCircuit(source)
    fixed = FixedWireCircuit(source)
    rng = random.Random(8218 + width)
    inputs = torch.tensor(
        [[rng.randrange(2) for _ in range(source.input_width)] for _ in range(3)],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        expected = source(inputs)
        assert torch.equal(compact(inputs), expected)
        assert torch.equal(fixed(inputs), expected)
    assert compact.residual_width < source.residual_width // 5


def test_compacted_typed_controller_preserves_every_raw_cpu_state():
    wat = """(module
      (global $sum (mut i64) (i64.const 17))
      (func $divide (param i64) (result i64) local.get 0 i64.const 3 i64.div_s)
      (func (export "main") (param i64) (result i64)
        local.get 0 call $divide i64.const 7 i64.mul
        global.get $sum i64.add global.set $sum global.get $sum))"""
    model = compile_kernel_model(
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(wat))),
        limits=Limits(call_depth=5, operand_values=16, locals_per_frame=8),
    )
    source = model.transition
    compact = CompactCircuit(source)
    original_state = model.initial_state(parameters=[(1 << 63) - 1234])
    compact_state = model.initial_state(parameters=[(1 << 63) - 1234])
    with torch.inference_mode():
        for _ in range(24):
            model.transition = source
            original_state = model(original_state)
            model.transition = compact
            compact_state = model(compact_state)
            assert all(
                torch.equal(a, b)
                for a, b in zip(original_state.tensors(), compact_state.tensors(), strict=True)
            )


def test_saved_compact_weights_restore_without_any_constructor(monkeypatch):
    source = build_word_circuit("mul", 32)
    compact = CompactCircuit(source)
    inputs = torch.tensor(
        [[(value >> bit) & 1 for value in (0xFFFFFFFF, 7) for bit in range(32)]],
        dtype=torch.float64,
    )
    expected = source(inputs)
    stream = BytesIO()
    torch.save(compact.tensor_payload(), stream)
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restore or runtime called a graph constructor")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(CompiledCircuit, "__init__", forbidden)
    monkeypatch.setattr(CompactCircuit, "__init__", forbidden)
    restored = CompactCircuit.from_payload(payload)
    assert torch.equal(restored(inputs), expected)
    assert torch.equal(restored.shape_metadata, compact.shape_metadata)
    assert "layer_sizes" in dict(restored.named_buffers())


def test_compact_network_is_tensor_conditional_and_skips_inactive_layers():
    compact = CompactCircuit(build_word_circuit("mul", 32))
    inputs = torch.ones((1, 64), dtype=torch.float64)

    def active(value):
        return compact(value)

    def inactive(value):
        return value.new_zeros((value.shape[0], 32))

    with torch.inference_mode():
        expected = compact(inputs)
        result = torch.cond(torch.tensor(True), active, inactive, (inputs,))
        assert torch.equal(result, expected)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            result = torch.cond(torch.tensor(False), active, inactive, (inputs,))
    assert torch.count_nonzero(result) == 0
    names = {event.key for event in profile.key_averages()}
    assert "aten::index_select" not in names
    assert "aten::scatter_add" not in names


def test_restoration_validates_shapes_lifetimes_and_fixed_local_indices():
    compact = CompactCircuit(build_word_circuit("add", 32))
    payload = compact.tensor_payload()
    corruptions = (
        ("sources", 0, 999999),
        ("destinations", 0, 999999),
        ("keep_sources", 0, 999999),
        ("read_sources", 0, 999999),
        ("input_wires", 0, 999999),
    )
    for name, position, value in corruptions:
        bad = copy.deepcopy(payload)
        bad["tensors"][name][position] = value
        with pytest.raises(ValueError):
            CompactCircuit.from_payload(bad)
    bad = copy.deepcopy(payload)
    bad["tensors"]["layer_sizes"][0, 3] += 1
    with pytest.raises(ValueError, match="topology"):
        CompactCircuit.from_payload(bad)


def test_nonidentity_neuron_insertion_is_rejected():
    source = build_word_circuit("add", 32)
    layer = source.layers[-1]
    outgoing = layer.outgoing.detach().coalesce()
    layer.outgoing = nn.Parameter(
        torch.sparse_coo_tensor(
            outgoing.indices(), outgoing.values() * 2, outgoing.shape, check_invariants=True
        ).coalesce(),
        requires_grad=False,
    )
    with pytest.raises(ValueError, match="identity"):
        CompactCircuit(source)


@pytest.mark.parametrize("kind", ("float", "integer"))
@pytest.mark.parametrize("conditional", (False, True))
def test_experts_compact_backend_routes_and_restores_without_construction(
    kind, conditional, monkeypatch
):
    from neural_vm import float_experts, integer_experts

    def word(value):
        return [(value >> bit) & 1 for bit in range(64)]

    if kind == "float":
        constructor = FloatExperts
        model = constructor(
            ("nop", "f64.add", "f32.demote_f64"), conditional=conditional, circuit_backend="compact"
        )
        left = torch.tensor([word(0x4018000000000000), word(0)], dtype=torch.float64)
        right = torch.tensor(
            [word(0x4008000000000000), word(0x3FF0000030000000)], dtype=torch.float64
        )
        expected = torch.tensor([word(0x4022000000000000), word(0x3F800002)], dtype=torch.float64)
    else:
        constructor = IntegerExperts
        model = constructor(
            ("nop", "i64.div_s", "i32.mul"), conditional=conditional, circuit_backend="compact"
        )
        left = torch.tensor([word((1 << 64) - 9), word(0xFFFFFFFF)], dtype=torch.float64)
        right = torch.tensor([word(2), word(2)], dtype=torch.float64)
        expected = torch.tensor(
            [word((1 << 64) - 4) + [0, 0], word(0xFFFFFFFE) + [0, 0]], dtype=torch.float64
        )
    opcode = torch.tensor([2, 3], dtype=torch.float64)
    assert model.circuit_backend == "compact"
    assert all(isinstance(expert.network, CompactCircuit) for expert in model.experts)
    with torch.inference_mode():
        assert torch.equal(model(opcode, left, right), expected)
    stream = BytesIO()
    torch.save(model.tensor_payload(), stream)
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("compact expert restoration rebuilt semantic weights")

    monkeypatch.setattr(CompactCircuit, "__init__", forbidden)
    monkeypatch.setattr(float_experts, "build_float_circuit", forbidden)
    monkeypatch.setattr(integer_experts, "build_word_circuit", forbidden)
    restored = constructor.from_payload(payload)
    with torch.inference_mode():
        assert torch.equal(restored(opcode, left, right), expected)
        assert torch.count_nonzero(restored(torch.ones(2, dtype=torch.float64), left, right)) == 0


@pytest.mark.parametrize(
    "constructor,operation", ((FloatExperts, "f32.neg"), (IntegerExperts, "i32.mul"))
)
def test_existing_expert_payload_without_backend_tag_restores_fixed(constructor, operation):
    model = constructor((operation,), conditional=False)
    payload = model.tensor_payload()
    del payload["circuit_backend"]
    restored = constructor.from_payload(payload)
    assert restored.circuit_backend == "fixed"
    assert isinstance(restored.experts[0].network, FixedWireCircuit)
    with pytest.raises(ValueError, match="backend"):
        constructor((operation,), circuit_backend="unknown")
