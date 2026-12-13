"""Check the bit certificates against every raw wire of small FP64 networks."""

from itertools import product

import numpy as np
import torch

from neural_vm.circuit import Circuit
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.kernel_bounds import binary_wires
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_ir import Function, Instruction, Limits, Module
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.wasm_neural import _add


def check_wires(graph, *domains):
    """Expose all hidden activations as readouts, including unproved wires."""
    inputs = [tuple(domain) for domain in domains] or [(0, 1)] * graph.inputs
    offsets, columns, weights, biases = [0], [], [], []
    for coefficients, bias in graph.nodes:
        for index, coefficient in sorted(coefficients.items()):
            columns.append(index)
            weights.append(coefficient)
        offsets.append(len(columns))
        biases.append(bias)
    proof = binary_wires(
        np.array([domain == (0, 1) for domain in inputs]),
        np.array(offsets),
        np.array(columns),
        np.array(weights, dtype=np.float64),
        np.array(biases, dtype=np.float64),
    )
    model = CompactCircuit(graph.compile(list(range(len(graph.depths)))))
    raw = model(torch.tensor(list(product(*inputs)), dtype=torch.float64)).numpy()
    assert proof.shape == (raw.shape[1],)
    assert proof.dtype == np.uint8
    assert np.isin(proof, [0, 1]).all()
    observed_bits = ((raw == 0) | (raw == 1)).all(axis=0)
    assert not (proof.astype(bool) & ~observed_bits).any()
    return proof, raw


def test_disjoint_carry_and_select_across_all_three_bit_inputs():
    graph = Circuit(8)
    sums, carry = _add(graph, [0, 1, 2], [3, 4, 5], 6)
    result = [graph.select(7, bit, i) for i, bit in enumerate(sums)]
    proof, raw = check_wires(graph)
    outputs = [*sums, carry, *result]
    assert proof[outputs].all()
    places = np.array([1, 2, 4])
    left, right = raw[:, :3] @ places, raw[:, 3:6] @ places
    expected = left + right + raw[:, 6]
    np.testing.assert_array_equal(raw[:, sums] @ places + 8 * raw[:, carry], expected)
    np.testing.assert_array_equal(raw[:, result] @ places, np.where(raw[:, 7], expected % 8, left))


def test_false_xor_and_partially_disjoint_sums_are_not_binary():
    graph = Circuit(3)
    a, b, c = 0, 1, 2
    ab, ac = graph.and_(a, b), graph.and_(a, c)
    xor = graph.linear((a, 1), (b, 1), (ab, -2))
    wrong_product = graph.linear((a, 1), (b, 1), (ac, -2))
    without_factor = graph.linear((a, 1), (b, 1), (ab, -1))
    selected = graph.select(a, b, c)
    overlapping = graph.total([selected, ac])
    other_overlap = graph.total([without_factor, ab])
    proof, raw = check_wires(graph)
    assert proof[[xor, selected]].all()
    misleading = [wrong_product, overlapping, other_overlap]
    assert (raw[:, misleading].max(axis=0) == 2).all()
    assert not proof[misleading].any()


def test_threshold_differences_require_adjacent_offsets_and_identical_source():
    graph = Circuit(3)
    total = graph.total([0, 1, 2])
    one = graph.linear((total, 1), bias=-1)
    two = graph.linear((total, 1), bias=-2)
    other = graph.linear((graph.total([1, 2]), 1), bias=-1)
    clipped = graph.linear((total, 1), (one, -1))
    middle = graph.linear((one, 1), (two, -1))
    gap = graph.linear((total, 1), (two, -1))
    unrelated = graph.linear((total, 1), (other, -1))
    proof, raw = check_wires(graph)
    assert proof[[clipped, middle]].all()
    assert (raw[:, [gap, unrelated]].max(axis=0) == 2).all()
    assert not proof[[gap, unrelated]].any()


def test_fractional_terms_unknown_scalars_and_inexact_sums_do_not_prove_bits():
    graph = Circuit(2)
    half = graph.linear((0, 0.5))
    fractional_bias = graph.linear((0, 1), bias=-0.5)
    clipped_scalar = graph.or_(1)
    unsafe = graph.linear((0, -(2**53)), bias=1)
    safe = graph.linear((0, -(2**53 - 1)), bias=1)
    proof, raw = check_wires(graph, (0, 1), (0, 0.5, 1, 2, 2**33))
    assert (raw[:, [half, fractional_bias, clipped_scalar]] == 0.5).any(axis=0).all()
    assert not proof[[1, half, fractional_bias, clipped_scalar, unsafe]].any()
    assert proof[safe]


def test_nonfinite_interval_with_finite_activations_uses_full_graph():
    module = Module((Function((), (), (), (Instruction("return"),)),), exports={"main": 0})
    model = compile_kernel_model(module, limits=Limits(2, 2, 1), circuit_backend="compact")
    graph = Circuit(model.transition.input_width)
    outputs = [graph.zero] * model.transition.output_width
    outputs[:14] = range(14)
    # Actual error field = 0. Its conservative upper bound overflows when scaled.
    outputs[4] = graph.linear((4, 1e308))
    model.transition = CompactCircuit(graph.compile(outputs))
    initial = model.initial_state()
    expected = model(initial)
    result = FusedRunner(model)(model, initial, 1)
    assert result.steps == 1
    for actual, reference in zip(result.state.tensors(), expected.tensors(), strict=True):
        assert torch.equal(actual, reference)
