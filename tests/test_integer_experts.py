"""Selected exact integer experts preserve routing, faults and checkpoint state."""

from io import BytesIO

import pytest
import torch

from neural_vm import circuit, integer_experts
from neural_vm.float_experts import FixedWireCircuit
from neural_vm.integer_experts import DEFAULT_OPERATIONS, IntegerExperts


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value):
    return [(value >> bit) & 1 for bit in range(64)]


def signed(value, width):
    return value - (1 << width) if value & (1 << (width - 1)) else value


def expected(operation, width, left, right):
    mask = (1 << width) - 1
    if operation == "mul":
        return bits((left * right) & mask) + [0, 0]
    zero = right == 0
    overflow = operation == "div_s" and left == 1 << (width - 1) and right == mask
    if zero or overflow:
        result = 0
    elif operation.endswith("_s"):
        a, b = signed(left, width), signed(right, width)
        quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        result = a - quotient * b if operation.startswith("rem") else quotient
    else:
        result = left % right if operation.startswith("rem") else left // right
    return bits(result & mask) + [int(zero), int(overflow)]


@pytest.mark.parametrize("full_operation", sorted(DEFAULT_OPERATIONS))
def test_each_default_expert_matches_integer_results_and_faults(full_operation):
    kind, operation = full_operation.split(".")
    width = int(kind[1:])
    mask = (1 << width) - 1
    rows = [
        (0, 0),
        (1, 0),
        (mask, 3),
        (1 << (width - 1), mask),
        (mask - 20, 7),
        (((1 << 53) + 1) & mask, 17),
        (12, 3),
    ]
    model = IntegerExperts(("nop", full_operation), conditional=False)
    with torch.inference_mode():
        for left, right in rows:
            result = model(
                torch.tensor([2], dtype=torch.float64),
                torch.tensor([bits(left)], dtype=torch.float64),
                torch.tensor([bits(right)], dtype=torch.float64),
            )
            assert torch.equal(
                result, torch.tensor([expected(operation, width, left, right)], dtype=torch.float64)
            )
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("conditional", (False, True))
def test_mixed_batch_routing_faults_remainder_exception_and_inactive_skipping(conditional):
    operations = ("nop", "i32.mul", "i64.div_s", "i64.rem_s", "i32.div_u")
    model = IntegerExperts(operations, conditional=conditional)
    opcode = torch.tensor([1, 2, 3, 4, 5], dtype=torch.float64)
    left = torch.tensor(
        [bits(value) for value in (0, 0xFFFFFFFF, 1 << 63, 1 << 63, 7)], dtype=torch.float64
    )
    right = torch.tensor(
        [bits(value) for value in (0, 2, (1 << 64) - 1, (1 << 64) - 1, 0)], dtype=torch.float64
    )
    wanted = torch.tensor(
        [
            bits(0) + [0, 0],
            bits(0xFFFFFFFE) + [0, 0],
            bits(0) + [0, 1],
            bits(0) + [0, 0],
            bits(0) + [1, 0],
        ],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        assert torch.equal(model(opcode, left, right), wanted)
        inactive = torch.ones(5, dtype=torch.float64)
        if conditional:
            # Warm the exact input tensor category before profiling. Tensors
            # created inside inference_mode have distinct Dynamo guards; a
            # first capture visits both branches even when execution skips one.
            assert torch.count_nonzero(model(inactive, left, right)) == 0
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU]
            ) as profile:
                result = model(inactive, left, right)
            names = {event.key for event in profile.key_averages()}
            assert "aten::index_select" not in names
            assert "aten::scatter_add" not in names
        else:
            result = model(inactive, left, right)
        assert torch.count_nonzero(result) == 0


def test_explicit_unary_selection_uses_right_and_preserves_extension_bits():
    model = IntegerExperts(
        ("i32.add", "i32.clz", "i64.extend_i32_s"),
        conditional=False,
        select_operations=("i32.clz", "i64.extend_i32_s"),
    )
    left = torch.ones((2, 64), dtype=torch.float64)
    right = torch.tensor([bits(1), bits(0xFFFFFFFF)], dtype=torch.float64)
    result = model(torch.tensor([2, 3], dtype=torch.float64), left, right)
    wanted = torch.tensor([bits(31) + [0, 0], bits((1 << 64) - 1) + [0, 0]], dtype=torch.float64)
    assert torch.equal(result, wanted)


def test_payload_restore_works_without_integer_or_fixed_wire_builders(monkeypatch):
    model = IntegerExperts(("nop", "i32.mul"), conditional=True)
    stream = BytesIO()
    torch.save(model.tensor_payload(), stream)
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restore or runtime called an integer expert builder")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(integer_experts, "build_word_circuit", forbidden)
    monkeypatch.setattr(FixedWireCircuit, "__init__", forbidden)
    monkeypatch.setattr(IntegerExperts, "__init__", forbidden)
    restored = IntegerExperts.from_payload(payload)
    with torch.inference_mode():
        result = restored(
            torch.tensor([2], dtype=torch.float64),
            torch.tensor([bits(0xFFFFFFFF)], dtype=torch.float64),
            torch.tensor([bits(2)], dtype=torch.float64),
        )
    assert torch.equal(result, torch.tensor([bits(0xFFFFFFFE) + [0, 0]], dtype=torch.float64))
    assert restored.select_operations == DEFAULT_OPERATIONS
    assert any("sources" in name for name, _ in restored.named_buffers())


def test_unselected_and_noninteger_operations_produce_zero_payload():
    model = IntegerExperts(("i32.add", "f64.div", "i64.mul"), select_operations=())
    values = torch.ones((2, 64), dtype=torch.float64)
    assert len(model.experts) == 0
    assert (
        torch.count_nonzero(model(torch.tensor([1, 3], dtype=torch.float64), values, values)) == 0
    )
    restored = IntegerExperts.from_payload(model.tensor_payload())
    assert restored.select_operations == frozenset()


@pytest.mark.parametrize("selection", (("mul",), ("f64.div",), ("i64.sqrt",)))
def test_invalid_selection_is_rejected(selection):
    with pytest.raises(ValueError):
        IntegerExperts(("i32.mul",), select_operations=selection)


def test_payload_validates_selection_and_opcode_bindings():
    model = IntegerExperts(("nop", "i32.mul"), conditional=False)
    payload = model.tensor_payload()
    payload["experts"][0]["opcode"] = torch.tensor(1.0, dtype=torch.float64)
    with pytest.raises(ValueError, match="opcode"):
        IntegerExperts.from_payload(payload)
    payload = model.tensor_payload()
    payload["select_operations"] = []
    with pytest.raises(ValueError, match="list"):
        IntegerExperts.from_payload(payload)
