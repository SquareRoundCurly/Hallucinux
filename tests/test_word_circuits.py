"""Exact integer circuits agree with Python arithmetic and independent Wasm."""

import random
from io import BytesIO

import pytest
import torch
import wasmtime

from neural_vm import circuit, word_circuits
from neural_vm.circuit import CompiledCircuit
from neural_vm.word_circuits import (
    BINARY_OPERATIONS,
    DIVISION_OPERATIONS,
    UNARY_OPERATIONS,
    build_word_circuit,
    word_signature,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value, width):
    return [(value >> bit) & 1 for bit in range(width)]


def signed(value, width):
    return value - (1 << width) if value & (1 << (width - 1)) else value


def reference(operation, width, left, right=0):
    mask = (1 << width) - 1
    a, b = signed(left, width), signed(right, width)
    shift = right & (width - 1)
    faults = []
    if operation == "add":
        result = left + right
    elif operation == "sub":
        result = left - right
    elif operation == "mul":
        result = left * right
    elif operation == "and":
        result = left & right
    elif operation == "or":
        result = left | right
    elif operation == "xor":
        result = left ^ right
    elif operation == "eq":
        result = int(left == right)
    elif operation == "ne":
        result = int(left != right)
    elif operation == "eqz":
        result = int(left == 0)
    elif operation[:2] in ("lt", "le", "gt", "ge"):
        x, y = (a, b) if operation.endswith("_s") else (left, right)
        result = int({"lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y}[operation[:2]])
    elif operation == "shl":
        result = left << shift
    elif operation == "shr_u":
        result = left >> shift
    elif operation == "shr_s":
        result = a >> shift
    elif operation == "rotl":
        result = (left << shift) | (left >> ((width - shift) % width))
    elif operation == "rotr":
        result = (left >> shift) | (left << ((width - shift) % width))
    elif operation == "clz":
        result = width - left.bit_length()
    elif operation == "ctz":
        result = (left & -left).bit_length() - 1 if left else width
    elif operation == "popcnt":
        result = left.bit_count()
    elif operation == "wrap_i64":
        result = left
    elif operation == "extend_i32_u":
        result = left
    elif operation == "extend_i32_s":
        result = signed(left, 32)
    elif operation.startswith("extend"):
        narrow = int(operation.removeprefix("extend").removesuffix("_s"))
        result = signed(left & ((1 << narrow) - 1), narrow)
    elif operation in DIVISION_OPERATIONS:
        zero = right == 0
        overflow = operation == "div_s" and a == -(1 << (width - 1)) and b == -1
        faults = [int(zero), int(overflow)]
        if zero or overflow:
            result = 0
        elif operation.endswith("_u"):
            result = left // right if operation.startswith("div") else left % right
        else:
            quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
            result = quotient if operation.startswith("div") else a - quotient * b
    else:
        raise AssertionError(operation)
    return result & mask, faults


def cases(operation, width):
    input_width, _ = word_signature(operation, width)
    unary_width = input_width if operation in UNARY_OPERATIONS else width
    mask = (1 << unary_width) - 1
    boundary = [
        0,
        1,
        2,
        3,
        7,
        mask,
        mask - 1,
        1 << (unary_width - 1),
        (1 << (unary_width - 1)) - 1,
        (1 << min(53, unary_width - 1)) + 1,
    ]
    rng = random.Random(8008 + width)
    if operation in UNARY_OPERATIONS:
        values = boundary + [1 << bit for bit in range(unary_width)]
        values += [rng.getrandbits(unary_width) for _ in range(24)]
        return [(value,) for value in values]
    rows = [(a, b) for a in boundary for b in boundary]
    rows += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(24)]
    if operation in ("shl", "shr_u", "shr_s", "rotl", "rotr"):
        rows += [(0xA5A5A5A5A5A5A5A5 & mask, shift) for shift in range(2 * width + 1)]
    return rows


def native_function(operation, width):
    input_width, _ = word_signature(operation, width)
    params = [width, width] if operation in BINARY_OPERATIONS else [input_width]
    # Wasm comparisons return i32 while this circuit zero-extends to the word width.
    result_width = (
        32
        if operation in ("eqz", "eq", "ne") or operation[:2] in ("lt", "le", "gt", "ge")
        else width
    )
    wat = (
        '(module (func (export "main") '
        + " ".join(f"(param i{bits})" for bits in params)
        + f" (result i{result_width}) "
        + " ".join(f"local.get {index}" for index in range(len(params)))
        + f" i{width}.{operation}))"
    )
    store = wasmtime.Store()
    module = wasmtime.Module(store.engine, bytes(wasmtime.wat2wasm(wat)))
    function = wasmtime.Instance(store, module, []).exports(store)["main"]
    return store, function, params


OPERATIONS = [
    (operation, width)
    for width in (32, 64)
    for operation in sorted(BINARY_OPERATIONS | UNARY_OPERATIONS)
    if not (width == 32 and operation in ("extend32_s", "extend_i32_s", "extend_i32_u"))
    and not (width == 64 and operation == "wrap_i64")
]


@pytest.mark.parametrize("operation,width", OPERATIONS)
def test_operations_match_exact_reference_and_wasmtime(operation, width):
    rows = cases(operation, width)
    model = build_word_circuit(operation, width)
    store, function, input_widths = native_function(operation, width)
    inputs = torch.tensor(
        [
            sum((bits(value, count) for value, count in zip(row, input_widths, strict=True)), [])
            for row in rows
        ],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        # Deep restoring-division circuits have a large residual. Small batches
        # keep that state cache-sized instead of repeatedly copying a huge batch.
        batch_size = 4 if operation in DIVISION_OPERATIONS else 64
        actual = torch.cat([model(batch) for batch in inputs.split(batch_size)])
    expected = []
    for row in rows:
        result, faults = reference(operation, width, *row)
        expected.append(bits(result, width) + faults)
        parameters = [signed(value, count) for value, count in zip(row, input_widths, strict=True)]
        if any(faults):
            with pytest.raises(wasmtime.Trap) as trapped:
                function(store, *parameters)
            wanted = (
                wasmtime.TrapCode.INTEGER_DIVISION_BY_ZERO
                if faults[0]
                else wasmtime.TrapCode.INTEGER_OVERFLOW
            )
            assert trapped.value.trap_code == wanted
        else:
            assert function(store, *parameters) & ((1 << width) - 1) == result
    assert torch.equal(actual, torch.tensor(expected, dtype=torch.float64))
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_saved_weights_restore_without_arithmetic_construction(monkeypatch):
    model = build_word_circuit("shr_s", 64)
    stream = BytesIO()
    torch.save(
        {
            "input_width": model.input_width,
            "layers": [
                (layer.incoming.detach(), layer.bias.detach(), layer.outgoing.detach())
                for layer in model.layers
            ],
            "readout": model.readout.detach(),
        },
        stream,
    )
    stream.seek(0)
    payload = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restoration invoked an arithmetic builder")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(word_circuits, "emit_word_operation", forbidden)
    restored = CompiledCircuit.from_tensors(**payload)
    value = (1 << 64) - 123
    inputs = torch.tensor([bits(value, 64) + bits(5, 64)], dtype=torch.float64)
    expected = torch.tensor([bits(-4, 64)], dtype=torch.float64)
    assert torch.equal(restored(inputs), expected)


@pytest.mark.parametrize(
    "operation,width",
    [
        ("add", 8),
        ("add", True),
        ("unknown", 64),
        ("wrap_i64", 64),
        ("extend_i32_u", 32),
        ("extend32_s", 32),
    ],
)
def test_invalid_construction_is_rejected(operation, width):
    with pytest.raises(ValueError):
        build_word_circuit(operation, width)


def test_word_graph_embedding_checks_wire_count():
    with pytest.raises(ValueError, match="requires 128"):
        word_circuits.emit_word_operation(circuit.Circuit(64), "add", 64, list(range(64)))
