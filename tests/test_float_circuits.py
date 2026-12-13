"""Frozen IEEE circuits compared with Wasmtime through integer reinterpretation."""

import random
from io import BytesIO

import pytest
import torch
import wasmtime

from neural_vm import circuit, float_circuits
from neural_vm.circuit import CompiledCircuit
from neural_vm.float_circuits import (
    ARITHMETIC,
    COMPARISONS,
    build_float_circuit,
    float_signature,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value, width):
    return [(value >> bit) & 1 for bit in range(width)]


def geometry(width):
    return (23, 8, 127) if width == 32 else (52, 11, 1023)


def is_nan(value, width):
    fraction, exponent, _ = geometry(width)
    return (value >> fraction) & ((1 << exponent) - 1) == (1 << exponent) - 1 and bool(
        value & ((1 << fraction) - 1)
    )


def canonical_nan(width):
    fraction, exponent, _ = geometry(width)
    return (((1 << exponent) - 1) << fraction) | (1 << (fraction - 1))


def boundary(width):
    fraction, exponent, bias = geometry(width)
    fraction_mask = (1 << fraction) - 1
    positive = [
        0,
        1,
        2,
        fraction_mask,
        1 << fraction,
        (1 << fraction) + 1,
        bias << fraction,
        (bias << fraction) + 1,
        (((1 << exponent) - 2) << fraction) | fraction_mask,
        ((1 << exponent) - 1) << fraction,
        canonical_nan(width),
        (((1 << exponent) - 1) << fraction) | 1,
    ]
    return positive + [value | (1 << (width - 1)) for value in positive]


def native_function(operation, width):
    incoming, outgoing = float_signature(operation, width)
    if operation == "promote_f32":
        parameter_widths = [32]
    elif operation == "demote_f64":
        parameter_widths = [64]
    else:
        parameter_widths = [width] * (incoming // width)
    body = " ".join(
        f"local.get {index} f{size}.reinterpret_i{size}"
        for index, size in enumerate(parameter_widths)
    )
    if operation not in float_circuits.IDENTITIES:
        body += f" f{width}.{operation}"
    if operation not in COMPARISONS:
        body += f" i{outgoing}.reinterpret_f{outgoing}"
    wat = (
        '(module (func (export "main") '
        + " ".join(f"(param i{size})" for size in parameter_widths)
        + f" (result i{outgoing}) {body}))"
    )
    store = wasmtime.Store()
    module = wasmtime.Module(store.engine, bytes(wasmtime.wat2wasm(wat)))
    function = wasmtime.Instance(store, module, []).exports(store)["main"]
    return store, function, parameter_widths


def verify(operation, width, rows, batch_size=32):
    model = build_float_circuit(operation, width)
    _, outgoing = float_signature(operation, width)
    store, function, sizes = native_function(operation, width)
    expected = []
    for row in rows:
        raw = function(store, *row) & ((1 << outgoing) - 1)
        if operation in ARITHMETIC | float_circuits.CONVERSIONS and is_nan(raw, outgoing):
            raw = canonical_nan(outgoing)
        expected.append(bits(raw, outgoing))
    inputs = torch.tensor(
        [
            sum((bits(value, size) for value, size in zip(row, sizes, strict=True)), [])
            for row in rows
        ],
        dtype=torch.float64,
    )
    with torch.inference_mode():
        actual = torch.cat([model(batch) for batch in inputs.split(batch_size)])
    wanted = torch.tensor(expected, dtype=torch.float64)
    if not torch.equal(actual, wanted):
        mismatch = torch.nonzero(torch.any(actual != wanted, dim=1))[0, 0].item()
        got = sum(int(bit) << index for index, bit in enumerate(actual[mismatch].tolist()))
        want = sum(int(bit) << index for index, bit in enumerate(wanted[mismatch].tolist()))
        pytest.fail(f"{operation} f{width} inputs={rows[mismatch]} got={got:#x} expected={want:#x}")
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("width", (32, 64))
@pytest.mark.parametrize(
    "operation", ("abs", "neg", "copysign", "reinterpret", "eq", "ne", "lt", "le", "gt", "ge")
)
def test_sign_identity_and_comparisons_cover_nans_signed_zero_and_order(operation, width):
    values = boundary(width)
    rng = random.Random(8018 + width)
    if operation == "copysign" or operation in COMPARISONS:
        rows = [(a, b) for a in values for b in values]
        rows += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(64)]
    else:
        rows = [(value,) for value in values] + [(rng.getrandbits(width),) for _ in range(64)]
    verify(operation, width, rows)


def test_promote_every_exponent_and_each_subnormal_leading_bit():
    values = boundary(32)
    for exponent in range(256):
        for fraction in (0, 1, (1 << 23) - 1):
            for sign in (0, 1):
                values.append((sign << 31) | (exponent << 23) | fraction)
    for bit in range(23):
        values.extend((1 << bit, (1 << bit) - 1, (1 << bit) + 1))
    rng = random.Random(8038)
    values += [rng.getrandbits(32) for _ in range(256)]
    verify("promote_f32", 64, [(value,) for value in values], batch_size=64)


def test_demote_every_exponent_ties_subnormals_and_overflow():
    values = boundary(64)
    for exponent in range(2048):
        for fraction in (0, (1 << 52) - 1):
            values.append((exponent << 52) | fraction)
    for exponent in range(872, 1152):
        drop = 926 - exponent if exponent < 897 else 29
        for mantissa_high in (0, 1 << min(51, drop), (1 << 52) - (1 << min(52, drop))):
            for low in ((1 << (drop - 1)) - 1, 1 << (drop - 1), (1 << (drop - 1)) + 1):
                fraction = (mantissa_high + low) & ((1 << 52) - 1)
                for sign in (0, 1):
                    values.append((sign << 63) | (exponent << 52) | fraction)
    rng = random.Random(8048)
    values += [rng.getrandbits(64) for _ in range(256)]
    verify("demote_f64", 32, [(value,) for value in values], batch_size=32)


@pytest.mark.parametrize("width", (32, 64))
@pytest.mark.parametrize("operation", ("add", "sub", "mul"))
def test_arithmetic_matches_ieee_bits_for_boundaries_cancellation_and_seeded_values(
    operation, width
):
    values = boundary(width)
    rng = random.Random(8058 + width)
    rows = [(a, b) for a in values for b in values]
    rows += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(64)]
    fraction, _, bias = geometry(width)
    one = bias << fraction
    half_ulp = (bias - fraction - 1) << fraction
    rows += [
        (one, half_ulp),
        (one + 1, half_ulp),
        (one + 2, half_ulp),
        (one, half_ulp + 1),
        (one, half_ulp - 1),
        ((1 << fraction), (1 << fraction) - 1),
    ]
    verify(operation, width, rows, batch_size=1 if width == 64 else 4)


@pytest.mark.parametrize("width", (32, 64))
def test_division_exact_rounding_subnormals_and_special_values(width):
    values = boundary(width)
    rng = random.Random(8068 + width)
    rows = [(a, b) for a in values for b in values]
    rows += [(rng.getrandbits(width), rng.getrandbits(width)) for _ in range(96)]
    fraction, _, bias = geometry(width)
    for exponent in (1, 2, bias - 1, bias, 2 * bias - 1):
        for increment in range(1, 9):
            rows.append(((exponent << fraction) | increment, (bias << fraction) | increment))
    verify("div", width, rows, batch_size=1)


@pytest.mark.parametrize("width", (32, 64))
def test_square_root_exact_rounding_subnormals_and_special_values(width):
    values = boundary(width)
    fraction, exponent_bits, bias = geometry(width)
    for bit in range(fraction):
        values.extend((1 << bit, (1 << bit) - 1, (1 << bit) + 1))
    for exponent in (0, 1, 2, bias - 2, bias - 1, bias, bias + 1, 2 * bias - 1, 2 * bias):
        values.extend((exponent << fraction) | tail for tail in (0, 1, (1 << fraction) - 1))
    rng = random.Random(8078 + width)
    values.extend(rng.getrandbits(width) for _ in range(128))
    # Powers of four are exact square roots; their immediate neighbors probe rounding.
    for exponent in range(1, (1 << exponent_bits) - 1, 17):
        value = exponent << fraction
        values.extend((value - 1, value, value + 1))
    verify("sqrt", width, [(value,) for value in values], batch_size=1)


def test_saved_conversion_restores_without_float_or_circuit_builders(monkeypatch):
    model = build_float_circuit("demote_f64", 32)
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
        raise AssertionError("restore or runtime called a float constructor")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(float_circuits, "emit_float_operation", forbidden)
    restored = CompiledCircuit.from_tensors(**payload)
    inputs = torch.tensor(
        [bits(0x3FF0000010000000, 64), bits(0x3FF0000030000000, 64)], dtype=torch.float64
    )
    wanted = torch.tensor([bits(0x3F800000, 32), bits(0x3F800002, 32)], dtype=torch.float64)
    assert torch.equal(restored(inputs), wanted)


@pytest.mark.parametrize(
    "operation,width",
    (
        ("sin", 64),
        ("floor", 32),
        ("abs", 16),
        ("add", True),
        ("promote_f32", 32),
        ("demote_f64", 64),
        ("reinterpret_i32", 64),
    ),
)
def test_unsupported_or_mismatched_requests_fail_at_construction(operation, width):
    with pytest.raises(ValueError):
        build_float_circuit(operation, width)


def test_float_embedding_checks_layout():
    with pytest.raises(ValueError, match="requires 128"):
        float_circuits.emit_float_operation(circuit.Circuit(64), "add", 64, list(range(64)))
