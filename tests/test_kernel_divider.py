"""Recurrent divider correctness, bounded completion, and source-free restore."""

import random
from io import BytesIO

import pytest
import torch
import wasmtime

from neural_vm import circuit, kernel_divider
from neural_vm.kernel_divider import DividerLayout, KernelDivider


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module", params=(32, 64))
def model(request):
    return KernelDivider(request.param)


def bits(value, width):
    return [(value >> bit) & 1 for bit in range(width)]


def signed(value, width):
    return value - (1 << width) if value & (1 << (width - 1)) else value


def oracle(row, width):
    left, right, signed_flag, remainder_flag = row
    mask = (1 << width) - 1
    a, b = (signed(left, width), signed(right, width)) if signed_flag else (left, right)
    zero = right == 0
    overflow = signed_flag and not remainder_flag and a == -(1 << (width - 1)) and b == -1
    if zero or overflow:
        result = 0
    else:
        quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        result = a - quotient * b if remainder_flag else quotient
    return result & mask, [int(zero), int(overflow)]


def start(model, rows):
    width = model.layout.width
    inputs = torch.tensor(
        [bits(a, width) + bits(b, width) + [s, r] for a, b, s, r in rows], dtype=torch.float64
    )
    return model.start(
        inputs[:, :width], inputs[:, width : 2 * width], inputs[:, -2:-1], inputs[:, -1:]
    )


def run_checked(model, rows):
    width = model.layout.width
    expected = [oracle(row, width) for row in rows]
    faults = torch.tensor([fault for _, fault in expected], dtype=torch.float64)
    faulted = torch.tensor([[int(any(fault))] for _, fault in expected], dtype=torch.float64)
    state = start(model, rows)
    assert torch.equal(state[:, model.layout.done], faulted)
    assert torch.equal(state[:, model.layout.faults], faults)
    for step in range(1, width + 1):
        state = model(state)
        assert torch.equal(state[:, model.layout.faults], faults)
        assert torch.equal(
            state[:, model.layout.done], torch.ones_like(faulted) if step == width else faulted
        )
        if step < width:
            assert torch.count_nonzero(state[:, model.layout.result]) == 0
    wanted = torch.tensor([bits(result, width) for result, _ in expected], dtype=torch.float64)
    assert torch.equal(state[:, model.layout.result], wanted)
    assert torch.count_nonzero(state[:, model.layout.remaining]) == 0
    assert torch.equal(model(state), state)
    assert torch.equal(model(model(state)), state)
    return state


def directed_rows(width):
    mask = (1 << width) - 1
    boundary = [
        0,
        1,
        2,
        3,
        7,
        mask,
        mask - 1,
        1 << (width - 1),
        (1 << (width - 1)) - 1,
        (1 << min(53, width - 1)) + 1,
    ]
    pairs = [(a, b) for a in boundary for b in boundary]
    rng = random.Random(8008 + width)
    pairs.extend((rng.getrandbits(width), rng.getrandbits(width)) for _ in range(64))
    return [(a, b, s, r) for a, b in pairs for s in (0, 1) for r in (0, 1)]


def test_directed_and_seeded_cases_match_integer_oracle_and_wasmtime(model):
    width = model.layout.width
    rows = directed_rows(width)
    functions = [
        f'(func (export "{name}") (param i{width} i{width}) (result i{width}) '
        f"local.get 0 local.get 1 i{width}.{name})"
        for name in ("div_u", "div_s", "rem_u", "rem_s")
    ]
    store = wasmtime.Store()
    module = wasmtime.Module(
        store.engine, bytes(wasmtime.wat2wasm("(module " + " ".join(functions) + ")"))
    )
    exports = wasmtime.Instance(store, module, []).exports(store)
    for row in rows:
        a, b, s, r = row
        result, faults = oracle(row, width)
        name = ("rem" if r else "div") + ("_s" if s else "_u")
        if any(faults):
            with pytest.raises(wasmtime.Trap) as trapped:
                exports[name](store, signed(a, width), signed(b, width))
            expected_trap = (
                wasmtime.TrapCode.INTEGER_DIVISION_BY_ZERO
                if faults[0]
                else wasmtime.TrapCode.INTEGER_OVERFLOW
            )
            assert trapped.value.trap_code == expected_trap
        else:
            assert (
                exports[name](store, signed(a, width), signed(b, width)) & ((1 << width) - 1)
                == result
            )
    with torch.inference_mode():
        for index in range(0, len(rows), 32):
            run_checked(model, rows[index : index + 32])
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_exhaustive_signed_four_bit_operand_domain_in_all_modes(model):
    width = model.layout.width
    mask = (1 << width) - 1
    values = [value & mask for value in range(-8, 8)]
    rows = [(a, b, s, r) for a in values for b in values for s in (0, 1) for r in (0, 1)]
    with torch.inference_mode():
        for index in range(0, len(rows), 32):
            run_checked(model, rows[index : index + 32])


def expected_initial(row, width):
    a, b, s, r = row
    _, faults = oracle(row, width)
    negative_a = s and bool(a & (1 << (width - 1)))
    negative_b = s and bool(b & (1 << (width - 1)))
    return {
        "quotient": abs(signed(a, width)) if s else a,
        "remainder": 0,
        "divisor": abs(signed(b, width)) if s else b,
        "result": 0,
        "remaining": 0 if any(faults) else width,
        "quotient_negative": int(negative_a != negative_b),
        "remainder_negative": int(negative_a),
        "remainder_mode": r,
        "divide_by_zero": faults[0],
        "overflow": faults[1],
        "done": int(any(faults)),
    }


def expected_transition(previous, width):
    state = previous.copy()
    if state["done"]:
        return state
    mask = (1 << width) - 1
    candidate = 2 * state["remainder"] + (state["quotient"] >> (width - 1))
    enough = candidate >= state["divisor"]
    state["remainder"] = candidate - state["divisor"] if enough else candidate
    state["quotient"] = ((state["quotient"] << 1) | int(enough)) & mask
    state["remaining"] -= 1
    if state["remaining"] == 0:
        field = "remainder" if state["remainder_mode"] else "quotient"
        state["result"] = (-state[field] if state[field + "_negative"] else state[field]) & mask
        state["done"] = 1
    return state


def raw_expected(rows, layout):
    result = []
    for row in rows:
        raw = [0] * layout.state_width
        for field, value in row.items():
            location = getattr(layout, field)
            raw[location] = bits(value, location.stop - location.start)
        result.append(raw)
    return torch.tensor(result, dtype=torch.float64)


def test_every_microstep_matches_independent_integer_state(model):
    width = model.layout.width
    mask = (1 << width) - 1
    pairs = [(0, 0), (1, 0), (mask, 7), (mask - 8, mask - 2), (1 << (width - 1), mask)]
    rng = random.Random(9600 + width)
    pairs.extend((rng.getrandbits(width), rng.getrandbits(width)) for _ in range(8))
    rows = [(a, b, s, r) for a, b in pairs for s in (0, 1) for r in (0, 1)]
    expected = [expected_initial(row, width) for row in rows]
    with torch.inference_mode():
        state = start(model, rows)
        assert torch.equal(state, raw_expected(expected, model.layout))
        for _ in range(width + 2):
            expected = [expected_transition(row, width) for row in expected]
            state = model(state)
            assert torch.equal(state, raw_expected(expected, model.layout))


def test_saved_weights_and_mid_operation_state_resume_without_builders(model, monkeypatch):
    width = model.layout.width
    rows = [((1 << width) - 99, 7, 0, 0), ((1 << width) - 47, 5, 1, 1)]
    state = start(model, rows)
    for _ in range(width // 2):
        state = model(state)
    stream = BytesIO()
    torch.save({"model": model.tensor_payload(), "state": state}, stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restore or inference invoked a circuit builder")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(kernel_divider, "_build_initialization", forbidden)
    monkeypatch.setattr(kernel_divider, "_build_transition", forbidden)
    restored = KernelDivider.from_payload(saved["model"])
    state = saved["state"]
    for _ in range(width // 2):
        state = restored(state)
    expected = torch.tensor(
        [bits(oracle(row, width)[0], width) for row in rows], dtype=torch.float64
    )
    assert torch.equal(state[:, restored.layout.result], expected)
    assert torch.equal(state[:, restored.layout.done], torch.ones((2, 1), dtype=torch.float64))
    run_checked(restored, rows)


@pytest.mark.parametrize("width", (0, 8, 16, 33, 128, True))
def test_unsupported_width_is_rejected(width):
    with pytest.raises(ValueError, match="32 or 64"):
        KernelDivider(width)


def test_layout_is_contiguous_and_stable(model):
    layout = DividerLayout(model.layout.width)
    positions = [
        getattr(layout, field)
        for field in (
            "quotient",
            "remainder",
            "divisor",
            "result",
            "remaining",
            "quotient_negative",
            "remainder_negative",
            "remainder_mode",
            "divide_by_zero",
            "overflow",
            "done",
        )
    ]
    assert positions[0].start == 0
    assert all(a.stop == b.start for a, b in zip(positions, positions[1:], strict=False))
    assert positions[-1].stop == layout.state_width
    assert layout.faults.start == layout.divide_by_zero.start
    assert layout.faults.stop == layout.overflow.stop


def test_restore_rejects_mismatched_metadata(model):
    payload = model.tensor_payload()
    payload["format"] = "different-format"
    with pytest.raises(ValueError, match="format"):
        KernelDivider.from_payload(payload)
    payload = model.tensor_payload()
    payload["width"] = 64 if model.layout.width == 32 else 32
    with pytest.raises(ValueError, match="dimensions"):
        KernelDivider.from_payload(payload)
