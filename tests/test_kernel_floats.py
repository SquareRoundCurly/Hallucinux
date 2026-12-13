"""Raw IEEE values through the independent oracle, frontend and frozen CPU."""

import random

import pytest
import torch
import wasmtime
from test_kernel_neural_review import compare

from neural_vm import kernel_float_reference, kernel_neural
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import KernelCompileError, compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession, load_kernel_session, save_kernel_session
from neural_vm.kernel_ir import KINDS, Limits, Value, width
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_reference import ReferenceSession

LIMITS = Limits(call_depth=5, operand_values=12, locals_per_frame=8)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def signature(kind, operation):
    if operation == "promote_f32":
        return ("f32",), "f64"
    if operation == "demote_f64":
        return ("f64",), "f32"
    if operation in ("eq", "ne", "lt", "le", "gt", "ge"):
        return (kind, kind), "i32"
    return (kind,) * (2 if operation in kernel_float_reference.BINARY else 1), kind


def source_for(kind, operation):
    parameters, result = signature(kind, operation)
    arguments = " ".join(f"local.get {i}" for i in range(len(parameters)))
    conversions = " ".join(
        f"local.get {i} {parameter}.reinterpret_i{width(parameter)}"
        for i, parameter in enumerate(parameters)
    )
    final = f"i{width(result)}.reinterpret_{result}" if result.startswith("f") else ""
    return f"""(module
      (func $op (export "main") (param {" ".join(parameters)}) (result {result})
        {arguments} {kind}.{operation})
      (func (export "raw") (param {" ".join("i" + p[1:] for p in parameters)})
        (result i{width(result)}) {conversions} call $op {final}))"""


def nan(bits, count):
    fraction, exponent = (23, 8) if count == 32 else (52, 11)
    return (
        bits & ((1 << fraction) - 1) != 0
        and bits >> fraction & ((1 << exponent) - 1) == (1 << exponent) - 1
    )


def directed(count):
    fraction, exponent, bias = (23, 8, 127) if count == 32 else (52, 11, 1023)
    sign = 1 << (count - 1)
    infinity = ((1 << exponent) - 1) << fraction
    one = bias << fraction
    return [
        0,
        sign,
        1,
        sign | 1,
        (1 << fraction) - 1,
        1 << fraction,
        one - 1,
        one,
        one + 1,
        one + (1 << (fraction - 1)),
        sign | one,
        infinity - 1,
        infinity,
        sign | infinity,
        infinity | 1,
        infinity | (1 << (fraction - 1)),
    ]


@pytest.mark.parametrize("kind", ["f32", "f64"])
@pytest.mark.parametrize(
    "operation", sorted(kernel_float_reference.BINARY | {"abs", "neg", "sqrt"})
)
def test_fraction_oracle_rounding_and_special_values_match_wasmtime(kind, operation):
    source = source_for(kind, operation)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, source), []).exports(store)[
        "raw"
    ]
    parameters, result_kind = signature(kind, operation)
    values = directed(width(kind))
    rows = (
        [(value,) for value in values]
        if len(parameters) == 1
        else [(a, b) for a in values for b in values]
    )
    rng = random.Random(10008 + width(kind))
    rows += [
        tuple(rng.getrandbits(width(parameter)) for parameter in parameters) for _ in range(32)
    ]
    for row in rows:
        actual = kernel_float_reference.operation(
            operation, kind, [Value(p, v) for p, v in zip(parameters, row, strict=True)]
        )
        expected = native(
            store, *(Value("i" + p[1:], v).signed for p, v in zip(parameters, row, strict=True))
        ) & ((1 << width(result_kind)) - 1)
        if (
            result_kind.startswith("f")
            and nan(expected, width(result_kind))
            and operation not in ("abs", "neg", "copysign")
        ):
            assert nan(actual.bits, width(result_kind))
        else:
            assert actual.bits == expected


@pytest.mark.parametrize("kind, operation", [("f64", "promote_f32"), ("f32", "demote_f64")])
def test_fraction_conversion_oracle_matches_wasmtime(kind, operation):
    parameters, result_kind = signature(kind, operation)
    source_kind = parameters[0]
    store = wasmtime.Store()
    native = wasmtime.Instance(
        store, wasmtime.Module(store.engine, source_for(kind, operation)), []
    ).exports(store)["raw"]
    rng = random.Random(8008)
    for bits in directed(width(source_kind)) + [
        rng.getrandbits(width(source_kind)) for _ in range(100)
    ]:
        actual = kernel_float_reference.operation(operation, kind, [Value(source_kind, bits)])
        expected = native(store, Value("i" + source_kind[1:], bits).signed) & (
            (1 << width(result_kind)) - 1
        )
        assert (
            nan(actual.bits, width(kind)) if nan(expected, width(kind)) else actual.bits == expected
        )


@pytest.mark.parametrize(
    "kind, operation",
    [
        ("f32", "div"),
        ("f32", "sqrt"),
        ("f32", "lt"),
        ("f32", "demote_f64"),
        ("f64", "add"),
        ("f64", "sub"),
        ("f64", "mul"),
        ("f64", "div"),
        ("f64", "sqrt"),
        ("f64", "eq"),
        ("f64", "gt"),
        ("f64", "promote_f32"),
        ("f64", "neg"),
        ("f32", "copysign"),
    ],
)
def test_floating_cpu_transitions_match_independent_exact_reference(kind, operation):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source_for(kind, operation))))
    model = compile_kernel_model(module, limits=LIMITS)
    parameters, _ = signature(kind, operation)
    inputs = [directed(width(p)) for p in parameters]
    if len(inputs) == 1:
        rows = [(inputs[0][i],) for i in (0, 1, 2, 7, 9, 10, 12, 14)]
    else:
        rows = [
            (inputs[0][a], inputs[1][b]) for a, b in ((7, 9), (0, 1), (12, 12), (14, 7), (2, 9))
        ]
    for row in rows:
        compare(model, module, [Value(p, value) for p, value in zip(parameters, row, strict=True)])
    # Execute both reinterpret directions through a real typed callee as well.
    compare(model, module, rows[0], entry="raw")


@pytest.mark.parametrize(
    "kind, operation, inputs, wanted",
    [
        ("f32", "add", (0x3F800000, 0x33800000), 0x3F800000),
        ("f32", "add", (0x3F800001, 0x33800000), 0x3F800002),
        ("f64", "add", (0x3FF0000000000000, 0x3CA0000000000000), 0x3FF0000000000000),
        ("f64", "add", (0x3FF0000000000001, 0x3CA0000000000000), 0x3FF0000000000002),
        ("f32", "mul", (1, 0x3F000000), 0),
        ("f32", "mul", (3, 0x3F000000), 2),
        ("f64", "div", (1, 0x4000000000000000), 0),
        ("f64", "div", (3, 0x4000000000000000), 2),
        ("f32", "mul", (0x7F7FFFFF, 0x3F800001), 0x7F800000),
        ("f32", "demote_f64", (0x3FF0000010000000,), 0x3F800000),
        ("f32", "demote_f64", (0x3FF0000010000001,), 0x3F800001),
    ],
)
def test_exact_rounding_ties_gradual_underflow_and_overflow(kind, operation, inputs, wanted):
    parameters, _ = signature(kind, operation)
    actual = kernel_float_reference.operation(
        operation,
        kind,
        [Value(parameter, bits) for parameter, bits in zip(parameters, inputs, strict=True)],
    )
    assert actual.bits == wanted


FLOAT_WORKSPACE = """(module
  (type $sig (func (param f32 f64) (result f64)))
  (table 1 funcref) (memory 1 1)
  (global $last (mut f64) (f64.const -0))
  (global $nan f32 (f32.const nan:0x12345))
  (func $save (type $sig) (local f32 f64 i32 i64)
    i32.const 5 local.get 0 f32.store
    i32.const 65528 local.get 1 f64.store
    local.get 5 drop local.get 4 drop local.get 3 drop local.get 2 drop
    i32.const 65528 f64.load local.tee 3 global.set $last global.get $last)
  (elem (i32.const 0) $save)
  (func (export "main") (param f32 f64 i32) (result f64)
    block (result f64)
      local.get 0 local.get 1 i32.const 0 call_indirect (type $sig)
      f64.const 0 local.get 2 select
    end)
  (func (export "last") (result f64) global.get $last)
  (func (export "nan") (result i32) global.get $nan i32.reinterpret_f32))"""


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_float_memory_calls_globals_select_and_source_free_snapshot(backend, tmp_path, monkeypatch):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(FLOAT_WORKSPACE)))
    model = compile_kernel_model(module, limits=LIMITS, memory_backend=backend)
    assert KINDS == ("i32", "i64", "f32", "f64")
    session, oracle = KernelSession(model), ReferenceSession(module)
    assert session.call("last").return_values == (Value("f64", 1 << 63),)
    for args in ([0x7F800123, 0x7FF8000000000123, 1], [0x80000000, 0x8000000000000000, 0]):
        actual = session.call(parameters=args)
        expected = oracle.call(parameters=args)
        assert actual.return_values == expected.return_values
        assert model.memory_module.decode(actual.state.memory)[0] == oracle.snapshot().memory
    assert session.call("nan").return_values[0].bits == 0x7F812345
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.pt"
    save_kernel_model(model, model_path)
    save_kernel_session(session, session_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction during restore/inference")

    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    monkeypatch.setattr(kernel_neural, "emit_float_operation", forbidden)
    restored = load_kernel_model(model_path)
    restored_session = load_kernel_session(restored, session_path)
    assert restored_session.call("last").return_values == session.call("last").return_values
    assert restored_session.call(parameters=[0, 0x3FF0000000000000, 1]).return_values == (
        Value("f64", 0x3FF0000000000000),
    )


def test_floating_host_boundary_requires_raw_bits_and_rejects_unsupported_ops():
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm(
                '(module (func (export "main") (param f32) (result f32) local.get 0))'
            )
        )
    )
    model = compile_kernel_model(module, limits=LIMITS)
    for value in (1.0, -1, 2**32, Value("i32", 1)):
        with pytest.raises(ValueError):
            model.initial_state(parameters=[value])
        with pytest.raises(ValueError):
            ReferenceSession(module).call(parameters=[value])
    with pytest.raises(ValueError, match="raw IEEE"):
        _ = Value("f32", 0).signed
    with pytest.raises(KernelCompileError, match="does not yet support"):
        compile_kernel_wasm(
            bytes(wasmtime.wat2wasm("(module (func (result f32) f32.const 1 f32.ceil))"))
        )


@pytest.mark.parametrize("schedule", ["dense", "conditional"])
def test_separate_float_experts_match_instruction_oracle_and_restore(
    schedule, tmp_path, monkeypatch
):
    from neural_vm import float_experts

    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source_for("f64", "div"))))
    model = compile_kernel_model(module, limits=LIMITS, float_schedule=schedule)
    arguments = [Value("f64", 0x4018000000000000), Value("f64", 0x4008000000000000)]
    compare(model, module, arguments)
    compare(model, module, [Value("f64", 0), Value("f64", 0)])
    path = tmp_path / "experts.pt"
    save_kernel_model(model, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("float expert semantic construction during restoration")

    monkeypatch.setattr(float_experts, "build_float_circuit", forbidden)
    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    restored = load_kernel_model(path)
    result = KernelSession(restored).call(parameters=arguments)
    assert result.return_values == (Value("f64", 0x4000000000000000),)
    session = KernelSession(restored)
    topology = restored.float_experts.experts[0].network.sources
    original = topology[0].item()
    topology[0] = (original + 1) % restored.float_experts.experts[0].network.residual_width
    with pytest.raises(ValueError, match="model weights or metadata changed"):
        session.call(parameters=arguments)
