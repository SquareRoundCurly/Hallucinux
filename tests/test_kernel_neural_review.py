"""Independent per-instruction review of the typed frozen neural controller."""

import pytest
import torch
import wasmtime

from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_ir import KINDS, Function, Instruction, Limits, Module, Value, width
from neural_vm.kernel_neural import ERROR, STATUS, NeuralState, compile_kernel_model
from neural_vm.kernel_reference import PersistentState, initial_state, step

LIMITS = Limits(call_depth=12, operand_values=32, locals_per_frame=8)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def word(raw):
    bits = raw.tolist()
    assert all(bit in (0, 1) for bit in bits)
    kind = KINDS[int(bits[64]) + 2 * int(bits[65])]
    if width(kind) == 32:
        assert bits[32:64] == [0] * 32, "i32 high bits must remain canonical zero"
    return Value(kind, sum(int(bit) << i for i, bit in enumerate(bits[:64])))


def assert_state(model, module, actual, expected):
    control = actual.control[0].tolist()
    assert all(value == int(value) for value in control)
    pc, sp, depth, status, error, output = (int(value) for value in control[:6])
    assert STATUS[status] == expected.status
    assert ERROR[error] == expected.error
    assert sp == len(expected.operands)
    assert depth == len(expected.frames)
    assert [word(row) for row in actual.operands[0, :sp]] == expected.operands
    assert torch.count_nonzero(actual.operands[0, sp:]) == 0
    for index, frame in enumerate(expected.frames):
        function_id, return_pc, operand_base = actual.frames[0, index].tolist()
        assert function_id == frame.function_index + 1
        assert operand_base == frame.operand_base
        metadata = model.function_metadata[frame.function_index]
        next_pc = pc if index + 1 == depth else actual.frames[0, index + 1, 1].item()
        assert next_pc - metadata["entry"] == frame.pc
        assert [word(row) for row in actual.locals[0, index, : len(frame.locals)]] == frame.locals
        assert torch.count_nonzero(actual.locals[0, index, len(frame.locals) :]) == 0
        if index == 0:
            assert return_pc == 0
    assert torch.count_nonzero(actual.frames[0, depth:]) == 0
    assert torch.count_nonzero(actual.locals[0, depth:]) == 0
    assert [word(row) for row in actual.globals[0, : len(module.globals)]] == expected.globals
    assert torch.count_nonzero(actual.globals[0, len(module.globals) :]) == 0
    assert output in (0, 1)
    actual_output = (
        bytes([sum(int(bit) << i for i, bit in enumerate(control[6:14]))]) if output else b""
    )
    assert actual_output == expected.output


def compare(
    model, module, parameters=(), *, entry="main", max_steps=1000, globals_=None, persistent=None
):
    actual = model.initial_state(entry, parameters, globals_=globals_)
    expected = initial_state(module, entry, parameters, limits=model.limits, persistent=persistent)
    assert_state(model, module, actual, expected)
    with torch.inference_mode():
        for _ in range(max_steps):
            previous = actual.clone()
            incoming = actual
            actual = model(incoming)
            expected = step(module, expected, model.limits)
            assert_state(model, module, actual, expected)
            assert all(
                torch.equal(a, b)
                for a, b in zip(previous.tensors(), incoming.tensors(), strict=True)
            )
            if expected.status != "running":
                # Terminal transitions are idempotent, apart from clearing the output pulse.
                assert_state(model, module, model(actual), step(module, expected, model.limits))
                return actual, expected
    raise AssertionError("program exceeded review step bound")


def make_model(source, limits=LIMITS):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))
    return module, compile_kernel_model(module, limits=limits)


def test_nested_calls_mixed_types_zero_locals_and_persistent_globals():
    source = """(module
      (global $sum (mut i64) (i64.const 9007199254740993))
      (func $inner (param i32 i64) (result i64) (local i64 i32)
        local.get 2 local.get 1 i64.add local.get 0 i64.extend_i32_s i64.add
        local.tee 2 global.set $sum global.get $sum)
      (func $outer (param i32) (result i64)
        i64.const 7 local.get 0 global.get $sum call $inner i64.add)
      (func (export "main") (param i32) (result i64) local.get 0 call $outer))"""
    module, model = make_model(source)
    assert len(model.function_metadata) == 3
    actual, expected = compare(model, module, [-2])
    actual, expected = compare(
        model,
        module,
        [5],
        globals_=actual.globals,
        persistent=PersistentState(tuple(expected.globals), None),
    )
    assert expected.results == (Value("i64", 2**53 + 11),)
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("count", [0, 1, 4, 10, 12])
def test_recursion_returns_and_resource_fault(count):
    source = """(module
      (func $count (export "main") (param i32) (result i64)
        local.get 0 i32.eqz if (result i64) i64.const 9007199254740993
        else local.get 0 i32.const 1 i32.sub call $count i64.const 1 i64.add end))"""
    module, model = make_model(source)
    _, expected = compare(model, module, [count])
    assert expected.status == ("resource_limit" if count >= LIMITS.call_depth else "returned")


@pytest.mark.parametrize("condition", [0, 1])
def test_loop_branch_cleanup_and_select(condition):
    source = """(module
      (func (export "main") (param i32) (result i64) (local i32)
        i32.const 3 local.set 1
        block loop local.get 1 i32.eqz br_if 1
          local.get 1 i32.const 1 i32.sub local.set 1 br 0 end end
        block $done (result i64)
          i32.const 123 i64.const 9007199254740993 local.get 0 br_if $done
          drop drop i64.const 7
        end
        i64.const 11 local.get 0 select))"""
    module, model = make_model(source)
    compare(model, module, [condition])


def test_explicit_return_removes_callee_temporaries_and_clears_frames():
    source = """(module
      (func $inner (param i64) (result i64)
        i32.const 12 i64.const 13 local.get 0 return i64.const 0)
      (func (export "main") (param i64) (result i64)
        i64.const 3 local.get 0 call $inner i64.add))"""
    module, model = make_model(source)
    compare(model, module, [2**63 + 1])


def test_negative_i32_constant_has_canonical_word_encoding():
    module, model = make_model('(module (func (export "main") (result i32) i32.const -1))')
    compare(model, module)


def test_guest_trap_and_operand_capacity_preserve_preinstruction_state():
    module, model = make_model("""(module (global $g (mut i64) (i64.const 0))
      (func (export "main") i64.const 17 global.set $g unreachable))""")
    compare(model, module)
    module, model = make_model(
        """(module (func (export "main") (result i64)
      i64.const 1 i64.const 2 i64.const 3 i64.add i64.add))""",
        Limits(3, 2, 2),
    )
    _, expected = compare(model, module)
    assert expected.status == "resource_limit"


def test_stdout_and_implicit_return_from_direct_ir():
    function = Function((), (), (), (Instruction("i32.const", 321), Instruction("out")))
    module = Module((function,), exports={"main": 0})
    model = compile_kernel_model(module, limits=LIMITS)
    compare(model, module)


@pytest.mark.parametrize("kind", ("i32", "i64"))
@pytest.mark.parametrize("op", ("mul", "lt_s", "shr_s", "rotl", "div_s", "rem_s"))
def test_selected_alu_wiring_types_and_numeric_traps(kind, op):
    result = "i32" if op == "lt_s" else kind
    source = f"""(module (func (export "main") (param {kind} {kind}) (result {result})
      local.get 0 local.get 1 {kind}.{op}))"""
    module, model = make_model(source)
    width = int(kind[1:])
    for args in ((-(1 << (width - 1)), -1), (-9, 2), (1, 0), ((1 << width) - 1, width + 1)):
        compare(model, module, args)


@pytest.mark.parametrize(
    "op, argument_kind, result_kind, values",
    [
        ("i32.wrap_i64", "i64", "i32", [2**53 + 1, -1]),
        ("i64.extend_i32_s", "i32", "i64", [-1, 2**31]),
        ("i64.extend_i32_u", "i32", "i64", [-1, 2**31]),
        ("i32.extend8_s", "i32", "i32", [255, 0x7F]),
        ("i64.extend16_s", "i64", "i64", [0x8000, 0xFFFF]),
        ("i64.extend32_s", "i64", "i64", [0x80000000, 0xFFFFFFFF]),
        ("i64.eqz", "i64", "i32", [0, 2**63]),
        ("i64.clz", "i64", "i64", [0, 2**63]),
        ("i32.ctz", "i32", "i32", [0, 2**31]),
        ("i64.popcnt", "i64", "i64", [-1, 2**53 + 1]),
    ],
)
def test_conversion_and_unary_wiring(op, argument_kind, result_kind, values):
    source = f"""(module (func (export "main") (param {argument_kind}) (result {result_kind})
      local.get 0 {op}))"""
    module, model = make_model(source)
    for value in values:
        compare(model, module, [value])


def test_batched_divergent_control_is_independent_per_lane():
    source = """(module (func $recur (export "main") (param i32) (result i32)
      local.get 0 i32.eqz if (result i32) i32.const 0 else
        local.get 0 i32.const 1 i32.sub call $recur i32.const 1 i32.add end))"""
    module, model = make_model(source)
    counts = [0, 3, 7, 12]
    states = [model.initial_state(parameters=[count]) for count in counts]
    actual = NeuralState(
        *(torch.cat(rows) for rows in zip(*(s.tensors() for s in states), strict=True))
    )
    expected = [initial_state(module, "main", [count]) for count in counts]
    with torch.inference_mode():
        for _ in range(150):
            actual = model(actual)
            expected = [step(module, state, model.limits) for state in expected]
            for index, state in enumerate(expected):
                lane = NeuralState(*(value[index : index + 1] for value in actual.tensors()))
                assert_state(model, module, lane, state)
            if all(state.status != "running" for state in expected):
                break
        else:
            raise AssertionError("batched recursion exceeded bound")
