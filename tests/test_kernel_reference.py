"""Independent integer module semantics, including real call stacks and globals."""

import random

import pytest
import wasmtime

from neural_vm.kernel_ir import Function, Global, Limits, Module, Value
from neural_vm.kernel_ir import Instruction as I
from neural_vm.kernel_reference import PersistentState, ReferenceSession, initial_state, run, step


def function(ops, parameters=(), results=(), locals=(), name=""):
    return Function(tuple(parameters), tuple(results), tuple(locals), tuple(ops), name)


def module(ops, parameters=(), results=(), **kwargs):
    return Module((function(ops, parameters, results),), exports={"main": 0}, **kwargs)


def native(source):
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    instance = wasmtime.Instance(store, wasmtime.Module(engine, wasmtime.wat2wasm(source)), [])
    return store, instance


def signed_arguments(kind, values):
    return [Value(kind, value).signed for value in values]


BINARY = (
    "add",
    "sub",
    "mul",
    "and",
    "or",
    "xor",
    "eq",
    "ne",
    "lt_s",
    "lt_u",
    "gt_s",
    "gt_u",
    "le_s",
    "le_u",
    "ge_s",
    "ge_u",
    "shl",
    "shr_s",
    "shr_u",
    "rotl",
    "rotr",
    "div_u",
    "div_s",
    "rem_u",
    "rem_s",
)
COMPARISONS = ("eq", "ne", "lt_s", "lt_u", "gt_s", "gt_u", "le_s", "le_u", "ge_s", "ge_u")


@pytest.mark.parametrize("kind", ["i32", "i64"])
@pytest.mark.parametrize("operation", BINARY)
def test_integer_operations_against_wasmtime(kind, operation):
    bits = 32 if kind == "i32" else 64
    result_kind = "i32" if operation in COMPARISONS else kind
    own = module(
        [I("local.get", 0), I("local.get", 1), I(f"{kind}.{operation}"), I("return")],
        (kind, kind),
        (result_kind,),
    )
    store, instance = native(f"""(module
      (func (export "main") (param {kind} {kind}) (result {result_kind})
      local.get 0 local.get 1 {kind}.{operation}))""")
    entry = instance.exports(store)["main"]
    mask = (1 << bits) - 1
    directed = [
        (0, 0),
        (1, 0),
        (mask, 1),
        (mask, mask),
        (1 << (bits - 1), mask),
        (1 << (bits - 1), 2),
        (7, mask - 2),
        (mask - 6, 3),
        (3, bits + 1),
        (1 << (bits - 1), bits),
        ((1 << (bits - 1)) - 1, 1),
    ]
    if kind == "i64":
        directed += [(2**53 + 1, 1), (2**53 + 3, 3), (2**63 - 1, 2**53 + 1)]
    rng = random.Random(8008)
    for pair in directed + [(rng.getrandbits(bits), rng.getrandbits(bits)) for _ in range(12)]:
        result = ReferenceSession(own).call(parameters=pair)
        try:
            expected = entry(store, *signed_arguments(kind, pair))
        except wasmtime.Trap as error:
            assert result.status == "trap"
            code = (
                "integer_divide_by_zero"
                if error.trap_code == wasmtime.TrapCode.INTEGER_DIVISION_BY_ZERO
                else "integer_overflow"
            )
            assert result.final_state.error == code
        else:
            assert result.status == "returned"
            assert result.return_values == (Value(result_kind, expected),)


@pytest.mark.parametrize("kind", ["i32", "i64"])
@pytest.mark.parametrize("operation", ["eqz", "clz", "ctz", "popcnt", "extend8_s", "extend16_s"])
def test_unary_operations_against_wasmtime(kind, operation):
    bits = 32 if kind == "i32" else 64
    result_kind = "i32" if operation == "eqz" else kind
    own = module(
        [I("local.get", 0), I(f"{kind}.{operation}"), I("return")], (kind,), (result_kind,)
    )
    store, instance = native(f"""(module
      (func (export "main") (param {kind}) (result {result_kind})
      local.get 0 {kind}.{operation}))""")
    for value in (0, 1, 0x80, 0x8000, 0xFFFF, (1 << bits) - 1, 1 << (bits - 1)):
        expected = instance.exports(store)["main"](store, Value(kind, value).signed)
        assert ReferenceSession(own).call(parameters=[value]).return_values == (
            Value(result_kind, expected),
        )


@pytest.mark.parametrize(
    "op,source,target,values",
    [
        ("i32.wrap_i64", "i64", "i32", [2**53 + 1, 0xFFFF_FFFF_1234_5678, -1]),
        ("i64.extend_i32_u", "i32", "i64", [0, 0x80000000, -1]),
        ("i64.extend_i32_s", "i32", "i64", [0, 0x80000000, -1]),
        ("i64.extend32_s", "i64", "i64", [0, 0x80000000, 0xFFFF_FFFF_1234_5678]),
    ],
)
def test_width_conversions(op, source, target, values):
    own = module([I("local.get", 0), I(op), I("return")], (source,), (target,))
    store, instance = native(
        f'(module (func (export "main") (param {source}) (result {target}) local.get 0 {op}))'
    )
    for value in values:
        expected = instance.exports(store)["main"](store, Value(source, value).signed)
        result = ReferenceSession(own).call(parameters=[value])
        assert result.return_values == (Value(target, expected),)


def accumulator_module():
    # main -> update -> add; one copy of each body, globals separate from frames.
    return Module(
        (
            function(
                [I("local.get", 0), I("call", 1), I("return")], ("i64",), ("i64",), name="main"
            ),
            function(
                [
                    I("global.get", 0),
                    I("local.get", 0),
                    I("call", 2),
                    I("local.tee", 1),
                    I("global.set", 0),
                    I("local.get", 1),
                    I("return"),
                ],
                ("i64",),
                ("i64",),
                ("i64",),
                "update",
            ),
            function(
                [I("local.get", 0), I("local.get", 1), I("i64.add"), I("return")],
                ("i64", "i64"),
                ("i64",),
                name="add",
            ),
        ),
        (Global("i64", True),),
        {"main": 0},
    )


def test_nested_i64_accumulator_persistent_globals_snapshot_reset_and_native():
    own = accumulator_module()
    store, instance = native("""(module
      (global $sum (mut i64) (i64.const 0))
      (func $add (param i64 i64) (result i64) local.get 0 local.get 1 i64.add)
      (func $update (param i64) (result i64) (local i64)
        global.get $sum local.get 0 call $add local.tee 1 global.set $sum local.get 1)
      (func (export "main") (param i64) (result i64) local.get 0 call $update))""")
    session = ReferenceSession(own)
    for delta in (2**32, 7):
        result = session.call(parameters=[delta])
        assert result.return_values == (
            Value("i64", instance.exports(store)["main"](store, delta)),
        )
        assert max(len(state.frames) for state in result.trace) == 3
        assert not result.final_state.frames
    assert session.snapshot().globals == (Value("i64", 2**32 + 7),)
    resumed = ReferenceSession(own)
    resumed.restore(session.snapshot())
    assert resumed.call(parameters=[3]).return_values == (Value("i64", 2**32 + 10),)
    assert session.call(parameters=[0]).return_values == (Value("i64", 2**32 + 7),)
    resumed.reset()
    assert resumed.call(parameters=[2**53 + 1]).return_values == (Value("i64", 2**53 + 1),)


def test_call_frames_preserve_caller_stack_and_callee_locals_start_zero():
    own = Module(
        (
            function(
                [I("i64.const", 100), I("local.get", 0), I("call", 1), I("i64.add"), I("return")],
                ("i64",),
                ("i64",),
            ),
            function(
                [I("local.get", 1), I("local.get", 0), I("i64.add"), I("return")],
                ("i64",),
                ("i64",),
                ("i64",),
            ),
        ),
        exports={"main": 0},
    )
    result = ReferenceSession(own).call(parameters=[2**53 + 1])
    callee = next(state for state in result.trace if len(state.frames) == 2)
    assert callee.operands == [Value("i64", 100)]
    assert callee.frames[-1].operand_base == 1
    assert callee.frames[-1].locals == [Value("i64", 2**53 + 1), Value("i64", 0)]
    assert result.final_state.operands == [Value("i64", 2**53 + 101)]


def test_recursive_frames_are_real_and_depth_limit_is_not_guest_trap():
    own = module(
        [
            I("local.get", 0),
            I("i32.eqz"),
            I("jump_if", 10),
            I("local.get", 0),
            I("i32.const", 1),
            I("i32.sub"),
            I("call", 0),
            I("i32.const", 1),
            I("i32.add"),
            I("return"),
            I("i32.const", 0),
            I("return"),
        ],
        ("i32",),
        ("i32",),
    )
    session = ReferenceSession(own, Limits(call_depth=8))
    result = session.call(parameters=[6])
    assert result.return_values == (Value("i32", 6),)
    assert max(len(state.frames) for state in result.trace) == 7
    limited = session.call(parameters=[8])
    assert limited.status == "resource_limit"
    assert limited.final_state.error == "call_depth"
    assert len(limited.final_state.frames) == 8


@pytest.mark.parametrize("condition,expected", [(0, 30), (1, 20)])
def test_conditional_branch_stack_cleanup_only_when_taken(condition, expected):
    own = module(
        [
            I("i64.const", 10),
            I("i64.const", 20),
            I("i32.const", condition),
            I("jump_if", 5, stack_height=0, result_arity=1),
            I("i64.add"),
            I("return"),
        ],
        results=("i64",),
    )
    result = ReferenceSession(own).call()
    assert result.return_values == (Value("i64", expected),)
    assert result.trace[4].operands == (
        [Value("i64", 20)] if condition else [Value("i64", 10), Value("i64", 20)]
    )


def test_trap_and_budget_preserve_prior_globals_and_abort_call_only():
    own = module(
        [
            I("local.get", 0),
            I("global.set", 0),
            I("i32.const", 65),
            I("out"),
            I("local.get", 1),
            I("jump_if", 7),
            I("jump", 6),
            I("unreachable"),
        ],
        ("i64", "i32"),
        globals=(Global("i64", True),),
    )
    session = ReferenceSession(own)
    trapped = session.call(parameters=[2**53 + 3, 1])
    assert trapped.status == "trap" and trapped.final_state.error == "unreachable"
    assert trapped.stdout == b"A"
    assert session.snapshot().globals == (Value("i64", 2**53 + 3),)
    aborted = session.call(parameters=[2**63 + 1, 0], max_steps=12)
    assert aborted.status == "step_limit" and aborted.steps == 12
    assert aborted.stdout == b"A"
    assert session.snapshot().globals == (Value("i64", 2**63 + 1),)
    # Fresh arguments and frames, but persistent state survives between calls.
    assert session.call(parameters=[9, 1]).stdout == b"A"
    assert session.snapshot().globals == (Value("i64", 9),)


def test_mixed_widths_and_typed_locals_select():
    own = Module(
        (
            function(
                [
                    I("local.get", 0),
                    I("i64.extend_i32_s"),
                    I("local.set", 2),
                    I("local.get", 2),
                    I("local.get", 1),
                    I("i32.const", 1),
                    I("select"),
                    I("return"),
                ],
                ("i32", "i64"),
                ("i64",),
                ("i64",),
            ),
        ),
        exports={"main": 0},
    )
    assert ReferenceSession(own).call(parameters=[-1, 2**53 + 1]).return_values == (
        Value("i64", -1),
    )


@pytest.mark.parametrize(
    "ops,params,results,error",
    [
        ([I("i64.const", 1), I("local.set", 0)], ("i32",), (), "type_mismatch"),
        ([I("i32.const", 1), I("return")], (), ("i64",), "type_mismatch"),
        ([I("drop")], (), (), "operand_underflow"),
        ([I("call", 2)], (), (), "invalid_function"),
        ([I("jump", 7)], (), (), "invalid_jump_target"),
    ],
)
def test_invalid_ir_is_separate_from_wasm_traps(ops, params, results, error):
    own = module(ops, params, results)
    result = ReferenceSession(own).call(parameters=[0] * len(params))
    assert result.status == "invalid" and result.final_state.error == error


def test_resource_limits_preserve_failed_instruction_state():
    own = module([I("i64.const", 1), I("i64.const", 2)])
    limits = Limits(operand_values=1)
    before = step(own, initial_state(own, "main"), limits)
    failed = step(own, before, limits)
    assert failed.status == "resource_limit" and failed.error == "operand_values"
    assert failed.frames == before.frames and failed.operands == before.operands
    huge_locals = Module((function([], locals=("i64",) * 4),), exports={"main": 0})
    assert (
        ReferenceSession(huge_locals, Limits(locals_per_frame=3)).call().status == "resource_limit"
    )


def test_i64_memory_store_load_and_trap_atomicity():
    own = module(
        [
            I("local.get", 0),
            I("local.get", 1),
            I("i64.store"),
            I("local.get", 0),
            I("i64.load"),
            I("return"),
        ],
        ("i32", "i64"),
        ("i64",),
        memory_image=bytes(65536),
    )
    session = ReferenceSession(own)
    value = 0xFEDCBA9876543210
    result = session.call(parameters=[65528, value])
    assert result.return_values == (Value("i64", value),)
    assert session.snapshot().memory[-8:] == value.to_bytes(8, "little")
    before = session.snapshot()
    result = session.call(parameters=[65529, 0])
    assert result.status == "trap" and result.final_state.error == "memory_out_of_bounds"
    assert session.snapshot() == before


def test_snapshot_validation_and_immutable_globals():
    own = module(
        [I("global.get", 0), I("return")], results=("i64",), globals=(Global("i64", False, 7),)
    )
    session = ReferenceSession(own)
    before = session.snapshot()
    for invalid in (
        PersistentState((), None),
        PersistentState((Value("i32", 7),), None),
        PersistentState((Value("i64", 8),), None),
        PersistentState(before.globals, b""),
    ):
        with pytest.raises(ValueError):
            session.restore(invalid)
        assert session.snapshot() == before
    setter = module([I("i64.const", 8), I("global.set", 0)], globals=own.globals)
    result = ReferenceSession(setter).call()
    assert result.status == "invalid" and result.final_state.error == "immutable_global"


def test_start_is_explicit_and_invalid_call_is_atomic():
    own = Module(
        (
            function([I("i64.const", 99), I("global.set", 0), I("return")]),
            function([I("global.get", 0), I("return")], results=("i64",)),
        ),
        (Global("i64", True),),
        {"main": 1},
        start=0,
    )
    session = ReferenceSession(own)
    assert session.snapshot().globals == (Value("i64", 0),)
    assert session.initialize().status == "returned"
    assert session.call().return_values == (Value("i64", 99),)
    before = session.snapshot()
    with pytest.raises(ValueError):
        session.call(parameters=[1])
    with pytest.raises(ValueError):
        session.call(max_steps=-1)
    assert session.snapshot() == before


def test_step_is_pure_and_zero_budget_does_not_run():
    own = module([I("i64.const", 2**53 + 1), I("return")], results=("i64",))
    initial = initial_state(own, "main")
    before = initial.copy()
    advanced = step(own, initial)
    assert initial == before
    assert advanced.operands == [Value("i64", 2**53 + 1)]
    stopped = run(own, initial, max_steps=0)
    assert stopped.status == "step_limit" and stopped.steps == 0
    assert stopped.final_state == initial


def test_suspended_nested_context_resumes_without_reinitializing_frames():
    own = accumulator_module()
    initial = initial_state(own, "main", [2**53 + 1])
    uninterrupted = run(own, initial)
    first = run(own, initial, max_steps=5)
    assert first.status == "step_limit"
    assert len(first.final_state.frames) == 3
    saved = first.final_state.copy()
    resumed = run(own, first.final_state)
    assert first.final_state == saved
    assert resumed.final_state == uninterrupted.final_state
    assert first.steps + resumed.steps == uninterrupted.steps
    assert resumed.return_values == (Value("i64", 2**53 + 1),)

    output = module([I("i32.const", 65), I("out"), I("i32.const", 66), I("out")])
    first = run(output, initial_state(output, "main"), max_steps=2)
    resumed = run(output, first.final_state)
    assert first.stdout + resumed.stdout == b"AB"
