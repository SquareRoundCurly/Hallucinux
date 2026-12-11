"""Real Wasm lowering is checked against an unrelated standard runtime."""

import random
from pathlib import Path

import pytest
import wasmtime

from neural_vm.wasm_binary import Reader, WasmError
from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_reference import run
from neural_vm.wasm_types import WORD_MASK, Fault, initial_state

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "wasm"


def oracle(binary, parameters, export="main"):
    configuration = wasmtime.Config()
    configuration.consume_fuel = True
    engine = wasmtime.Engine(configuration)
    store = wasmtime.Store(engine)
    store.set_fuel(100_000)
    output = bytearray()
    linker = wasmtime.Linker(engine)
    linker.define_func(
        "env",
        "putchar",
        wasmtime.FuncType([wasmtime.ValType.i32()], []),
        lambda value: output.append(value & 255),
    )
    instance = linker.instantiate(store, wasmtime.Module(engine, binary))
    signed = [((value & WORD_MASK) ^ (1 << 31)) - (1 << 31) for value in parameters]
    try:
        result = instance.exports(store)[export](store, *signed)
    except wasmtime.Trap as error:
        assert error.trap_code == wasmtime.TrapCode.UNREACHABLE
        return None, bytes(output), Fault.UNREACHABLE
    return None if result is None else result & WORD_MASK, bytes(output), Fault.OK


def compare(binary, parameters=(), export="main"):
    compiled = compile_wasm(binary, export)
    execution = run(compiled.instructions, initial_state(parameters, compiled.parameter_count))
    state = execution.final_state
    assert not execution.exhausted
    result = state.stack[0] if compiled.result_count and not state.error else None
    if not state.error:
        assert state.sp == compiled.result_count
    assert (result, execution.stdout, state.error) == oracle(binary, parameters, export)
    return result, execution.stdout


@pytest.mark.parametrize(
    "name,parameters",
    [
        ("arithmetic", (6, 7)),
        ("arithmetic", (WORD_MASK, 0x80000000)),
        ("functions", (17,)),
        ("functions", (WORD_MASK,)),
        ("sum", (0,)),
        ("sum", (10,)),
        ("stdout", (6, 7)),
        ("stdout", (9, 11)),
        ("branches", (-1,)),
        ("branches", (0,)),
        ("branches", (19,)),
        ("traps", (0,)),
        ("traps", (1,)),
        ("echo", (WORD_MASK,)),
    ],
)
def test_real_binary_fixtures(name, parameters):
    compare((EXAMPLES / f"{name}.wasm").read_bytes(), parameters)


@pytest.mark.parametrize(
    "operation",
    [
        "add",
        "sub",
        "mul",
        "eq",
        "ne",
        "lt_s",
        "lt_u",
        "and",
        "or",
        "xor",
    ],
)
def test_i32_operations_match_wasm_boundaries(operation):
    binary = bytes(
        wasmtime.wat2wasm(
            f'(module (func (export "main") (param i32 i32) (result i32) '
            f"local.get 0 local.get 1 i32.{operation}))"
        )
    )
    rng = random.Random(404)
    values = [0, 1, 0x7FFFFFFF, 0x80000000, WORD_MASK]
    pairs = [(left, right) for left in values for right in values]
    pairs += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(8)]
    for pair in pairs:
        compare(binary, pair)


@pytest.mark.parametrize("condition,answer", [(0, 14), (1, 12), (WORD_MASK, 12)])
def test_branch_result_preserves_value_and_discards_extra_stack(condition, answer):
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "main") (param i32) (result i32)
        i32.const 5
        (block (result i32)
          i32.const 99 i32.const 7 local.get 0 br_if 0
          drop drop i32.const 9)
        i32.add))""")
    )
    assert compare(binary, (condition,))[0] == answer


def test_branch_out_of_nested_block_preserves_result():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "main") (result i32)
        (block (result i32)
          i32.const 99
          (block i32.const 7 br 1)
          drop i32.const 0)))""")
    )
    assert compare(binary)[0] == 7


def test_return_cleans_callee_stack_without_touching_caller():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func $helper (param i32 i32) (result i32)
        i32.const 999 local.get 0 local.get 1 i32.sub return)
      (func (export "main") (param i32) (result i32)
        i32.const 5 local.get 0 i32.const 7 call $helper i32.add))""")
    )
    assert compare(binary, (20,))[0] == 18


@pytest.mark.parametrize("count", [0, 1, 7])
def test_loop_result_and_loop_branch_arity(count):
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "main") (param i32) (result i32)
        (loop (result i32)
          local.get 0
          (if (then local.get 0 i32.const 1 i32.sub local.set 0 br 1))
          i32.const 8)))""")
    )
    assert compare(binary, (count,))[0] == 8


def test_void_return_discards_callee_values():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func $helper i32.const 999 return)
      (func (export "main") (result i32) i32.const 5 call $helper))""")
    )
    assert compare(binary)[0] == 5


@pytest.mark.parametrize("count", [0, 1, 3, 7])
def test_local_initialization_is_repeated_on_each_dynamic_call(count):
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func $next (result i32) (local i32)
        local.get 0 i32.const 1 i32.add local.tee 0)
      (func (export "main") (param i32) (result i32) (local i32)
        (block (loop
          local.get 0 i32.eqz br_if 1
          call $next local.get 1 i32.add local.set 1
          local.get 0 i32.const 1 i32.sub local.set 0 br 0))
        local.get 1))""")
    )
    assert compare(binary, (count,))[0] == count


def test_distinct_exports_are_selected_without_rewriting_inputs():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "one") (result i32) i32.const 1)
      (func (export "two") (result i32) i32.const 2))""")
    )
    assert compare(binary, export="one")[0] == 1
    assert compare(binary, export="two")[0] == 2
    with pytest.raises(WasmError, match="No exported"):
        compile_wasm(binary)


@pytest.mark.parametrize(
    "body",
    [
        "i32.add",
        "local.get 1",
        "br 1",
        "call 1",
        "i32.const 1",
        "unreachable local.get 1",
        "unreachable (block i32.add)",
    ],
)
def test_invalid_stack_and_indices_are_rejected_even_when_unreachable(body):
    binary = bytes(wasmtime.wat2wasm(f'(module (func (export "main") {body}))'))
    with pytest.raises(wasmtime.WasmtimeError):
        wasmtime.Module(wasmtime.Engine(), binary)
    with pytest.raises(WasmError):
        compile_wasm(binary)


def test_polymorphic_unreachable_stack_is_valid():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "main") (result i32) unreachable i32.add))""")
    )
    assert compare(binary) == (None, b"")


@pytest.mark.parametrize(
    "wat,diagnostic",
    [
        ('(module (memory 1) (func (export "main")))', "section"),
        ('(module (global i32 (i32.const 0)) (func (export "main")))', "section"),
        ('(module (func (export "main") (result f32) f32.const 1))', "i32"),
        ('(module (func (export "main") (result i32 i32) i32.const 1 i32.const 2))', "Multiple"),
        (
            '(module (func (export "main") (result i32) i32.const 1 i32.const 1 i32.div_u))',
            "opcode",
        ),
        (
            '(module (import "wasi_snapshot_preview1" "fd_write" (func)) (func (export "main")))',
            "putchar",
        ),
        (
            '(module (import "env" "putchar" (func (param i32) (result i32))) '
            '(func (export "main")))',
            "putchar",
        ),
        ('(module (func $f (export "main") call $f))', "Recursive"),
        ('(module (func $a (export "main") call $b) (func $b call $a))', "Recursive"),
        ('(module (func $bad call $bad) (func (export "main")))', "Recursive"),
    ],
)
def test_unsupported_features_are_explicitly_rejected(wat, diagnostic):
    binary = bytes(wasmtime.wat2wasm(wat))
    wasmtime.Module(wasmtime.Engine(), binary)
    with pytest.raises(WasmError, match=diagnostic):
        compile_wasm(binary)


def test_unselected_functions_are_validated():
    binary = bytes(
        wasmtime.wat2wasm("""(module
      (func (export "main")) (func i32.add))""")
    )
    with pytest.raises(WasmError, match="underflow"):
        compile_wasm(binary)


@pytest.mark.parametrize("data", [b"", b"badmagic", b"\x00asm\x02\x00\x00\x00"])
def test_invalid_header(data):
    with pytest.raises(WasmError):
        compile_wasm(data)


@pytest.mark.parametrize(
    "tail",
    [
        b"\x01\x80",  # Truncated section length.
        b"\x01\x01\x00\x01\x01\x00",  # Duplicate type section.
        b"\x03\x01\x00\x01\x01\x00",  # Sections out of order.
        b"\x01\x02\x00\x00",  # Trailing section bytes.
        b"\x00\x00",  # Custom section lacks its name.
        b"\x00\x02\x01\xff",  # Invalid UTF-8 custom section name.
        b"\x03\x02\x01\x00",  # Declared function without code.
    ],
)
def test_malformed_sections(tail):
    with pytest.raises(WasmError):
        compile_wasm(b"\x00asm\x01\x00\x00\x00" + tail)


@pytest.mark.parametrize("encoded", [b"\x80", b"\xff\xff\xff\xff\x10", b"\x80\x80\x80\x80\x80\x00"])
def test_invalid_unsigned_leb(encoded):
    with pytest.raises(WasmError):
        Reader(encoded).u32()


@pytest.mark.parametrize("encoded", [b"\x80", b"\xff\xff\xff\xff\x08", b"\x80\x80\x80\x80\x80\x00"])
def test_invalid_signed_leb(encoded):
    with pytest.raises(WasmError):
        Reader(encoded).i32()


def test_wasm_permits_bounded_nonminimal_leb_encodings():
    assert Reader(b"\x80\x80\x80\x80\x00").u32() == 0
    assert Reader(b"\xff\xff\xff\xff\x7f").i32() == -1
    assert Reader(b"\x80\x80\x80\x80\x78").i32() == -(1 << 31)
    assert Reader(b"\xff\xff\xff\xff\x07").i32() == (1 << 31) - 1


def test_resource_limits_are_checked_before_execution():
    excessive_stack = "i32.const 1 " * 17 + "drop " * 17
    with pytest.raises(WasmError, match="stack capacity"):
        compile_wasm(bytes(wasmtime.wat2wasm(f'(module (func (export "main") {excessive_stack}))')))
    with pytest.raises(WasmError, match="local capacity"):
        compile_wasm(
            bytes(wasmtime.wat2wasm('(module (func (export "main") (local ' + "i32 " * 33 + ")))"))
        )
    with pytest.raises(WasmError, match="instruction capacity"):
        compile_wasm(
            bytes(
                wasmtime.wat2wasm(
                    '(module (func (export "main") ' + "i32.const 0 drop " * 513 + "))"
                )
            )
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_call_depth_is_bounded_regardless_of_function_order(reverse):
    definitions = []
    for index in range(65):
        target = index - 1 if reverse else index + 1
        body = f"call $f{target}" if 0 <= target < 65 else ""
        export = '(export "main")' if index == (64 if reverse else 0) else ""
        definitions.append(f"(func $f{index} {export} {body})")
    binary = bytes(wasmtime.wat2wasm("(module " + " ".join(definitions) + ")"))
    wasmtime.Module(wasmtime.Engine(), binary)
    with pytest.raises(WasmError, match="Function-call nesting"):
        compile_wasm(binary)


def test_shared_empty_callee_dag_cannot_expand_without_a_bound():
    # These functions emit no instructions after inlining, so instruction capacity
    # alone cannot stop exponential source expansion. The separate budget must.
    definitions = []
    for index in range(22):
        body = f"call $f{index + 1} call $f{index + 1}" if index < 21 else ""
        export = '(export "main")' if index == 0 else ""
        definitions.append(f"(func $f{index} {export} {body})")
    binary = bytes(wasmtime.wat2wasm("(module " + " ".join(definitions) + ")"))
    with pytest.raises(WasmError, match="source-instruction expansions"):
        compile_wasm(binary)


def test_combined_live_caller_and_callee_locals_are_bounded():
    locals_text = "(local " + "i32 " * 20 + ")"
    binary = bytes(
        wasmtime.wat2wasm(
            f"(module (func $helper {locals_text}) "
            f'(func (export "main") {locals_text} call $helper))'
        )
    )
    with pytest.raises(WasmError, match="Inlined function calls exceed local capacity"):
        compile_wasm(binary)


@pytest.mark.parametrize("helper", ["i32.const 0 drop", "(local i32)"])
def test_caller_stack_and_callee_temporary_space_are_bounded(helper):
    binary = bytes(
        wasmtime.wat2wasm(
            f'(module (func $helper {helper}) (func (export "main") '
            + "i32.const 0 " * 16
            + "call $helper "
            + "drop " * 16
            + "))"
        )
    )
    wasmtime.Module(wasmtime.Engine(), binary)
    with pytest.raises(WasmError, match="operand stack capacity"):
        compile_wasm(binary)


def test_result_cleanup_accounts_for_its_scratch_local():
    binary = bytes(
        wasmtime.wat2wasm(
            '(module (func (export "main") (result i32) (local '
            + "i32 " * 32
            + ") i32.const 99 i32.const 7 return))"
        )
    )
    wasmtime.Module(wasmtime.Engine(), binary)
    with pytest.raises(WasmError, match="scratch slot"):
        compile_wasm(binary)


def test_frontend_does_not_invoke_the_external_runtime(monkeypatch):
    binary = (EXAMPLES / "stdout.wasm").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Production frontend must parse and lower on its own")

    monkeypatch.setattr(wasmtime, "Module", forbidden)
    monkeypatch.setattr(wasmtime, "wat2wasm", forbidden)
    program = compile_wasm(binary)
    assert program.parameter_count == 2
    assert program.result_count == 1


def test_combined_control_and_call_nesting_has_a_lowering_bound():
    functions = []
    for index in range(3):
        body = f"call $f{index + 1}" if index < 2 else "nop"
        export = '(export "main")' if index == 0 else ""
        functions.append(f"(func $f{index} {export} " + "(block " * 64 + body + ")" * 65)
    binary = bytes(wasmtime.wat2wasm("(module " + " ".join(functions) + ")"))
    with pytest.raises(WasmError, match="Combined inlined control/call nesting"):
        compile_wasm(binary)
