"""The memory frontend preserves standard binary and instantiation semantics."""

import pytest
import wasmtime

from neural_vm.wasm_binary import Reader, WasmError, WasmInstantiationError, parse_module
from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_reference import run
from neural_vm.wasm_types import MEMORY_BYTES, WORD_MASK, Fault, Op, initial_state


def binary(wat):
    return bytes(wasmtime.wat2wasm(wat))


def conventional(data, parameters=()):
    config = wasmtime.Config()
    config.consume_fuel = True
    engine = wasmtime.Engine(config)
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
    instance = linker.instantiate(store, wasmtime.Module(engine, data))
    trap = Fault.OK
    try:
        result = instance.exports(store)["main"](
            store, *[((n & WORD_MASK) ^ (1 << 31)) - (1 << 31) for n in parameters]
        )
        result = None if result is None else result & WORD_MASK
    except wasmtime.Trap as error:
        assert error.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS
        result, trap = None, Fault.MEMORY_OUT_OF_BOUNDS
    memory = instance.exports(store)["memory"]
    return result, bytes(memory.read(store)), bytes(output), trap


def compare(data, parameters=()):
    program = compile_wasm(data)
    state = initial_state(parameters, program.parameter_count, program.memory_image)
    execution = run(program.instructions, state)
    assert not execution.exhausted
    final = execution.final_state
    result = final.stack[0] if program.result_count and not final.error else None
    if not final.error:
        assert final.sp == program.result_count
    assert (result, final.memory, execution.stdout, final.error) == conventional(data, parameters)
    return final, execution.stdout


def section(data, kind, payload):
    """Replace a section to exercise binary encodings the WAT assembler normalizes."""
    reader = Reader(data[8:])
    result = bytearray(data[:8])
    while not reader.finished():
        index = reader.byte()
        old = reader.take(reader.u32())
        value = payload if index == kind else old
        result.append(index)
        result.extend(uleb(len(value)))
        result.extend(value)
    return bytes(result)


def uleb(value):
    encoded = bytearray()
    while True:
        low = value & 127
        value >>= 7
        encoded.append(low | (128 if value else 0))
        if not value:
            return bytes(encoded)


def test_full_page_zero_initialization_and_ordered_overlapping_segments():
    data = binary(r"""(module
      (memory (export "memory") 1 1)
      (data (i32.const 2) "\01\02\ff")
      (data (i32.const 3) "AB")
      (data (i32.const 65536) "")
      (func (export "main")))""")
    program = compile_wasm(data)
    assert len(program.memory_image) == MEMORY_BYTES
    assert program.memory_image == b"\x00\x00\x01AB" + bytes(MEMORY_BYTES - 5)
    compare(data)


def test_explicit_memory_zero_active_data_encoding():
    data = binary(
        '(module (memory (export "memory") 1 1) (data (i32.const 4) "xy") (func (export "main")))'
    )
    # One segment, active flag 2, explicit memory index 0, constant offset 4.
    data = section(data, 11, b"\x01\x02\x00\x41\x04\x0b\x02xy")
    assert parse_module(data).data_segments == ((4, b"xy"),)
    compare(data)


def test_data_payload_can_span_the_entire_page():
    data = binary(
        '(module (memory (export "memory") 1 1) (data (i32.const 0) "") (func (export "main")))'
    )
    values = bytes(range(256)) * 256
    data = section(data, 11, b"\x01\x00\x41\x00\x0b" + uleb(len(values)) + values)
    assert compile_wasm(data).memory_image == values
    compare(data)


@pytest.mark.parametrize("offset,payload", [(65535, "ab"), (65536, "x"), (65537, ""), (-1, "")])
def test_data_bounds_are_instantiation_failures_not_validation_errors(offset, payload):
    data = binary(
        f'(module (memory (export "memory") 1 1) (data (i32.const {offset}) "{payload}") '
        '(func (export "main")))'
    )
    # The module itself is valid; only instantiation fails.
    engine = wasmtime.Engine()
    native = wasmtime.Module(engine, data)
    with pytest.raises((wasmtime.Trap, wasmtime.WasmtimeError)):
        wasmtime.Instance(wasmtime.Store(engine), native, [])
    with pytest.raises(WasmInstantiationError, match="out of memory bounds") as failure:
        compile_wasm(data)
    assert not isinstance(failure.value, WasmError)


@pytest.mark.parametrize(
    "operation,width",
    [("load", 4), ("load8_s", 1), ("load8_u", 1), ("load16_s", 2), ("load16_u", 2)],
)
def test_loads_include_unaligned_signed_and_page_boundary_cases(operation, width):
    data = binary(rf"""(module
      (memory (export "memory") 1 1)
      (data (i32.const 0) "\80\ff\7f\ab\34\12")
      (data (i32.const 65532) "\ef\cd\ab\89")
      (func (export "main") (param i32) (result i32)
        local.get 0 i32.{operation} align=1))""")
    for address in (0, 1, 2, 3, 65536 - width, 65537 - width, 65535, 65536, WORD_MASK):
        compare(data, (address,))


@pytest.mark.parametrize("operation,width", [("store", 4), ("store8", 1), ("store16", 2)])
def test_narrow_stores_truncate_and_traps_preserve_the_entire_page(operation, width):
    data = binary(rf"""(module
      (memory (export "memory") 1 1)
      (data (i32.const 65532) "abcd")
      (func (export "main") (param i32 i32)
        i32.const 8 i32.const 99 i32.store8
        local.get 0 local.get 1 i32.{operation} align=1))""")
    for address in (0, 1, 65536 - width, 65537 - width, 65535, 65536, WORD_MASK):
        for value in (0x12345678, WORD_MASK):
            state, _ = compare(data, (address, value))
            assert state.memory[8] == 99
            if address + width > MEMORY_BYTES:
                assert state.memory[65532:] == b"abcd"


@pytest.mark.parametrize("operation", ["load", "load8_u", "store", "store16"])
@pytest.mark.parametrize("offset,base", [(4, WORD_MASK), (WORD_MASK, 1), (65535, 1), (3, 5)])
def test_effective_address_offsets_do_not_wrap(operation, offset, base):
    store = operation.startswith("store")
    extra = "i32.const 0x12345678" if store else ""
    result = "" if store else "(result i32)"
    data = binary(f"""(module (memory (export "memory") 1 1)
      (func (export "main") (param i32) {result}
        local.get 0 {extra} i32.{operation} offset={offset} align=1))""")
    compare(data, (base,))


@pytest.mark.parametrize("delta", [0, 1, 2, 0x80000000, WORD_MASK])
def test_fixed_maximum_growth_and_size(delta):
    data = binary("""(module (memory (export "memory") 1 1)
      (func (export "main") (param i32) (result i32)
        memory.size i32.const 1 i32.ne
        (if (then unreachable))
        local.get 0 memory.grow))""")
    state, _ = compare(data, (delta,))
    assert state.stack[0] == (1 if delta == 0 else WORD_MASK)


def test_nested_function_mutates_string_and_prints_loaded_bytes():
    data = binary(r"""(module
      (import "env" "putchar" (func $putchar (param i32)))
      (memory (export "memory") 1 1)
      (data (i32.const 16) "abc\00")
      (func $emit (param i32)
        local.get 0 i32.load8_u call $putchar)
      (func (export "main") (param i32)
        i32.const 17 local.get 0 i32.store8
        i32.const 16 call $emit
        i32.const 17 call $emit
        i32.const 18 call $emit))""")
    state, output = compare(data, (0x1FF,))
    assert output == b"a\xffc"
    assert state.memory[16:20] == b"a\xffc\x00"


@pytest.mark.parametrize(
    "declaration",
    [
        "(memory 1)",
        "(memory 0 1)",
        "(memory 1 2)",
        "(memory 2 2)",
        "(memory 1 1 shared)",
        "(memory i64 1 1)",
        "(memory 1 1) (memory 1 1)",
    ],
)
def test_memory_declaration_profile_is_explicit(declaration):
    data = binary(f'(module {declaration} (func (export "main")))')
    with pytest.raises(WasmError, match="Memory section"):
        compile_wasm(data)


@pytest.mark.parametrize(
    "body",
    [
        "i32.const 0 i32.load drop",
        "i32.const 0 i32.const 1 i32.store",
        "memory.size drop",
        "i32.const 0 memory.grow drop",
        "unreachable i32.load drop",
    ],
)
def test_memory_instructions_require_memory_even_in_unreachable_code(body):
    data = binary(f'(module (func (export "main") {body}))')
    with pytest.raises(WasmError, match="declared memory"):
        compile_wasm(data)


@pytest.mark.parametrize(
    "operation,alignment",
    [("load", 8), ("load8_u", 2), ("load16_s", 4), ("store", 8), ("store8", 2), ("store16", 4)],
)
def test_invalid_alignment_annotations_are_rejected(operation, alignment):
    extra = "i32.const 1" if operation.startswith("store") else ""
    result = "" if operation.startswith("store") else "(result i32)"
    data = binary(
        f'(module (memory 1 1) (func (export "main") {result} '
        f"i32.const 0 {extra} i32.{operation} align={alignment}))"
    )
    with pytest.raises(wasmtime.WasmtimeError):
        wasmtime.Module(wasmtime.Engine(), data)
    with pytest.raises(WasmError, match="alignment"):
        compile_wasm(data)


@pytest.mark.parametrize(
    "declaration",
    [
        '(data "passive")',
        '(data (memory 1) (i32.const 0) "x")',
        '(data (i32.add (i32.const 0) (i32.const 1)) "x")',
    ],
)
def test_unsupported_data_modes_and_offsets_are_rejected(declaration):
    data = binary(f'(module (memory 1 1) {declaration} (func (export "main")))')
    with pytest.raises(WasmError):
        compile_wasm(data)


@pytest.mark.parametrize(
    "wat",
    [
        '(module (export "memory" (memory 0)) (func (export "main")))',
        '(module (memory 1 1) (export "memory" (memory 1)) (func (export "main")))',
        '(module (memory (export "same") 1 1) (func (export "same")))',
    ],
)
def test_missing_memory_and_duplicate_export_names_are_rejected(wat):
    with pytest.raises(WasmError):
        compile_wasm(binary(wat))


def test_noncanonical_memory_flags_are_not_unsigned_leb_values():
    data = binary('(module (memory 1 1) (func (export "main")))')
    data = section(data, 5, b"\x01\x81\x00\x01\x01")
    with pytest.raises(wasmtime.WasmtimeError):
        wasmtime.Module(wasmtime.Engine(), data)
    with pytest.raises(WasmError, match="Memory section"):
        compile_wasm(data)


def test_all_memory_instructions_lower_to_expected_backend_codes():
    operations = {
        "load": Op.LOAD,
        "load8_s": Op.LOAD8_S,
        "load8_u": Op.LOAD8_U,
        "load16_s": Op.LOAD16_S,
        "load16_u": Op.LOAD16_U,
        "store": Op.STORE,
        "store8": Op.STORE8,
        "store16": Op.STORE16,
    }
    for name, operation in operations.items():
        store = name.startswith("store")
        extra, result = ("i32.const 1", "") if store else ("", "(result i32)")
        data = binary(
            f'(module (memory 1 1) (func (export "main") {result} '
            f"i32.const 0 {extra} i32.{name} offset=17 align=1))"
        )
        instructions = compile_wasm(data).instructions
        assert instructions[-2].op == operation
        assert instructions[-2].immediate == 17


def test_validation_precedes_data_initialization_failure():
    data = binary('(module (memory 1 1) (data (i32.const -1) "x") (func (export "main") i32.add))')
    with pytest.raises(WasmError, match="underflow"):
        compile_wasm(data)
