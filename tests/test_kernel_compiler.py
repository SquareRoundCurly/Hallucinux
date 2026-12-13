"""Typed non-inlining frontend checked against real Wasm, before neural integration."""

import pytest
import wasmtime

from neural_vm.kernel_compiler import KernelCompileError, compile_kernel_wasm
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_reference import ReferenceSession

ACCUMULATOR = """(module
  (global $sum (mut i64) (i64.const 0))
  (func $add (param i64 i64) (result i64)
    local.get 0 local.get 1 i64.add)
  (func $update (param i64) (result i64)
    global.get $sum local.get 0 call $add global.set $sum global.get $sum)
  (func (export "main") (param i64) (result i64) local.get 0 call $update))"""


def compiled(source):
    binary = bytes(wasmtime.wat2wasm(source))
    module = compile_kernel_wasm(binary)
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    native = wasmtime.Instance(store, wasmtime.Module(engine, binary), [])
    return module, store, native.exports(store)


def compare_calls(source, cases, export="main"):
    module, store, native = compiled(source)
    session = ReferenceSession(module)
    results = []
    for parameters in cases:
        run = session.call(export, parameters)
        assert run.status == "returned"
        expected = native[export](store, *parameters)
        assert [value.signed for value in run.return_values] == (
            [] if expected is None else [expected]
        )
        results.append(run)
    return results


def test_nested_i64_calls_persist_globals_and_do_not_inline():
    module, store, native = compiled(ACCUMULATOR)
    assert len(module.functions) == 3
    assert sum(i.op == "call" for f in module.functions for i in f.instructions) == 2
    first = ReferenceSession(module)
    for delta in (1 << 32, 7):
        result = first.call(parameters=[delta])
        assert result.return_values[0].signed == native["main"](store, delta)
    saved = first.snapshot()
    second = ReferenceSession(module)
    second.restore(saved)
    for delta in (3, 1 << 53, (1 << 63) - 1, -1):
        result = second.call(parameters=[delta])
        assert result.return_values[0].signed == native["main"](store, delta)
        assert max(len(state.frames) for state in result.trace) == 3
    assert first.snapshot() == saved
    assert second.snapshot() != saved
    second.reset()
    assert second.call(parameters=[3]).return_values[0].bits == 3


FACTORIAL = """(module
  (func $fac (export "main") (param i32) (result i64)
    local.get 0 i32.eqz
    if (result i64)
      i64.const 1
    else
      local.get 0 i64.extend_i32_u
      local.get 0 i32.const 1 i32.sub call $fac
      i64.mul
    end))"""


def test_recursive_calls_are_frames_not_expansion():
    results = compare_calls(FACTORIAL, [(i,) for i in range(9)])
    assert results[-1].return_values[0].bits == 40320
    assert max(len(state.frames) for state in results[-1].trace) == 9
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(FACTORIAL)))
    limited = ReferenceSession(module, Limits(call_depth=3)).call(parameters=[9])
    assert limited.status == "resource_limit"


def test_loop_and_conditional_branch_preserve_wasm_stack_cleanup():
    source = """(module (func (export "main") (param i32) (result i64)
      (local $sum i64)
      block $done loop $next
        local.get 0 i32.eqz br_if $done
        local.get $sum local.get 0 i64.extend_i32_u i64.add local.set $sum
        local.get 0 i32.const 1 i32.sub local.set 0
        br $next
      end end local.get $sum))"""
    results = compare_calls(source, [(0,), (1,), (5,), (20,)])
    assert results[-1].return_values[0].bits == 210
    cleanup = """(module (func (export "main") (param i32) (result i64)
      block $done (result i64)
        i32.const 123 i64.const 9 local.get 0 br_if $done
        drop drop i64.const 17
      end))"""
    assert [r.return_values[0].bits for r in compare_calls(cleanup, [(0,), (1,)])] == [17, 9]


def test_return_discards_temporary_operands_and_preserves_caller_stack():
    source = """(module
      (func $inner (param i64) (result i64)
        i32.const 123 local.get 0 return i64.const 0)
      (func (export "main") (param i64) (result i64)
        i64.const 7 local.get 0 call $inner i64.add))"""
    compare_calls(source, [(0,), (1 << 53,), (-1,)])


@pytest.mark.parametrize("op", ["div_s", "div_u", "rem_s", "rem_u"])
def test_division_traps_agree_with_native(op):
    source = f"""(module (func (export "main") (param i64 i64) (result i64)
      local.get 0 local.get 1 i64.{op}))"""
    module, store, native = compiled(source)
    for left, right in ((9, 2), (-9, 2), (-(1 << 63), -1), (7, 0)):
        result = ReferenceSession(module).call(parameters=[left, right])
        try:
            expected = native["main"](store, left, right)
        except wasmtime.Trap:
            assert result.status == "trap"
        else:
            assert result.status == "returned"
            assert result.return_values[0].signed == expected


@pytest.mark.parametrize(
    "source, message",
    [
        ("(module (func (result i64) i32.const 1))", "type mismatch"),
        ("(module (func i64.const 1 i32.const 2 i64.add drop))", "type mismatch"),
        ("(module (func local.get 0 drop))", "local index"),
        ("(module (func call 9))", "call target"),
        ("(module (global i64 (i64.const 0)) (func i64.const 2 global.set 0))", "immutable"),
        ("(module (func global.get 0 drop))", "global index"),
        ("(module (func (result i64) i32.const 1 if (result i64) i64.const 2 end))", "else"),
        ("(module (func br 1))", "branch label"),
        ("(module (func i32.const 1 i64.const 2 i32.const 0 select drop))", "select"),
        ("(module (memory 1 2) (func))", "fixed minimum=maximum"),
        ("(module (func $start (param i32)) (start $start))", "no parameters or results"),
        ("(module (func (result v128) v128.const i32x4 0 0 0 0))", "unsupported instruction"),
    ],
)
def test_invalid_or_unimplemented_modules_fail_explicitly(source, message):
    with pytest.raises(KernelCompileError, match=message):
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))


def test_unreachable_stack_polymorphism_and_invalid_unused_function():
    valid = '(module (func (export "main") (result i64) unreachable i64.add))'
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(valid)))
    assert ReferenceSession(module).call().status == "trap"
    invalid = '(module (func (export "main")) (func (result i64) i32.const 1))'
    with pytest.raises(KernelCompileError, match="type mismatch"):
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(invalid)))


def test_active_data_full_pages_overlaps_and_explicit_start():
    source = r"""(module
      (memory (export "memory") 2 2)
      (data (i32.const 5) "abcdef")
      (data (i32.const 7) "XY")
      (data (i32.const 131071) "Z")
      (global $runs (mut i64) (i64.const 0))
      (func $start
        global.get $runs i64.const 1 i64.add global.set $runs
        i32.const 0 i32.const 123 i32.store8)
      (start $start)
      (func (export "main") (result i64) global.get $runs))"""
    own, store, exports = compiled(source)
    assert own.memory_exports == ("memory",)
    assert len(own.memory_image) == 131072
    assert own.memory_image[:12] == b"\0" * 5 + b"abXYef\0"
    assert own.memory_image[-1:] == b"Z"
    session = ReferenceSession(own)
    assert session.call().return_values[0].bits == 0
    assert session.snapshot().memory[0] == 0
    session.initialize()
    assert session.snapshot().memory == bytes(exports["memory"].read(store))
    assert session.call().return_values[0].signed == exports["main"](store) == 1
    session.reset()
    assert session.snapshot().memory == own.memory_image
    assert session.call().return_values[0].bits == 0


@pytest.mark.parametrize(
    "kind, suffix",
    [("i32", suffix) for suffix in ("", "8_s", "8_u", "16_s", "16_u")]
    + [("i64", suffix) for suffix in ("", "8_s", "8_u", "16_s", "16_u", "32_s", "32_u")],
)
def test_integer_memory_access_matches_wasmtime_at_page_boundary(kind, suffix):
    size = int(suffix.split("_")[0]) // 8 if suffix else int(kind[1:]) // 8
    store_suffix = suffix.split("_")[0]
    source = f"""(module (memory (export "memory") 1 1)
      (func (export "main") (param i32 {kind}) (result {kind})
        local.get 0 local.get 1 {kind}.store{store_suffix}
        local.get 0 {kind}.load{suffix}))"""
    own, store, exports = compiled(source)
    session = ReferenceSession(own)
    for address, value in ((65536 - size, -2), (1, (1 << (int(kind[1:]) - 1)) - 1)):
        result = session.call(parameters=[address, value])
        assert result.status == "returned"
        assert result.return_values[0].signed == exports["main"](store, address, value)
        assert session.snapshot().memory == bytes(exports["memory"].read(store))
    before = session.snapshot()
    failed = session.call(parameters=[65537 - size, 1])
    with pytest.raises(wasmtime.Trap):
        exports["main"](store, 65537 - size, 1)
    assert failed.status == "trap"
    assert failed.final_state.error == "memory_out_of_bounds"
    assert session.snapshot() == before
    assert session.snapshot().memory == bytes(exports["memory"].read(store))


def test_offsets_do_not_wrap_and_memory_size_grow_is_fixed():
    source = """(module (memory 1 1)
      (func (export "main") (param i32) (result i32) local.get 0 i32.load8_u offset=1)
      (func (export "size") (result i32) memory.size)
      (func (export "grow") (param i32) (result i32) local.get 0 memory.grow))"""
    own, store, exports = compiled(source)
    session = ReferenceSession(own)
    assert session.call("size").return_values[0].signed == exports["size"](store) == 1
    for growth in (0, 1, -1):
        assert session.call("grow", [growth]).return_values[0].signed == exports["grow"](
            store, growth
        )
    for address in (65535, -1):
        assert session.call(parameters=[address]).status == "trap"
        with pytest.raises(wasmtime.Trap):
            exports["main"](store, address)
    zero = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm(
                '(module (memory 0 0) (func (export "main") (result i32) memory.size))'
            )
        )
    )
    assert zero.memory_image == b""
    assert ReferenceSession(zero).call().return_values[0].bits == 0


@pytest.mark.parametrize("op", ["copy", "fill"])
def test_bulk_memory_overlap_bounds_zero_length_and_atomic_traps(op):
    source = f"""(module (memory (export "memory") 1 1)
      (data (i32.const 0) "abcdefghijklmnopqrstuvwxyz")
      (func (export "main") (param i32 i32 i32)
        local.get 0 local.get 1 local.get 2 memory.{op}))"""
    own, store, exports = compiled(source)
    session = ReferenceSession(own)
    # Copy overlaps in both directions. Fill truncates its value to one byte.
    for args in ((1, 0, 20), (0, 1, 20), (12, 0x141, 5), (65536, 65536, 0), (0, 0, 65536)):
        result = session.call(parameters=args)
        exports["main"](store, *args)
        assert result.status == "returned"
        assert session.snapshot().memory == bytes(exports["memory"].read(store))
    for args in ((65530, 0, 10), (65537, 0, 0), (0, 0, -1)) + (
        ((0, 65530, 10), (0, 65537, 0)) if op == "copy" else ()
    ):
        before = session.snapshot()
        result = session.call(parameters=args)
        with pytest.raises(wasmtime.Trap):
            exports["main"](store, *args)
        assert result.status == "trap"
        assert result.final_state.error == "memory_out_of_bounds"
        assert session.snapshot() == before
        assert session.snapshot().memory == bytes(exports["memory"].read(store))


def test_imported_memory_requires_explicit_fixed_binding():
    source = """(module (import "env" "memory" (memory 1 3))
      (export "memory" (memory 0))
      (data (i32.const 65536) "x")
      (func (export "main") (result i32) memory.size))"""
    binary = bytes(wasmtime.wat2wasm(source))
    with pytest.raises(KernelCompileError, match="requires explicit"):
        compile_kernel_wasm(binary)
    for invalid in (0, 4, True, 2.0):
        with pytest.raises(KernelCompileError):
            compile_kernel_wasm(binary, imported_memory_pages=invalid)
    own = compile_kernel_wasm(binary, imported_memory_pages=2)
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    memory = wasmtime.Memory(store, wasmtime.MemoryType(wasmtime.Limits(2, 2)))
    native = wasmtime.Instance(store, wasmtime.Module(engine, binary), [memory])
    assert own.memory_image == bytes(memory.read(store))
    result = ReferenceSession(own).call()
    assert result.return_values[0].signed == native.exports(store)["main"](store) == 2


@pytest.mark.parametrize(
    "source, message",
    [
        ("(module (func i32.const 0 i32.load drop))", "declared memory"),
        ("(module (memory 1 1) (func i32.const 0 i32.load align=8 drop))", "alignment"),
        ("(module (memory 1 1) (func i32.const 0 i64.load8_u align=2 drop))", "alignment"),
        ("(module (memory 1 1) (func i32.const 0 i32.load offset=4294967296 drop))", "offset"),
        ("(module (memory 1 1) (func memory.size 1 drop))", "index zero"),
        ("(module (memory 1 1) (func i32.const 0 memory.grow 1 drop))", "index zero"),
        ("(module (memory 1 1) (func i32.const 0 i32.load 1 drop))", "index zero"),
        (
            "(module (memory 1 1) (func i32.const 0 i32.const 0 i32.const 0 memory.copy 0 1))",
            "index zero",
        ),
        (
            "(module (memory 1 1) (func i32.const 0 i32.const 0 i32.const 0 memory.fill 1))",
            "index zero",
        ),
        ('(module (memory 1 1) (data (i32.const 65536) "x") (func))', "would trap"),
        ('(module (memory 1 1) (data (i32.const -1) "") (func))', "would trap"),
        ('(module (memory 1 1) (data "x") (func))', "passive data"),
        ('(module (memory 1 1) (data (memory 1) (i32.const 0) "x") (func))', "index zero"),
        ('(module (data (i32.const 0) "x") (func))', "declared memory"),
        ("(module (memory 1) (func))", "fixed minimum=maximum"),
        ("(module (memory 2 1) (func))", "invalid memory32 limits"),
        ("(module (memory 65537 65537) (func))", "invalid memory32 limits"),
        ("(module (memory 4097 4097) (func))", "resource bound"),
        ("(module (memory 1 1) (memory 1 1) (func))", "only one memory"),
        ("(module (memory 1 1 shared) (func))", "unshared memory32"),
        ("(module (memory i64 1 1) (func))", "unshared memory32"),
        ('(module (import "other" "memory" (memory 1 1)) (func))', "env.memory"),
        ('(module (func) (export "bad" (memory 0)))', "invalid memory export"),
        (
            '(module (memory 1 1) (func (export "same")) (export "same" (memory 0)))',
            "duplicate export",
        ),
        ("(module (func) (start 9))", "invalid start function"),
    ],
)
def test_invalid_memory_configuration_and_encodings_fail_closed(source, message):
    with pytest.raises(KernelCompileError, match=message):
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))


def test_memory_resource_configuration_is_explicit():
    binary = bytes(wasmtime.wat2wasm("(module (memory 1 1) (func))"))
    for invalid in (-1, 65537, True, 1.0):
        with pytest.raises(KernelCompileError, match="max_memory_pages"):
            compile_kernel_wasm(binary, max_memory_pages=invalid)
    with pytest.raises(KernelCompileError, match="resource bound"):
        compile_kernel_wasm(binary, max_memory_pages=0)
    with pytest.raises(KernelCompileError, match="without a memory import"):
        compile_kernel_wasm(binary, imported_memory_pages=1)


def test_empty_active_data_at_boundary_and_start_trap_preserve_prior_writes():
    source = """(module (memory (export "memory") 1 1)
      (data (i32.const 65536) "")
      (func $start i32.const 3 i32.const 99 i32.store8 unreachable)
      (start $start)
      (func (export "main") (result i32) i32.const 3 i32.load8_u))"""
    own = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))
    session = ReferenceSession(own)
    assert session.call().return_values[0].bits == 0
    result = session.initialize()
    assert result.status == "trap" and result.final_state.error == "unreachable"
    assert session.call().return_values[0].bits == 99
    assert own.memory_image[3] == 0
    # An imported memory makes writes before a failing native start observable.
    imported = source.replace(
        '(memory (export "memory") 1 1)', '(import "env" "memory" (memory 1 1))'
    )
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    memory = wasmtime.Memory(store, wasmtime.MemoryType(wasmtime.Limits(1, 1)))
    with pytest.raises(wasmtime.Trap):
        wasmtime.Instance(store, wasmtime.Module(engine, imported), [memory])
    assert session.snapshot().memory == bytes(memory.read(store))


def test_indirect_calls_use_structural_signatures_real_frames_and_distinct_traps():
    source = """(module
      (type $a (func (param i64 i64) (result i64)))
      (type $equivalent (func (param i64 i64) (result i64)))
      (table (export "dispatch") 4 funcref)
      (global $calls (mut i64) (i64.const 0))
      (func $add (type $a) (local i64)
        global.get $calls i64.const 1 i64.add global.set $calls
        local.get 0 local.get 1 i64.add local.get 2 i64.add)
      (func $sub (type $a) local.get 0 local.get 1 i64.sub)
      (func $wrong (param i32) (result i32) local.get 0)
      (elem (i32.const 0) $add $sub $wrong)
      (func (export "main") (param i64 i64 i32) (result i64)
        i64.const 7 local.get 0 local.get 1 local.get 2
        call_indirect (type $equivalent) i64.add))"""
    own, store, exports = compiled(source)
    assert own.types[0] == own.types[1]
    assert own.table_elements == (0, 1, 2, None)
    assert own.table_exports == ("dispatch",)
    session = ReferenceSession(own)
    for args in ((2**53 + 1, 5, 0), (2**53 + 1, 7, 1), (-1, 2, 0)):
        result = session.call(parameters=args)
        assert result.return_values[0].signed == exports["main"](store, *args)
        assert max(len(state.frames) for state in result.trace) == 2
        assert len(result.final_state.operands) == 1
    assert session.snapshot().globals[0].bits == 2
    for index, error, native_error in (
        (2, "indirect_call_type_mismatch", wasmtime.TrapCode.BAD_SIGNATURE),
        (3, "uninitialized_element", wasmtime.TrapCode.INDIRECT_CALL_TO_NULL),
        (4, "table_out_of_bounds", wasmtime.TrapCode.TABLE_OUT_OF_BOUNDS),
        (-1, "table_out_of_bounds", wasmtime.TrapCode.TABLE_OUT_OF_BOUNDS),
    ):
        before = session.snapshot()
        result = session.call(parameters=[11, 12, index])
        with pytest.raises(wasmtime.Trap) as trapped:
            exports["main"](store, 11, 12, index)
        assert trapped.value.trap_code == native_error
        assert result.status == "trap" and result.final_state.error == error
        assert result.trace[-1].operands == result.trace[-2].operands
        assert result.trace[-1].frames == result.trace[-2].frames
        assert session.snapshot() == before


def test_indirect_recursion_obeys_call_capacity_without_inlining():
    source = """(module
      (type $sig (func (param i32) (result i64)))
      (table 1 1 funcref) (elem (i32.const 0) $recur)
      (func $recur (export "main") (type $sig)
        local.get 0 i32.eqz if (result i64) i64.const 9007199254740993 else
          local.get 0 i32.const 1 i32.sub i32.const 0 call_indirect (type $sig)
          i64.const 1 i64.add end))"""
    own, store, exports = compiled(source)
    assert len(own.functions) == 1
    assert sum(i.op == "call_indirect" for i in own.functions[0].instructions) == 1
    for count in (0, 1, 8):
        result = ReferenceSession(own).call(parameters=[count])
        assert result.return_values[0].signed == exports["main"](store, count)
        assert max(len(state.frames) for state in result.trace) == count + 1
    failed = ReferenceSession(own, Limits(call_depth=3)).call(parameters=[5])
    assert failed.status == "resource_limit" and failed.final_state.error == "call_depth"


def test_active_element_expressions_overlap_null_and_start_initialization():
    source = """(module
      (type $sig (func (result i64)))
      (table 4 9 funcref)
      (func $one (type $sig) i64.const 17)
      (func $two (type $sig) i64.const 22)
      (elem (i32.const 0) $one $one $one)
      (elem (table 0) (i32.const 1) funcref (ref.func $two) (ref.null func))
      (elem (i32.const 4) func)
      (global $g (mut i64) (i64.const 0))
      (func $start i32.const 1 call_indirect (type $sig) global.set $g)
      (start $start)
      (func (export "main") (result i64) global.get $g))"""
    own, store, exports = compiled(source)
    assert own.table_elements == (0, 1, None, None)
    session = ReferenceSession(own)
    assert session.call().return_values[0].bits == 0
    assert session.initialize().status == "returned"
    assert session.call().return_values[0].signed == exports["main"](store) == 22
    session.reset()
    assert session.call().return_values[0].bits == 0
    assert own.table_elements == (0, 1, None, None)


@pytest.mark.parametrize(
    "source, message",
    [
        ("(module (type (func)) (func i32.const 0 call_indirect (type 0)))", "declared table"),
        ("(module (table 1 funcref) (func i32.const 0 call_indirect (type 9)))", "type index"),
        (
            "(module (table 1 funcref) (func i32.const 0 call_indirect 1 (type 0)))",
            "table index zero",
        ),
        ("(module (table 1 funcref) (func i64.const 0 call_indirect (type 0)))", "type mismatch"),
        ("(module (table 1 externref) (func))", "table32 funcref"),
        ("(module (table i64 1 funcref) (func))", "table32 funcref"),
        ("(module (table 1 funcref) (table 1 funcref) (func))", "only one funcref"),
        ("(module (table 2 1 funcref) (func))", "invalid table limits"),
        ("(module (table 1048577 funcref) (func))", "resource bound"),
        ('(module (import "env" "table" (table 1 funcref)) (func))', "imported tables"),
        ("(module (func) (elem (i32.const 0) 0))", "declared table"),
        ("(module (table 1 funcref) (func) (elem (i32.const 1) 0))", "would trap"),
        ("(module (table 1 funcref) (func) (elem (i32.const -1) func))", "would trap"),
        (
            "(module (table 1 funcref) (func) (elem (table 1) (i32.const 0) func 0))",
            "table index zero",
        ),
        ("(module (table 1 funcref) (func) (elem (i32.const 0) 9))", "function index"),
        (
            "(module (table 1 funcref) (func) (elem (i32.const 0) funcref (ref.func 9)))",
            "function index",
        ),
        (
            "(module (table 1 funcref) (func) (elem (i32.const 0) externref (ref.null extern)))",
            "funcref type",
        ),
        ("(module (table 1 funcref) (func) (elem func 0))", "passive/declarative"),
        ("(module (table 1 funcref) (func) (elem declare func 0))", "passive/declarative"),
        ("(module (table 1 funcref) (func table.size drop))", "immutable table profile"),
        ("(module (table 1 funcref) (func unreachable table.set 0))", "immutable table profile"),
        ("(module (table 1 funcref) (func unreachable table.grow 0))", "immutable table profile"),
        ("(module (table 1 funcref) (func unreachable table.fill 0))", "immutable table profile"),
        ("(module (table 1 funcref) (func unreachable table.copy 0 0))", "immutable table profile"),
        ('(module (func) (export "bad" (table 0)))', "invalid table export"),
        (
            '(module (table 1 funcref) (func (export "same")) (export "same" (table 0)))',
            "duplicate export",
        ),
    ],
)
def test_invalid_or_mutable_table_profiles_fail_closed(source, message):
    with pytest.raises(KernelCompileError, match=message):
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))


def test_table_resource_configuration_and_zero_length_table():
    source = '(module (table 0 funcref) (func (export "main")))'
    binary = bytes(wasmtime.wat2wasm(source))
    own = compile_kernel_wasm(binary, max_table_elements=0)
    assert own.table_elements == ()
    for invalid in (-1, 2**32, True, 1.0):
        with pytest.raises(KernelCompileError, match="max_table_elements"):
            compile_kernel_wasm(binary, max_table_elements=invalid)


@pytest.mark.parametrize("selector", [0, 1, 2, 3, 2**31 - 1, -1])
def test_branch_table_keeps_target_specific_operand_heights(selector):
    source = """(module (func (export "main") (param i32) (result i64) (local i64)
      block $outer (result i64)
        i64.const 100
        block $middle (result i64)
          i32.const 200
          block $inner (result i64)
            i32.const 300 i64.const 9007199254740993 local.get 0
            br_table $inner $middle $inner $outer
          end
          local.set 1 drop local.get 1 i64.const 1 i64.add
        end
        i64.add
      end))"""
    own, store, exports = compiled(source)
    table = next(i for i in own.functions[0].instructions if i.op == "br_table")
    assert table.branch_heights == (2, 1, 2, 0)
    assert table.result_arity == 1
    result = ReferenceSession(own).call(parameters=[selector])
    assert result.return_values[0].signed == exports["main"](store, selector)


def test_branch_table_loop_function_return_and_empty_vector():
    source = """(module (func (export "main") (param i32) (result i32) (local i32)
      block $done loop $next
        local.get 0 i32.eqz if br $done end
        local.get 0 i32.const 1 i32.sub local.set 0
        local.get 1 i32.const 1 i32.add local.set 1
        i32.const 0 br_table $next $done
      end end
      i32.const 123 local.get 1 i32.const 999 br_table 0))"""
    results = compare_calls(source, [(0,), (1,), (7,)])
    assert [r.return_values[0].bits for r in results] == [0, 1, 7]


@pytest.mark.parametrize(
    "source, message",
    [
        ("(module (func i32.const 0 br_table 1))", "label depth"),
        ("(module (func i64.const 0 br_table 0))", "type mismatch"),
        (
            "(module (func (result i32) block i32.const 1 i32.const 0 "
            "br_table 0 1 end i32.const 0))",
            "identical result types",
        ),
        ("(module (func (result i64) i32.const 0 br_table 0))", "underflow"),
    ],
)
def test_invalid_branch_tables_fail_closed(source, message):
    with pytest.raises(KernelCompileError, match=message):
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))
