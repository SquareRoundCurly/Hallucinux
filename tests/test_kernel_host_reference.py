"""Function import indexing and explicit reference suspension, without fallback."""

import pytest
import wasmtime

from neural_vm.kernel_compiler import KernelCompileError, compile_kernel_wasm
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_reference import initial_state, resume_host, run


def compile_source(source):
    return compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)


SOURCE = """(module
 (import "external" "sum" (func $sum (param i64 i64) (result i64)))
 (global $answer (export "answer") (mut i64) (i64.const 0))
 (func (export "main") (param i64) (result i64)
  i64.const 7 local.get 0 call $sum global.set $answer global.get $answer))"""


def test_imports_keep_real_indices_frames_and_external_response_boundary():
    module = compile_source(SOURCE)
    assert len(module.functions) == 2 and module.exports == {"main": 1}
    assert module.global_exports == {"answer": 0}
    assert module.functions[0].host_import == ("external", "sum")
    suspended = run(module, initial_state(module, "main", [2**53 + 1]))
    assert suspended.status == "host_request"
    state = suspended.final_state
    assert len(state.frames) == 2 and state.frames[-1].function_index == 0
    assert state.frames[-1].pc == 1
    request = state.host_request
    assert (request.module, request.name) == ("external", "sum")
    assert [value.bits for value in request.parameters] == [7, 2**53 + 1]
    response = Value("i64", 2**53 + 8)
    resumed = resume_host(module, state, response)
    assert state.status == "host_request" and resumed.host_request is None
    final = run(module, resumed)
    assert final.status == "returned" and final.return_values == (response,)
    assert final.final_state.globals == [response]
    store = wasmtime.Store()
    callback = wasmtime.Func(
        store,
        wasmtime.FuncType(
            [wasmtime.ValType.i64(), wasmtime.ValType.i64()], [wasmtime.ValType.i64()]
        ),
        lambda left, right: left + right,
    )
    native = wasmtime.Instance(
        store, wasmtime.Module(store.engine, bytes(wasmtime.wat2wasm(SOURCE))), [callback]
    ).exports(store)
    assert native["main"](store, 2**53 + 1) == response.signed
    assert native["answer"].value(store) == response.signed


def test_imports_in_tables_exports_and_start_keep_original_indices():
    source = """(module
      (type $t (func (param i32) (result i32)))
      (import "x" "identity" (func $id (type $t)))
      (import "x" "init" (func $init))
      (export "identity" (func $id))
      (table 1 funcref) (elem (i32.const 0) $id)
      (start $init)
      (func (export "main") (param i32) (result i32)
        local.get 0 i32.const 0 call_indirect (type $t)))"""
    module = compile_source(source)
    assert module.start == 1 and module.table_elements == (0,)
    assert module.exports == {"identity": 0, "main": 2}
    init = run(module, initial_state(module, module.start))
    assert init.final_state.host_request.name == "init"
    assert run(module, resume_host(module, init.final_state)).status == "returned"
    call = run(module, initial_state(module, "main", [42]))
    assert call.final_state.host_request.parameters == (Value("i32", 42),)
    assert run(module, resume_host(module, call.final_state, Value("i32", 42))).return_values == (
        Value("i32", 42),
    )
    direct = run(module, initial_state(module, "identity", [9]))
    assert len(direct.final_state.frames) == 1
    assert run(module, resume_host(module, direct.final_state, Value("i32", 9))).return_values == (
        Value("i32", 9),
    )


def test_typed_float_response_is_raw_bits_and_mismatch_is_rejected():
    module = compile_source(
        '(module (import "x" "value" (func $f (result f64))) (export "main" (func $f)))'
    )
    state = run(module, initial_state(module, "main")).final_state
    with pytest.raises(ValueError, match="matching typed value"):
        resume_host(module, state, Value("i64", 0))
    result = run(module, resume_host(module, state, Value("f64", 0x7FF8000000000032)))
    assert result.return_values == (Value("f64", 0x7FF8000000000032),)
    with pytest.raises(ValueError, match="no suspended"):
        resume_host(module, result.final_state)


def test_host_return_capacity_failure_preserves_guest_operands():
    module = compile_source("""(module (import "x" "value" (func $f (result i32)))
      (func (export "main") (result i32) i32.const 1 call $f i32.add))""")
    limits = Limits(operand_values=1)
    state = run(module, initial_state(module, "main", limits=limits), limits=limits).final_state
    assert state.status == "host_request"
    failed = resume_host(module, state, Value("i32", 7), limits=limits)
    assert failed.status == "resource_limit" and failed.error == "operand_values"
    assert failed.operands == state.operands and failed.frames == state.frames


def test_function_imports_require_explicit_compiler_opt_in():
    binary = bytes(wasmtime.wat2wasm(SOURCE))
    with pytest.raises(KernelCompileError, match="allow_function_imports"):
        compile_kernel_wasm(binary)
    with pytest.raises(KernelCompileError, match="Boolean"):
        compile_kernel_wasm(binary, allow_function_imports=1)


def test_function_imports_do_not_change_defined_memory_handling():
    module = compile_source("""(module (import "x" "value" (func $f))
       (memory 1 1) (data (i32.const 0) "ok") (func (export "main") call $f))""")
    assert module.memory_image[:2] == b"ok"
    assert run(module, initial_state(module, "main")).status == "host_request"
