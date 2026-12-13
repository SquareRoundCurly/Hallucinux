"""Integrated typed CPU memory checked against independent Wasm and raw state."""

import pytest
import torch
import wasmtime

from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession, load_kernel_session, save_kernel_session
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import LOADS, STORES, compile_kernel_model
from neural_vm.kernel_reference import initial_state, step

LIMITS = Limits(call_depth=8, operand_values=16, locals_per_frame=8)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(source, **options):
    binary = bytes(wasmtime.wat2wasm(source))
    module = compile_kernel_wasm(binary, **options)
    return module, compile_kernel_model(module, limits=LIMITS), binary


def assert_memory(model, actual, expected):
    table = actual[0, : model.memory_module.layout.rows].reshape(-1)
    target = torch.frombuffer(bytearray(expected), dtype=torch.uint8).to(torch.float64)
    assert torch.equal(table[: len(expected)], target)
    assert torch.count_nonzero(table[len(expected) :]) == 0
    assert actual[0, model.memory_module.layout.rows, 0].item() == len(expected) // 65536


@pytest.mark.parametrize("operation,size", LOADS.items())
def test_packed_and_full_loads_are_exact_in_real_wasm(operation, size):
    kind = operation.split(".")[0]
    result_kind = "i" + kind[1:]
    reinterpret = f"{result_kind}.reinterpret_{kind}" if kind.startswith("f") else ""
    source = f"""(module (memory (export "memory") 1 1)
      (data (i32.const 16) "\\ff\\80\\fe\\dc\\ba\\98\\76\\ff")
      (func (export "main") (param i32) (result {result_kind})
        local.get 0 {operation} offset=3 {reinterpret}))"""
    module, model, binary = build(source)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    for address in (13, 14, 65536 - size - 3, 65536 - size - 2, -1):
        expected = initial_state(module, "main", [address], limits=LIMITS)
        state = model.initial_state(parameters=[address])
        for _ in range(3):
            state = model(state)
            expected = step(module, expected, LIMITS)
            assert_memory(model, state.memory, expected.memory)
        result = KernelSession(model).call(parameters=[address])
        try:
            value = native["main"](store, address)
        except wasmtime.Trap:
            assert result.status == "trap" and result.error == "memory_out_of_bounds"
        else:
            assert result.status == "returned" and result.return_values[0].signed == value


@pytest.mark.parametrize("operation,size", STORES.items())
def test_stores_and_bounds_preserve_every_other_byte(operation, size):
    kind = operation.split(".")[0]
    argument_kind = "i" + kind[1:]
    reinterpret = f"{kind}.reinterpret_{argument_kind}" if kind.startswith("f") else ""
    source = f"""(module (memory (export "memory") 1 1)
      (data (i32.const 0) "sentinel")
      (func (export "main") (param i32 {argument_kind})
        local.get 0 local.get 1 {reinterpret} {operation} offset=5))"""
    module, model, binary = build(source)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    session = KernelSession(model)
    for address, value in (
        (12, -1),
        (17, -(1 << (31 if kind.endswith("32") else 63))),
        (65536 - size - 5, 0x1234),
        (65536 - size - 4, 0x5678),
        (-1, 7),
    ):
        result = session.call(parameters=[address, value])
        try:
            native["main"](store, address, value)
        except wasmtime.Trap:
            assert result.status == "trap"
        else:
            assert result.status == "returned"
        assert_memory(model, result.state.memory, bytes(native["memory"].read(store)))
    assert session.memory_bytes()[:8] == b"sentinel"


def test_start_persistent_memory_and_suspended_snapshot_roundtrip(tmp_path):
    source = """(module (memory (export "memory") 2 2)
      (data (i32.const 65535) "\\ff\\01")
      (global $g (mut i64) (i64.const 0))
      (func $start i32.const 65536 i64.const 9007199254740993 i64.store)
      (start $start)
      (func $add (param i64) (result i64)
        i32.const 65536 i64.load local.get 0 i64.add)
      (func (export "main") (param i64) (result i64)
        i32.const 65536 local.get 0 call $add global.set $g
        global.get $g i64.store global.get $g))"""
    module, model, binary = build(source)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    session = KernelSession(model)
    assert session.memory_bytes() == module.memory_image
    assert session.initialize().status == "returned"
    assert session.memory_bytes() == bytes(native["memory"].read(store))
    first = session.call(parameters=[7], max_steps=5)
    assert first.status == "step_limit" and first.state.control[0, 2] == 2
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.pt"
    save_kernel_model(model, model_path)
    save_kernel_session(session, session_path)
    restored = load_kernel_session(load_kernel_model(model_path), session_path)
    done = restored.resume()
    assert done.return_values[0].signed == native["main"](store, 7)
    assert restored.memory_bytes() == bytes(native["memory"].read(store))
    assert restored.call(parameters=[3]).return_values[0].signed == native["main"](store, 3)
    assert restored.memory_bytes() == bytes(native["memory"].read(store))
    restored.reset()
    assert restored.memory_bytes() == module.memory_image


def test_size_and_fixed_grow_results_including_zero_page_memory():
    for pages in (0, 1, 3):
        source = f"""(module (memory {pages} {pages})
          (func (export "size") (result i32) memory.size)
          (func (export "main") (param i32) (result i32) local.get 0 memory.grow))"""
        _, model, _ = build(source)
        session = KernelSession(model)
        assert session.call("size").return_values[0].bits == pages
        for delta in (0, 1, -1):
            result = session.call(parameters=[delta])
            assert result.return_values[0].signed == (pages if delta == 0 else -1)
            assert len(session.memory_bytes()) == pages * 65536


def test_imported_memory_uses_explicit_bound_and_retains_initializers():
    source = """(module (import "env" "memory" (memory 1 20))
      (data (i32.const 65536) "\\a5")
      (func (export "main") (result i32) i32.const 65536 i32.load8_u))"""
    _, model, _ = build(source, imported_memory_pages=3)
    result = KernelSession(model).call()
    assert result.return_values[0].bits == 165
    assert result.state.memory.shape == (1, *model.memory_module.layout.state_shape)
