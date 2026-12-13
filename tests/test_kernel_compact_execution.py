"""Whole CPU equivalence and restoration with compact fixed circuit topology."""

import pytest
import torch
import wasmtime
from test_kernel_neural_review import compare

from neural_vm import kernel_neural
from neural_vm.compact_circuit import CompactCircuit
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_neural import compile_kernel_model


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_compact_cpu_memory_routing_experts_and_source_free_restore(tmp_path, monkeypatch):
    source = """(module
      (type $sig (func (param i64) (result i64)))
      (memory 1 1) (table 1 funcref)
      (global $last (mut i64) (i64.const 0))
      (func $calculate (type $sig)
        local.get 0 i64.const 3 i64.mul i64.const 2 i64.div_u
        global.set $last global.get $last)
      (elem (i32.const 0) $calculate)
      (func (export "main") (param i64) (result i64)
        i32.const 5 local.get 0 i32.const 0 call_indirect (type $sig) i64.store
        i32.const 19 i32.const 5 i32.const 8 memory.copy
        f64.const 6 f64.const 3 f64.div i64.reinterpret_f64 drop
        i32.const 19 i64.load))"""
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)))
    model = compile_kernel_model(
        module,
        limits=Limits(4, 8, 4),
        memory_backend="packed",
        memory_schedule="conditional",
        integer_schedule="conditional",
        float_schedule="conditional",
        table_storage="packed",
        circuit_backend="compact",
    )
    assert isinstance(model.transition, CompactCircuit)
    assert isinstance(model.routing, CompactCircuit)
    assert isinstance(model.memory_request, CompactCircuit)
    actual, expected = compare(model, module, [2**53 + 1])
    assert model.memory_module.decode(actual.memory)[0] == bytes(expected.memory)
    path = tmp_path / "compact.pt"
    save_kernel_model(model, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction during restore")

    monkeypatch.setattr(CompactCircuit, "__init__", forbidden)
    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    restored = load_kernel_model(path)
    assert KernelSession(restored).call(parameters=[10]).return_values == (Value("i64", 15),)
    session = KernelSession(restored)
    restored.transition.bounds = ()
    with pytest.raises(ValueError, match="model weights or metadata changed"):
        session.call(parameters=[10])
