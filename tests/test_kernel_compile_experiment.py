"""Whole frozen-graph capture preserves all state, without guest dispatch."""

import pytest
import torch
import wasmtime

from neural_vm.kernel_compile_experiment import assert_same_raw_state, compiled_transition
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model


def test_fullgraph_capture_preserves_typed_calls_branches_globals_and_memory():
    torch.set_num_threads(1)
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm("""(module
      (memory 1 1)
      (global $g (mut i64) (i64.const 9007199254740993))
      (func $sum (param i64) (result i64)
        local.get 0 global.get $g i64.add global.set $g global.get $g)
      (func (export "main") (param i32) (result i64)
        i32.const 8 local.get 0 i32.store
        i32.const 8 i32.load i32.const 3 i32.lt_u
        if (result i64) i64.const 1 else i64.const 4294967297 end call $sum))""")
        )
    )
    model = compile_kernel_model(
        module,
        limits=Limits(4, 8, 2),
        memory_backend="packed",
        memory_schedule="conditional",
        table_storage="packed",
        circuit_backend="compact",
    )
    compiled = compiled_transition(model, backend="aot_eager")
    with torch.inference_mode():
        for argument in (1, 7):
            state = model.initial_state("main", [argument])
            steps = 0
            while int(state.control[0, 3]) == 0:
                expected, actual = model(state), compiled(state)
                assert_same_raw_state(expected, actual, f"step {steps}")
                state = actual
                steps += 1
                assert steps < 40
            assert state.control[0, 3] == 1
            assert model.memory_module.decode(state.memory)[0][8:12] == argument.to_bytes(
                4, "little"
            )
            broken = state.clone()
            broken.control[0, 0] += 1
            with pytest.raises(AssertionError, match="raw tensor 0 differs"):
                assert_same_raw_state(state, broken, "injected mismatch")


def test_segmented_capture_keeps_integer_experts_and_original_model_unchanged():
    from neural_vm.kernel_checkpoint import model_fingerprint

    torch.set_num_threads(1)
    module = compile_kernel_wasm(
        bytes(
            wasmtime.wat2wasm("""(module
      (func (export "main") (param i64 i64) (result i64)
        local.get 0 local.get 1 i64.mul))""")
        )
    )
    model = compile_kernel_model(
        module, limits=Limits(2, 4, 2), circuit_backend="compact", integer_schedule="conditional"
    )
    original_expert = model.integer_experts
    fingerprint = model_fingerprint(model)
    compiled = compiled_transition(model, backend="aot_eager", scope="core")
    state = model.initial_state("main", [2**53 + 1, 3])
    with torch.inference_mode():
        while int(state.control[0, 3]) == 0:
            expected, actual = model(state), compiled(state)
            assert_same_raw_state(expected, actual, "segmented multiply")
            state = actual
    assert model.integer_experts is original_expert
    assert model_fingerprint(model) == fingerprint
