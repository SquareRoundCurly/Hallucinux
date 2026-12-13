"""Frozen indirect-call/branch tables checked against integer and Wasm oracles."""

import pytest
import torch
import wasmtime
from test_kernel_neural_review import assert_state, compare

from neural_vm import kernel_compiler, kernel_neural, kernel_reference
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import (
    KernelSession,
    load_kernel_session,
    save_kernel_session,
    validate_state,
)
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import NeuralState, compile_kernel_model
from neural_vm.kernel_reference import ReferenceSession, initial_state, step

LIMITS = Limits(call_depth=8, operand_values=20, locals_per_frame=6)
DISPATCH = """(module
  (type $sig (func (param i64 i32) (result i64)))
  (type $equivalent (func (param i64 i32) (result i64)))
  (table 5 funcref)
  (global $sum (mut i64) (i64.const 9007199254740993))
  (func $add (type $sig) (local i64 i32)
    local.get 0 local.get 1 i64.extend_i32_s i64.add local.get 2 i64.add
    local.tee 2 global.set $sum global.get $sum)
  (func $sub (type $sig) local.get 0 local.get 1 i64.extend_i32_u i64.sub)
  (func $wrong (param i32 i32) (result i64) i64.const 42)
  (elem (i32.const 0) $add $sub $wrong)
  (func $wrapper (param i64 i32 i32) (result i64)
    i64.const 7 local.get 0 local.get 1 local.get 2 call_indirect (type $equivalent) i64.add)
  (func (export "main") (param i64 i32 i32) (result i64)
    local.get 0 local.get 1 local.get 2 call $wrapper))"""
RECURSION = """(module
  (type $sig (func (param i32) (result i64)))
  (table 1 1 funcref) (elem (i32.const 0) $recur)
  (func $recur (export "main") (type $sig)
    local.get 0 i32.eqz if (result i64) i64.const 9007199254740993 else
      local.get 0 i32.const 1 i32.sub i32.const 0 call_indirect (type $sig)
      i64.const 1 i64.add end))"""
BRANCH = """(module (func (export "main") (param i32) (result i64) (local i64)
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


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(source, limits=LIMITS):
    binary = bytes(wasmtime.wat2wasm(source))
    module = compile_kernel_wasm(binary)
    model = compile_kernel_model(module, limits=limits)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    return module, model, store, native


@pytest.fixture(scope="module")
def dispatch():
    return build(DISPATCH)


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5, 7, 8, 2**31 - 1, -1])
def test_indirect_targets_real_frames_and_traps_match_each_step(dispatch, index):
    module, model, store, native = dispatch
    actual, expected = compare(model, module, [2**53 + 1, -2, index])
    if expected.status == "returned":
        assert expected.results[0].signed == native["main"](store, 2**53 + 1, -2, index)
        validate_state(model, actual)
    else:
        assert expected.status == "trap"
        with pytest.raises(wasmtime.Trap) as trapped:
            native["main"](store, 2**53 + 1, -2, index)
        wanted = {
            "indirect_call_type_mismatch": wasmtime.TrapCode.BAD_SIGNATURE,
            "uninitialized_element": wasmtime.TrapCode.INDIRECT_CALL_TO_NULL,
            "table_out_of_bounds": wasmtime.TrapCode.TABLE_OUT_OF_BOUNDS,
        }
        assert trapped.value.trap_code == wanted[expected.error]


@pytest.mark.parametrize("count", [0, 1, 6, 8])
def test_indirect_recursion_and_call_capacity(count):
    module, model, store, native = build(RECURSION)
    _, expected = compare(model, module, [count])
    if count < LIMITS.call_depth:
        assert expected.results[0].signed == native["main"](store, count)
    else:
        assert expected.status == "resource_limit" and expected.error == "call_depth"


def test_indirect_traps_take_precedence_over_call_capacity():
    source = """(module (type $sig (func (result i64)))
      (table 3 funcref) (elem (i32.const 0) $value $wrong)
      (func $value (type $sig) i64.const 17)
      (func $wrong)
      (func (export "main") (param i32) (result i64)
        local.get 0 call_indirect (type $sig)))"""
    module, model, _, _ = build(source, Limits(call_depth=1, operand_values=3, locals_per_frame=1))
    for index, error in (
        (0, "call_depth"),
        (1, "indirect_call_type_mismatch"),
        (2, "uninitialized_element"),
        (3, "table_out_of_bounds"),
    ):
        _, expected = compare(model, module, [index])
        assert expected.error == error


def test_zero_length_table_traps_without_wrapping_lookup():
    source = """(module (type $sig (func)) (table 0 funcref)
      (func (export "main") (param i32) local.get 0 call_indirect (type $sig)))"""
    module, model, _, _ = build(source)
    for index in (0, 1, -1):
        _, expected = compare(model, module, [index])
        assert expected.error == "table_out_of_bounds"


@pytest.mark.parametrize("selector", [0, 1, 2, 3, 4, 2**31 - 1, -1])
def test_branch_table_uses_selected_target_height_and_default(selector):
    module, model, store, native = build(BRANCH)
    _, expected = compare(model, module, [selector])
    assert expected.results[0].signed == native["main"](store, selector)


def test_branch_table_loop_return_and_empty_vector():
    source = """(module (func (export "main") (param i32) (result i32) (local i32)
      block $done loop $next
        local.get 0 i32.eqz if br $done end
        local.get 0 i32.const 1 i32.sub local.set 0
        local.get 1 i32.const 1 i32.add local.set 1
        i32.const 0 br_table $next $done
      end end
      i32.const 123 local.get 1 i32.const 999 br_table 0))"""
    module, model, store, native = build(source)
    for count in (0, 1, 7):
        _, expected = compare(model, module, [count])
        assert expected.results[0].signed == native["main"](store, count)


def test_mixed_indirect_dispatch_lanes_do_not_affect_each_other(dispatch):
    module, model, _, _ = dispatch
    parameters = [(2**53 + 1, -2, index) for index in (0, 1, 2, 3, 5, -1)]
    states = [model.initial_state(parameters=args) for args in parameters]
    actual = NeuralState(
        *(torch.cat(rows) for rows in zip(*(s.tensors() for s in states), strict=True))
    )
    expected = [initial_state(module, "main", args, limits=LIMITS) for args in parameters]
    with torch.inference_mode():
        for _ in range(50):
            actual = model(actual)
            expected = [step(module, state, LIMITS) for state in expected]
            for index, oracle in enumerate(expected):
                lane = NeuralState(*(tensor[index : index + 1] for tensor in actual.tensors()))
                assert_state(model, module, lane, oracle)
            if all(state.status != "running" for state in expected):
                break
        else:
            raise AssertionError("batched indirect dispatch exceeded bound")


def test_table_start_and_memory_are_independent_tensor_paths():
    source = """(module
      (type $sig (func (param i64) (result i64)))
      (memory 1 1) (table 1 funcref) (elem (i32.const 0) $save)
      (func $save (type $sig)
        i32.const 65528 local.get 0 i64.store i32.const 65528 i64.load)
      (func $start i64.const 9007199254740993 i32.const 0 call_indirect (type $sig) drop)
      (start $start)
      (func (export "main") (param i64) (result i64)
        local.get 0 i32.const 0 call_indirect (type $sig)))"""
    module, model, store, native = build(source)
    actual = model.initial_state(model.start)
    expected = initial_state(module, module.start, limits=LIMITS)
    with torch.inference_mode():
        for _ in range(50):
            actual = model(actual)
            expected = step(module, expected, LIMITS)
            assert_state(model, module, actual, expected)
            assert model.memory_module.decode(actual.memory)[0] == expected.memory
            if expected.status != "running":
                break
    session, oracle = KernelSession(model), ReferenceSession(module)
    assert session.initialize().status == oracle.initialize().status == "returned"
    for value in (2**53 + 1, -1, 17):
        result = session.call(parameters=[value])
        assert result.return_values == oracle.call(parameters=[value]).return_values
        assert result.return_values[0].signed == native["main"](store, value)


@pytest.mark.parametrize("source, arguments", [(RECURSION, [6]), (BRANCH, [2])])
def test_source_free_table_model_and_suspended_frames_roundtrip(
    source, arguments, tmp_path, monkeypatch
):
    module, model, _, _ = build(source)
    continuous = KernelSession(model).call(parameters=arguments)
    session = KernelSession(model)
    first = session.call(parameters=arguments, max_steps=9)
    assert first.status == "step_limit"
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.pt"
    save_kernel_model(model, model_path)
    save_kernel_session(session, session_path)
    identity = model_fingerprint(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("source/semantic construction used during restoration or inference")

    for name in ("_controller", "_routing", "compile_kernel_model", "emit_word_operation"):
        monkeypatch.setattr(kernel_neural, name, forbidden)
    monkeypatch.setattr(kernel_compiler, "compile_kernel_wasm", forbidden)
    monkeypatch.setattr(kernel_reference, "step", forbidden)
    monkeypatch.setattr(wasmtime, "Instance", forbidden)
    restored = load_kernel_model(model_path)
    assert model_fingerprint(restored) == identity
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    resumed = load_kernel_session(restored, session_path).resume()
    assert resumed.status == continuous.status == "returned"
    assert first.steps + resumed.steps == continuous.steps
    assert resumed.return_values == continuous.return_values
    assert all(
        torch.equal(a, b)
        for a, b in zip(resumed.state.tensors(), continuous.state.tensors(), strict=True)
    )
    assert len(restored.function_metadata) == len(module.functions)


def test_table_weights_and_metadata_are_part_of_session_binding(dispatch, tmp_path):
    _, model, _, _ = dispatch
    session = KernelSession(model)
    path = tmp_path / "session.pt"
    save_kernel_session(session, path)
    different = build(DISPATCH.replace("$add $sub $wrong", "$sub $add $wrong"))[1]
    with pytest.raises(ValueError, match="different model"):
        load_kernel_session(different, path)
    checkpoint = tmp_path / "model.pt"
    save_kernel_model(model, checkpoint)
    payload = torch.load(checkpoint, weights_only=True)
    payload["metadata"]["table_size"] = model.table_size - 1
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="identity mismatch"):
        load_kernel_model(checkpoint)
