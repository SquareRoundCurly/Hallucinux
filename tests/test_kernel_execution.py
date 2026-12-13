"""Frozen module save/load and persistent, suspended tensor execution."""

import pytest
import torch
import wasmtime

from neural_vm import kernel_neural
from neural_vm.circuit import weight_statistics
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import (
    KernelSession,
    load_kernel_session,
    run_kernel_state,
    save_kernel_session,
    validate_state,
)
from neural_vm.kernel_ir import Function, Instruction, Limits, Module
from neural_vm.kernel_neural import compile_kernel_model

LIMITS = Limits(call_depth=12, operand_values=32, locals_per_frame=8)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


ACCUMULATOR = """(module
  (global $sum (mut i64) (i64.const 0))
  (func $add (param i64 i64) (result i64) local.get 0 local.get 1 i64.add)
  (func (export "main") (param i64) (result i64)
    global.get $sum local.get 0 call $add global.set $sum global.get $sum))"""
RECURSION = """(module
  (func $f (export "main") (param i32) (result i64)
    local.get 0 i32.eqz if (result i64) i64.const 1 else
      local.get 0 i64.extend_i32_u
      local.get 0 i32.const 1 i32.sub call $f i64.mul end))"""


def build(source):
    return compile_kernel_model(
        compile_kernel_wasm(bytes(wasmtime.wat2wasm(source))), limits=LIMITS
    )


@pytest.mark.parametrize("deltas", [(1 << 32, 7), (1 << 53, 17, -1, (1 << 63) - 1)])
def test_source_free_model_restoration_and_persistent_globals(deltas, tmp_path, monkeypatch):
    model = build(ACCUMULATOR)
    assert weight_statistics(model)["trainable_coefficients"] == 0
    path = tmp_path / "model.pt"
    save_kernel_model(model, path)
    identity = model_fingerprint(model)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction during restore or inference")

    monkeypatch.setattr(kernel_neural, "_controller", forbidden)
    monkeypatch.setattr(kernel_neural, "compile_kernel_model", forbidden)
    monkeypatch.setattr(kernel_neural, "emit_word_operation", forbidden)
    restored = load_kernel_model(path)
    assert model_fingerprint(restored) == identity
    session = KernelSession(restored)
    total = 0
    for delta in deltas:
        total = (total + delta) & ((1 << 64) - 1)
        result = session.call(parameters=[delta])
        assert result.status == "returned"
        assert result.return_values[0].bits == total
        validate_state(restored, result.state)
    snapshot = tmp_path / "session.pt"
    save_kernel_session(session, snapshot)
    cloned = load_kernel_session(restored, snapshot)
    assert cloned.call(parameters=[3]).return_values[0].bits == (total + 3) & ((1 << 64) - 1)
    assert session.call(parameters=[7]).return_values[0].bits == (total + 7) & ((1 << 64) - 1)
    cloned.reset()
    assert cloned.call(parameters=[9]).return_values[0].bits == 9


def test_suspended_recursive_frames_survive_model_and_session_roundtrip(tmp_path):
    model = build(RECURSION)
    continuous = KernelSession(model).call(parameters=[7])
    session = KernelSession(model)
    first = session.call(parameters=[7], max_steps=20)
    assert first.status == "step_limit"
    assert first.state.control[0, 2] >= 3
    validate_state(model, first.state)
    with pytest.raises(RuntimeError, match="suspended"):
        session.call(parameters=[1])
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.pt"
    save_kernel_model(model, model_path)
    save_kernel_session(session, session_path)
    restored = load_kernel_session(load_kernel_model(model_path), session_path)
    second = restored.resume()
    assert second.status == "returned"
    assert first.steps + second.steps == continuous.steps
    assert second.return_values[0].bits == 5040
    assert all(
        torch.equal(a, b)
        for a, b in zip(second.state.tensors(), continuous.state.tensors(), strict=True)
    )
    validate_state(model, second.state)


def test_stdout_is_never_replayed_after_suspension_or_completion(tmp_path):
    function = Function(
        (),
        (),
        (),
        tuple(
            Instruction(op, immediate)
            for op, immediate in (
                ("i32.const", 65),
                ("out", 0),
                ("i32.const", 66),
                ("out", 0),
                ("return", 0),
            )
        ),
    )
    model = compile_kernel_model(Module((function,), exports={"main": 0}), limits=LIMITS)
    session = KernelSession(model)
    first = session.call(max_steps=2)
    assert first.status == "step_limit" and first.stdout == b"A"
    path = tmp_path / "session.pt"
    save_kernel_session(session, path)
    restored = load_kernel_session(model, path)
    last = restored.resume()
    assert last.stdout == b"B" and last.status == "returned"
    assert restored.resume().stdout == b""


def test_model_binding_rejects_other_weights_and_mutation(tmp_path):
    model = build(ACCUMULATOR)
    session = KernelSession(model)
    path = tmp_path / "session.pt"
    save_kernel_session(session, path)
    different = build(ACCUMULATOR.replace("i64.add", "i64.sub"))
    with pytest.raises(ValueError, match="different model"):
        load_kernel_session(different, path)
    with torch.no_grad():
        model.program.values.flatten()[0] += 1
    with pytest.raises(ValueError, match="changed"):
        session.call(parameters=[1])


def test_snapshot_cannot_change_an_immutable_global(tmp_path):
    model = build(
        '(module (global i64 (i64.const 7)) (func (export "main") (result i64) global.get 0))'
    )
    session = KernelSession(model)
    session.call()
    path = tmp_path / "snapshot.pt"
    save_kernel_session(session, path)
    payload = torch.load(path, weights_only=True)
    payload["state"][4][0, 0, 0] = 0
    payload["globals"] = payload["state"][4]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="immutable global"):
        load_kernel_session(model, path)


@pytest.mark.parametrize("corruption", ["fraction", "shape", "pc", "frame", "unused", "word"])
def test_invalid_snapshot_state_is_rejected(tmp_path, corruption):
    model = build(RECURSION)
    session = KernelSession(model)
    session.call(parameters=[4], max_steps=12)
    path = tmp_path / "snapshot.pt"
    save_kernel_session(session, path)
    payload = torch.load(path, weights_only=True)
    tensors = list(payload["state"])
    if corruption == "fraction":
        tensors[1][0, 0, 0] = 0.1
    elif corruption == "shape":
        tensors[2] = tensors[2][:, :1]
    elif corruption == "pc":
        tensors[0][0, 0] = 100000
    elif corruption == "frame":
        tensors[2][0, 0, 0] = 900
    elif corruption == "unused":
        tensors[1][0, -1, 0] = 1
    else:
        tensors[3][0, 0, 0, 40] = 1
    payload["state"] = tuple(tensors)
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_kernel_session(model, path)


def test_trap_retains_completed_global_write_and_can_start_another_call():
    source = """(module (global $g (mut i64) (i64.const 0))
      (func (export "trap") i64.const 9007199254740993 global.set $g unreachable)
      (func (export "main") (result i64) global.get $g))"""
    model = build(source)
    session = KernelSession(model)
    trapped = session.call("trap")
    assert trapped.status == "trap" and trapped.error == "unreachable"
    assert session.call().return_values[0].bits == 9007199254740993


def test_step_budget_and_boundary_validation():
    model = build(ACCUMULATOR)
    session = KernelSession(model)
    with pytest.raises(ValueError, match="max_steps"):
        session.call(parameters=[1], max_steps=-1)
    with pytest.raises(ValueError, match="argument count"):
        session.call(parameters=[])
    with pytest.raises(ValueError, match="input range"):
        session.call(parameters=[1 << 64])
    zero = session.call(parameters=[1], max_steps=0)
    assert zero.status == "step_limit" and zero.steps == 0
    assert session.resume().return_values[0].bits == 1
    idle = run_kernel_state(model, session.state, 10)
    assert idle.steps == 0 and idle.stdout == b""
