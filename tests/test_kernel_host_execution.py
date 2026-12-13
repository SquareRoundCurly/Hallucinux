"""Real imported calls through neural frames, host transport and saved weights."""

import pytest
import torch
import wasmtime

from neural_vm import kernel_compiler, kernel_host, kernel_neural, kernel_reference
from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import (
    KernelSession,
    load_kernel_session,
    read_host_request,
    save_kernel_session,
    validate_state,
)
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_neural import compile_kernel_model

LIMITS = Limits(call_depth=4, operand_values=8, locals_per_frame=4)
TYPED_SOURCE = """(module
  (type $request (func (param i64 f32 f64) (result i64)))
  (import "external" "request" (func $request (type $request)))
  (import "external" "f32" (func $f32 (param f32) (result f32)))
  (import "external" "f64" (func $f64 (param f64) (result f64)))
  (import "external" "notify" (func $notify))
  (export "f32" (func $f32)) (export "f64" (func $f64))
  (export "notify" (func $notify))
  (start $notify)
  (table 1 funcref) (elem (i32.const 0) $request)
  (global $answer (export "answer") (mut i64) (i64.const 0))
  (func $bridge (type $request)
    local.get 0 local.get 1 local.get 2 i32.const 0 call_indirect (type $request))
  (func (export "main") (param i64 f32 f64) (result i64)
    i64.const 7 local.get 0 local.get 1 local.get 2 call $bridge
    i64.add global.set $answer global.get $answer))"""
MEMORY_SOURCE = """(module
  (import "external" "read" (func $read (param i32 i32) (result i32)))
  (memory (export "memory") 1 1)
  (data (i32.const 0) "ABCDEFGHIJKLMNOPQRSTUVWX")
  (data (i32.const 65532) "wxyz")
  (global $count (export "count") (mut i32) (i32.const 0))
  (func $bridge (result i32) i32.const 3 i32.const 9 call $read)
  (func (export "main") (result i64)
    i32.const 16 i32.const 90 i32.store8
    call $bridge global.set $count i32.const 1 i64.load))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(source, *, memory_backend="byte", limits=LIMITS):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    return compile_kernel_model(module, limits=limits, memory_backend=memory_backend)


@pytest.fixture(scope="module")
def typed_model():
    return build(TYPED_SOURCE)


@pytest.fixture(scope="module", params=["byte", "packed"])
def memory_model(request):
    return build(MEMORY_SOURCE, memory_backend=request.param)


def assert_same_state(left, right):
    assert all(torch.equal(a, b) for a, b in zip(left.tensors(), right.tensors(), strict=True))


def test_nested_indirect_import_preserves_exact_arguments_and_caller_operand(typed_model):
    args = (
        Value("i64", 0xFEDCBA9876543211),
        Value("f32", 0xFFC12345),
        Value("f64", 0x7FF8000000000032),
    )
    session = KernelSession(typed_model)
    pending = session.call(parameters=args)
    assert pending.status == "host_request" and pending.return_values == ()
    request = read_host_request(typed_model, pending.state)
    assert request == pending.host_request
    assert (request.function_index, request.module, request.name) == (0, "external", "request")
    assert request.parameters == args
    assert pending.state.control[0, 1:3].tolist() == [1, 3]
    assert pending.state.frames[0, :3, 0].tolist() == [6, 5, 1]
    validate_state(typed_model, pending.state)
    before = pending.state.clone()
    response = Value("i64", 0xFFFFFFFFFFFFFFFD)
    result = session.resume_host(response)
    assert result.status == "returned" and result.host_request is None
    assert result.return_values == (Value("i64", 4),)
    assert session.global_value("answer") == Value("i64", 4)
    assert result.state.control[0, 2] == 0
    assert_same_state(before, pending.state)
    validate_state(typed_model, result.state)


@pytest.mark.parametrize(
    "kind,argument,response",
    [
        ("f32", 0x80000000, 0xFFC12345),
        ("f64", 0x8000000000000000, 0x7FF8000000000032),
    ],
)
def test_exported_import_raw_float_payloads_survive_response(typed_model, kind, argument, response):
    session = KernelSession(typed_model)
    pending = session.call(kind, [Value(kind, argument)])
    assert pending.host_request.parameters == (Value(kind, argument),)
    assert pending.state.control[0, 2] == 1
    result = session.resume_host(Value(kind, response))
    assert result.status == "returned" and result.return_values == (Value(kind, response),)
    validate_state(typed_model, result.state)
    # Unsigned raw float bits are accepted too; Python floating values are not.
    session.call(kind, [argument])
    with pytest.raises(ValueError, match="bit pattern"):
        session.resume_host(1.0)
    assert session.resume_host(response).return_values == (Value(kind, response),)


def test_pending_request_cannot_be_bypassed_and_void_start_resumes(typed_model):
    session = KernelSession(typed_model)
    with pytest.raises(ValueError, match="no suspended"):
        session.resume_host()
    pending = session.initialize()
    assert pending.status == "host_request"
    assert pending.host_request.function_index == 3
    assert pending.host_request.name == "notify" and pending.host_request.parameters == ()
    before = pending.state.clone()
    with pytest.raises(RuntimeError, match="suspended"):
        session.call("notify")
    for _ in range(2):
        repeated = session.resume()
        assert repeated.status == "host_request" and repeated.steps == 0
        assert repeated.host_request == pending.host_request
        assert_same_state(before, repeated.state)
    with pytest.raises(ValueError, match="void"):
        session.resume_host(0)
    assert_same_state(before, session.state)
    result = session.resume_host(max_steps=0)
    assert result.status == "step_limit" and result.steps == 0
    assert result.host_request is None
    assert session.resume().return_values == ()
    assert session.state.control[0, 3] == 1
    with pytest.raises(ValueError, match="no suspended"):
        session.resume_host()
    with pytest.raises(ValueError, match="no suspended"):
        read_host_request(typed_model, session.state)
    session.call("notify")
    session.reset()
    with pytest.raises(ValueError, match="no suspended"):
        session.resume_host()


def patches_and_expected(before):
    patches = [(3, b"\x80\xff\x00\x02\x33\x55"), (5, b"XY"), (65535, b"\xa5"), (65536, b"")]
    expected = bytearray(before)
    for address, data in patches:
        expected[address : address + len(data)] = data
    return patches, bytes(expected)


def test_host_byte_patches_preserve_every_other_byte_and_guest_reads_them(memory_model):
    session = KernelSession(memory_model)
    pending = session.call()
    assert pending.status == "host_request"
    assert pending.host_request.parameters == (Value("i32", 3), Value("i32", 9))
    before = session.memory_bytes()
    assert before[16] == 90  # The guest write before suspension already happened.
    patches, expected = patches_and_expected(before)
    frozen_pending = pending.state.clone()
    resumed = session.resume_host(Value("i32", 9), memory_inputs=patches, max_steps=0)
    assert resumed.status == "step_limit" and resumed.steps == 0
    assert session.memory_bytes() == expected
    assert session.global_value("count") == Value("i32", 0)
    assert_same_state(pending.state, frozen_pending)
    completed = session.resume()
    assert completed.status == "returned"
    assert completed.return_values == (Value("i64", int.from_bytes(expected[1:9], "little")),)
    assert session.global_value("count") == Value("i32", 9)
    assert session.memory_bytes() == expected
    validate_state(memory_model, completed.state)


def test_invalid_responses_and_memory_patches_are_atomic(memory_model):
    session = KernelSession(memory_model)
    pending = session.call()
    before = pending.state.clone()
    original_bytes = session.memory_bytes()
    for response in (None, True, 1.0, 1 << 32, -(1 << 31) - 1, Value("i64", 9)):
        with pytest.raises(ValueError):
            session.resume_host(response, memory_inputs=[(0, b"changed")])
        assert session.state is pending.state
        assert_same_state(session.state, before)
        assert session.memory_bytes() == original_bytes
    invalid_patches = [
        (-1, b"x"),
        (65536, b"x"),
        (65535, b"xy"),
        (True, b"x"),
        (1.0, b"x"),
        (0, bytearray(b"x")),
        (0,),
        None,
    ]
    for patch in invalid_patches:
        with pytest.raises(ValueError, match="memory input"):
            session.resume_host(9, memory_inputs=[(0, b"changed"), patch])
        assert session.state is pending.state
        assert_same_state(session.state, before)
        assert session.memory_bytes() == original_bytes
    for steps in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_steps"):
            session.resume_host(9, memory_inputs=[(0, b"changed")], max_steps=steps)
        assert_same_state(session.state, before)
    assert session.resume_host(9).status == "returned"


def test_memory_input_requires_declared_memory(typed_model):
    session = KernelSession(typed_model)
    pending = session.call("notify")
    before = pending.state.clone()
    with pytest.raises(ValueError, match="declared memory"):
        session.resume_host(memory_inputs=[(0, b"")])
    assert_same_state(before, session.state)
    assert session.resume_host().status == "returned"


def test_paused_host_call_restores_from_weights_without_source_or_oracle(
    memory_model, tmp_path, monkeypatch
):
    session = KernelSession(memory_model)
    pending = session.call()
    patches, expected = patches_and_expected(session.memory_bytes())
    model_path, session_path = tmp_path / "model.pt", tmp_path / "paused.pt"
    save_kernel_model(memory_model, model_path)
    save_kernel_session(session, session_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("source, interpreter or semantic builder used after checkpoint")

    for module, names in (
        (kernel_compiler, ["compile_kernel_wasm"]),
        (kernel_neural, ["compile_kernel_model", "_controller", "emit_word_operation"]),
        (kernel_host, ["_build_return_control"]),
        (kernel_reference, ["step", "run", "resume_host"]),
        (wasmtime, ["wat2wasm", "Module", "Instance"]),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    restored_model = load_kernel_model(model_path)
    assert model_fingerprint(restored_model) == model_fingerprint(memory_model)
    assert all(not parameter.requires_grad for parameter in restored_model.parameters())
    restored = load_kernel_session(restored_model, session_path)
    assert_same_state(restored.state, pending.state)
    assert read_host_request(restored_model, restored.state) == pending.host_request
    assert restored.resume().steps == 0
    result = restored.resume_host(9, memory_inputs=patches)
    assert result.status == "returned"
    assert result.return_values == (Value("i64", int.from_bytes(expected[1:9], "little")),)
    assert restored.memory_bytes() == expected
    assert restored.global_value("count") == Value("i32", 9)
    original = session.resume_host(9, memory_inputs=patches)
    assert_same_state(result.state, original.state)
    assert result.steps == original.steps
    validate_state(restored_model, result.state)


def test_host_result_capacity_fault_preserves_suspended_frame_and_operands():
    model = build(
        """(module (import "external" "value" (func $value (result i32)))
          (func (export "main") (result i32) i32.const 1 call $value i32.add))""",
        limits=Limits(call_depth=2, operand_values=1, locals_per_frame=1),
    )
    session = KernelSession(model)
    pending = session.call()
    assert pending.status == "host_request"
    result = session.resume_host(7)
    assert result.status == "resource_limit" and result.error == "operand_values"
    assert result.steps == 0
    for name in ("operands", "frames", "locals", "globals"):
        assert torch.equal(getattr(result.state, name), getattr(pending.state, name))
    assert pending.state.control[0, 3] == 5


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_external_irq_inputs_after_initialization_survive_snapshot_and_calls(backend, tmp_path):
    model = build(
        """(module
          (import "external" "notify" (func $notify))
          (memory 1 1)
          (global $ready (export "ready") (mut i32) (i32.const 0))
          (func $init
            i32.const 32 i32.const 8 i32.store i32.const 1 global.set $ready)
          (start $init)
          (func (export "main") (result i32) i32.const 32 i32.load)
          (func (export "wait") call $notify))""",
        memory_backend=backend,
    )
    session = KernelSession(model)
    with pytest.raises(RuntimeError, match="completed guest call"):
        session.apply_external_inputs([(32, b"\x02")])
    initializing = session.initialize(max_steps=1)
    assert initializing.status == "step_limit"
    with pytest.raises(RuntimeError, match="completed guest call"):
        session.apply_external_inputs([(32, b"\x02")])
    initialized = session.resume()
    assert initialized.status == "returned"
    initial_state = initialized.state.clone()
    before = session.memory_bytes()
    assert int.from_bytes(before[32:36], "little") == 8
    # External IRQ transport preserves a different interrupt bit set by guest init.
    irq = int.from_bytes(before[32:36], "little") | 2
    session.apply_external_inputs([(32, irq.to_bytes(4, "little")), (65535, b"\xa5")])
    expected = bytearray(before)
    expected[32:36] = (10).to_bytes(4, "little")
    expected[65535] = 0xA5
    assert session.memory_bytes() == bytes(expected)
    assert session.global_value("ready") == Value("i32", 1)
    assert_same_state(initialized.state, initial_state)
    for name in ("control", "operands", "frames", "locals", "globals"):
        assert torch.equal(getattr(session.state, name), getattr(initial_state, name))
    patched = session.state
    with pytest.raises(ValueError, match="memory input"):
        session.apply_external_inputs([(0, b"changed"), (65536, b"invalid")])
    assert session.state is patched
    assert session.memory_bytes() == bytes(expected)
    snapshot = tmp_path / "initialized-with-irq.pt"
    save_kernel_session(session, snapshot)
    restored = load_kernel_session(model, snapshot)
    assert_same_state(restored.state, session.state)
    assert restored.call().return_values == (Value("i32", 10),)
    assert restored.memory_bytes() == bytes(expected)
    assert restored.global_value("ready") == Value("i32", 1)
    pending = restored.call("wait")
    assert pending.status == "host_request"
    with pytest.raises(RuntimeError, match="completed guest call"):
        restored.apply_external_inputs([(32, b"\x00")])
    assert restored.state is pending.state
    assert restored.resume_host().status == "returned"
