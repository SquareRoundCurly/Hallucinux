"""Persistent memory, lifecycle and snapshots stay outside guest computation."""

import pytest
import torch
import wasmtime

from neural_vm import circuit, wasm_compiler, wasm_memory, wasm_neural, wasm_reference
from neural_vm import wasm_session as sessions
from neural_vm.wasm_types import MEMORY_BYTES, initial_state

ACCUMULATOR = """(module
  (memory (export "memory") 1 1)
  (func (export "main") (param $delta i32) (result i32)
    i32.const 0 i32.const 0 i32.load local.get $delta i32.add i32.store
    i32.const 0 i32.load))
"""

LIFECYCLE = """(module
  (import "env" "putchar" (func $putchar (param i32)))
  (memory (export "memory") 1 1)
  (data (i32.const 16) "initial")
  (func (export "main") (param $value i32) (param $mode i32) (result i32)
    i32.const 0 local.get $value i32.store
    i32.const 65 call $putchar
    local.get $mode i32.const 1 i32.eq
    if
      i32.const 65535 i32.load drop
    end
    local.get $mode i32.const 2 i32.eq
    if
      loop $forever br $forever end
    end
    i32.const 0 i32.load))
"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _compile(source):
    return wasm_neural.compile_model(wasm_compiler.compile_wasm(bytes(wasmtime.wat2wasm(source))))


@pytest.fixture(scope="module")
def accumulator():
    return _compile(ACCUMULATOR)


@pytest.fixture(scope="module")
def lifecycle():
    return _compile(LIFECYCLE)


def test_accumulator_persistence_snapshot_and_reset(accumulator, tmp_path):
    session = sessions.WasmSession(accumulator)
    assert session.call([5])["return_value"] == 5
    assert session.call([7])["return_value"] == 12
    path = tmp_path / "snapshot.nvs"
    sessions.save_session(session, path)
    assert path.stat().st_size == sessions.SNAPSHOT_BYTES < 70_000
    checkpoint = tmp_path / "model.pt"
    wasm_neural.save_model(accumulator, checkpoint)
    reloaded = wasm_neural.load_model(checkpoint)
    resumed = sessions.load_session(reloaded, path)
    assert resumed.call([3])["return_value"] == 15
    assert session.call([0])["return_value"] == 12
    resumed.reset()
    assert resumed.call([3])["return_value"] == 3
    assert session.memory_bytes()[:4] == (12).to_bytes(4, "little")
    assert torch.equal(accumulator.initializer, torch.zeros_like(accumulator.initializer))


def test_live_memory_is_exact_previous_output_with_fresh_core(accumulator, monkeypatch):
    session = sessions.WasmSession(accumulator)
    calls = []
    outputs = []

    def observe_before(model, args):
        calls.append(args[0])

    def observe_after(model, args, result):
        outputs.append(result)

    def forbidden(*args, **kwargs):
        raise AssertionError("live memory was rebuilt through a byte codec")

    monkeypatch.setattr(sessions, "encode_memory", forbidden)
    before_hook = accumulator.register_forward_pre_hook(observe_before)
    after_hook = accumulator.register_forward_hook(observe_after)
    try:
        first = session.call([5])
        split = len(calls)
        second = session.call([7])
    finally:
        before_hook.remove()
        after_hook.remove()
    assert first["return_value"] == 5 and second["return_value"] == 12
    assert calls[split][1] is outputs[split - 1][1]
    assert torch.equal(calls[split][0], wasm_neural.encode_state(initial_state([7], 1)))
    assert all(calls[index][1] is outputs[index - 1][1] for index in range(1, len(calls)))


def test_instances_are_isolated_and_reset_restores_data(lifecycle):
    first, second = sessions.WasmSession(lifecycle), sessions.WasmSession(lifecycle)
    first.call([42, 0], memory_inputs=[(16, b"changed")])
    assert first.memory_bytes()[16:23] == b"changed"
    assert second.memory_bytes()[16:23] == b"initial"
    assert second.call([9, 0])["return_value"] == 9
    assert first.memory_bytes()[:4] == (42).to_bytes(4, "little")
    first.reset()
    assert first.memory_bytes() == lifecycle.memory_image


def test_trap_retains_writes_and_stdout_and_next_call_starts_fresh(lifecycle, tmp_path):
    session = sessions.WasmSession(lifecycle)
    trapped = session.call([42, 1], return_memory=True)
    assert trapped["status"] == "trap"
    assert trapped["error"] == "MEMORY_OUT_OF_BOUNDS"
    assert trapped["stdout_bytes"] == [65]
    assert trapped["return_value"] is None
    assert bytes.fromhex(trapped["memory_hex"])[:4] == (42).to_bytes(4, "little")
    path = tmp_path / "trapped.nvs"
    sessions.save_session(session, path)
    resumed = sessions.load_session(lifecycle, path)
    assert resumed.memory_bytes() == session.memory_bytes()
    for instance in (session, resumed):
        result = instance.call([7, 0])
        assert result["status"] == "halted"
        assert result["stdout_bytes"] == [65]
        assert result["return_value"] == 7


def test_step_limit_aborts_core_but_retains_writes_and_supports_snapshot(lifecycle, tmp_path):
    session = sessions.WasmSession(lifecycle)
    result = session.call([99, 2], max_steps=30)
    assert result["status"] == "step_limit"
    assert result["steps"] == 30
    assert result["error"] == "OK"
    assert result["stdout_bytes"] == [65]
    assert result["return_value"] is None
    assert session.memory_bytes()[:4] == (99).to_bytes(4, "little")
    path = tmp_path / "budget.nvs"
    sessions.save_session(session, path)
    resumed = sessions.load_session(lifecycle, path)
    assert resumed.call([3, 0])["return_value"] == 3
    assert session.call([8, 0])["return_value"] == 8


def test_zero_budget_overlays_inputs_without_guest_execution(accumulator):
    session = sessions.WasmSession(accumulator)
    result = session.call([9], max_steps=0, memory_inputs=[(100, b"xy")])
    assert result["status"] == "step_limit" and result["steps"] == 0
    assert result["stdout_bytes"] == []
    assert session.memory_bytes()[100:102] == b"xy"
    assert session.call([1])["return_value"] == 1


@pytest.mark.parametrize(
    "inputs",
    [
        [(1, b"x"), (65536, b"y")],
        [(0, bytearray(b"x"))],
        [(-1, b"")],
        [(True, b"x")],
        [(1, b"x"), (0,)],
        ["not a pair"],
    ],
)
def test_invalid_input_batch_is_atomic(accumulator, inputs):
    session = sessions.WasmSession(accumulator)
    session.call([8])
    before = session.memory_bytes()
    with pytest.raises(ValueError):
        session.call([1], memory_inputs=inputs)
    assert session.memory_bytes() == before
    assert session.call([1])["return_value"] == 9


@pytest.mark.parametrize("parameters,budget", [([], 10), ([1 << 32], 10), ([1], -1), ([1], True)])
def test_invalid_call_does_not_apply_input(accumulator, parameters, budget):
    session = sessions.WasmSession(accumulator)
    before = session.memory_bytes()
    with pytest.raises(ValueError):
        session.call(parameters, budget, memory_inputs=[(0, b"abcd")])
    assert session.memory_bytes() == before


def test_input_overlap_order_and_boundary(accumulator):
    session = sessions.WasmSession(accumulator)
    session.call([0], memory_inputs=[(100, b"abcd"), (102, b"XY"), (65535, b"z"), (65536, b"")])
    assert session.memory_bytes()[100:104] == b"abXY"
    assert session.memory_bytes()[-1:] == b"z"


@pytest.mark.parametrize("mutation", ["truncated", "extra", "version", "digest", "memory"])
def test_malformed_snapshot_rejected(accumulator, tmp_path, mutation):
    path = tmp_path / "session.nvs"
    sessions.save_session(sessions.WasmSession(accumulator), path)
    data = bytearray(path.read_bytes())
    if mutation == "truncated":
        data.pop()
    elif mutation == "extra":
        data.append(0)
    elif mutation == "version":
        data[0] = 0
    elif mutation == "digest":
        data[len(sessions.SNAPSHOT_MAGIC)] = ord("z")
    else:
        data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(ValueError, match="snapshot"):
        sessions.load_session(accumulator, path)


def test_snapshot_bound_to_program_weights_and_metadata(accumulator, lifecycle, tmp_path):
    path = tmp_path / "session.nvs"
    sessions.save_session(sessions.WasmSession(accumulator), path)
    with pytest.raises(ValueError, match="different model"):
        sessions.load_session(lifecycle, path)
    old_name = accumulator.export_name
    try:
        accumulator.export_name = "other"
        with pytest.raises(ValueError, match="different model"):
            sessions.load_session(accumulator, path)
    finally:
        accumulator.export_name = old_name


def test_mutated_frozen_model_is_rejected(accumulator, tmp_path):
    session = sessions.WasmSession(accumulator)
    old = accumulator.fetch.program_weight[0, 0].item()
    try:
        accumulator.fetch.program_weight[0, 0] = old + 1
        with pytest.raises(ValueError, match="model weights or metadata changed"):
            session.call([1])
        with pytest.raises(ValueError, match="model weights or metadata changed"):
            sessions.save_session(session, tmp_path / "session.nvs")
        with pytest.raises(ValueError, match="model weights or metadata changed"):
            session.reset()
    finally:
        accumulator.fetch.program_weight[0, 0] = old


def test_changed_topology_with_shared_weights_is_rejected(accumulator):
    session = sessions.WasmSession(accumulator)
    original_layers = len(accumulator.transition.layers)
    try:
        accumulator.transition.layers.append(accumulator.transition.layers[0])
        with pytest.raises(ValueError, match="model weights or metadata changed"):
            session.call([1])
    finally:
        del accumulator.transition.layers[original_layers:]


def test_failed_atomic_save_preserves_previous_snapshot(accumulator, tmp_path, monkeypatch):
    path = tmp_path / "session.nvs"
    session = sessions.WasmSession(accumulator)
    sessions.save_session(session, path)
    original = path.read_bytes()
    session.call([3])

    def fail_replace(*args):
        raise OSError("replacement failed")

    monkeypatch.setattr(sessions.os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        sessions.save_session(session, path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_loaded_session_requires_no_source_compiler_or_oracle(accumulator, tmp_path, monkeypatch):
    model_path, session_path = tmp_path / "model.pt", tmp_path / "session.nvs"
    wasm_neural.save_model(accumulator, model_path)
    session = sessions.WasmSession(accumulator)
    session.call([5])
    sessions.save_session(session, session_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("session execution invoked a compiler or oracle")

    for module, name in (
        (wasm_compiler, "compile_wasm"),
        (wasm_neural, "compile_model"),
        (wasm_neural, "build_transition"),
        (wasm_memory, "build_memory_control"),
        (wasm_memory, "build_load_extension"),
        (circuit.Circuit, "__init__"),
        (circuit.CompiledCircuit, "__init__"),
        (wasm_reference, "step"),
        (wasm_reference, "_step"),
        (wasm_reference, "run"),
        (wasmtime.Module, "__init__"),
        (wasmtime.Func, "__call__"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    loaded = sessions.load_session(wasm_neural.load_model(model_path), session_path)
    assert loaded.call([7])["return_value"] == 12
    assert len(loaded.memory_bytes()) == MEMORY_BYTES


def test_same_session_reentrancy_rejected(accumulator, tmp_path):
    session = sessions.WasmSession(accumulator)
    with session._idle():
        for operation in (
            lambda: session.call([1]),
            session.reset,
            session.memory_bytes,
            lambda: sessions.save_session(session, tmp_path / "session.nvs"),
        ):
            with pytest.raises(RuntimeError, match="already executing"):
                operation()


def test_sessions_require_memory_model():
    model = _compile('(module (func (export "main") (result i32) i32.const 1))')
    with pytest.raises(ValueError, match="declared memory"):
        sessions.WasmSession(model)
