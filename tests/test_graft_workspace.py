"""Small neural guest for testing shell transport, isolation and save/load."""

import pytest
import torch
import wasmtime

from neural_vm.graft_workspace import PROMPT, WorkspaceEngine, _response
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_driver import KernelDriver
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model

# Read a one-byte line, echo it, print the previous stored byte and store
# the first byte as the next answer. Both private state and RAM run in weights.
CONSOLE = r"""(module
  (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
  (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
  (memory 1 1)
  (global (export "wasm_host_irqs") i64 (i64.const 64))
  (data (i32.const 16) "\50\00\00\00\02\00\00\00")
  (data (i32.const 80) " \0d\0a")
  (data (i32.const 96) "A\0d\0a")
  (data (i32.const 128) "neural-linux# ")
  (func $out (param i32 i32)
    i32.const 0 local.get 0 i32.store
    i32.const 4 local.get 1 i32.store
    i32.const 1 i32.const 0 i32.const 1 i32.const 8 call $write drop)
  (func (export "_start")
    loop $again
      i32.const 128 i32.const 14 call $out
      i32.const 0 i32.const 16 i32.const 1 i32.const 24 call $read drop
      i32.const 81 i32.const 13 i32.store8
      i32.const 80 i32.const 3 call $out
      i32.const 96 i32.const 3 call $out
      i32.const 96 i32.const 80 i32.load8_u i32.store8
      br $again
    end))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def build(source=CONSOLE):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    return compile_kernel_model(
        module,
        limits=Limits(6, 12, 4),
        circuit_backend="compact",
        memory_backend="packed",
        table_storage="packed",
    )


@pytest.fixture()
def engine(tmp_path):
    model = build()
    path = tmp_path / "ready.pt"
    driver = KernelDriver(model, runner=FusedRunner(model))
    assert driver.run(500, stop_on_suffix=PROMPT).stdout == PROMPT
    driver.save(path)
    return WorkspaceEngine(model, path)


def test_persistent_session_and_unmodified_clean_copy(engine, tmp_path, monkeypatch):
    # A runner must not be reconstructed on every session or command.
    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected rebuild or reference execution")

    monkeypatch.setattr(FusedRunner, "__init__", forbidden)
    monkeypatch.setattr(wasmtime, "Module", forbidden)
    monkeypatch.setattr("neural_vm.kernel_reference.step", forbidden)
    first, clean = engine.open(), engine.open()
    result = engine.execute(first, "X")
    assert result.status == "console" and result.text == "A"
    assert result.stdout == b"X\r\nA\r\n" + PROMPT
    assert result.steps > 0 and result.seconds > 0 and result.host_calls == 4
    path = tmp_path / "subdir/session.pt"
    first.save(path)
    assert engine.execute(engine.open(path), "Y").text == "X"
    assert engine.execute(first, "Z").text == "X"
    assert engine.execute(first, "W").text == "Z"
    assert engine.execute(clean, "Y").text == "A"
    with pytest.raises(ValueError, match="overwrite"):
        first.save(engine.ready_path)
    first.discard()
    with pytest.raises(RuntimeError, match="restore"):
        first.save(path)
    with pytest.raises(RuntimeError, match="restore"):
        engine.execute(first, "X")


def test_reject_corrupt_or_non_prompt_snapshots(engine, tmp_path):
    for value in (0, 1, 2):
        payload = torch.load(engine.ready_path, weights_only=True)
        if value == 0:
            payload["runtime"]["host"]["state"]["stdin"] = {"__bytes_hex__": "58"}
        elif value == 1:
            payload["runtime"]["tasks"]["memory"][0, 0, 32] = 0  # prompt bytes 128..131
        else:
            payload["runtime"]["tasks"]["model"] = "0" * 64
        path = tmp_path / "invalid.pt"
        torch.save(payload, path)
        with pytest.raises(ValueError, match="idle shell|different model"):
            engine.open(path)
    state = engine.open()
    another = WorkspaceEngine(engine.kernel, engine.ready_path)
    with pytest.raises(ValueError, match="different engine"):
        another.execute(state, "Y")
    engine.kernel.transition.coefficients[0] += 1
    with pytest.raises(ValueError, match="changed"):
        engine.execute(state, "Y")


def test_abort_cannot_replay_or_overwrite_last_good_prompt(engine, tmp_path):
    state = engine.open()
    path = tmp_path / "session.pt"
    state.save(path)
    for command in ("", " ", "Y\n", "Y\x00", "Y\rZ", "echo neural-linux# "):
        with pytest.raises(ValueError, match="line|reserved"):
            engine.execute(state, command)
    with pytest.raises(ValueError, match="max_steps"):
        engine.execute(state, "X", max_steps=False)
    partial = engine.execute(state, "X", max_steps=1)
    assert partial.status == "step_limit" and partial.text == "" and partial.steps == 1
    with pytest.raises(RuntimeError, match="restore"):
        state.save(path)
    with pytest.raises(RuntimeError, match="restore"):
        engine.execute(state, "X")
    assert engine.execute(engine.open(path), "X").text == "A"


def test_reject_console_with_residual_input(engine):
    # The test guest consumes exactly two bytes. A longer line leaves pending
    # input even though the console has printed a correctly formed prompt.
    result = engine.execute(engine.open(), "XX")
    assert result.status == "framing_error" and result.text == ""
    assert result.stdout == b"X\r\nA\r\n" + PROMPT


def test_response_handles_cursor_query_echo_and_output_exactly():
    assert _response(b"\x1b[6ncat f\r\n alpha \r\nB\r\n" + PROMPT, b"cat f") == " alpha \nB"
    assert _response(b"echo x\r\necho x\r\n" + PROMPT, b"echo x") == "echo x"
    assert _response(b"true\r\n" + PROMPT, b"true") == ""
    with pytest.raises(ValueError, match="framing"):
        _response(b"unexpected\r\n" + PROMPT, b"true")
