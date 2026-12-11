"""Saved memory models retain initial data and perform guest accesses themselves."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import wasmtime

from neural_vm import (
    circuit,
    wasm_compiler,
    wasm_execution,
    wasm_memory,
    wasm_neural,
    wasm_reference,
)
from neural_vm.wasm_types import MEMORY_BYTES, initial_state

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "wasm"


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_loaded_memory_executes_without_compilers_or_oracles_and_resets(tmp_path, monkeypatch):
    path = tmp_path / "string.pt"
    wasm_neural.save_model(
        wasm_neural.compile_model(
            wasm_compiler.compile_wasm((EXAMPLES / "memory_string.wasm").read_bytes())
        ),
        path,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Guest memory execution invoked a compiler or oracle")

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
    model = wasm_neural.load_model(path)
    initializer = model.initializer.detach().clone()
    encodings, decodings = [], []

    def encode_once(state):
        encodings.append(True)
        return wasm_neural.encode_full_state(state)

    def decode_once(state):
        decodings.append(True)
        return wasm_neural.decode_full_state(state)

    monkeypatch.setattr(wasm_execution, "encode_full_state", encode_once)
    monkeypatch.setattr(wasm_execution, "decode_full_state", decode_once)
    first = wasm_execution.run_wasm(model, [0, 72], return_memory=True)
    second = wasm_execution.run_wasm(model, [4, 0], return_memory=True)
    third = wasm_execution.run_wasm(model, [0, 87], memory_inputs=[(64, b"world\0")])
    assert first["stdout_text"] == "Hello\n"
    assert second["stdout_text"] == "hell"
    assert third["stdout_text"] == "World"
    assert len(bytes.fromhex(first["memory_hex"])) == MEMORY_BYTES
    assert bytes.fromhex(second["memory_hex"])[64] == ord("h")
    assert torch.equal(model.initializer, initializer)
    assert len(encodings) == len(decodings) == 3


def test_memory_cli_in_fresh_process_with_input_buffer_and_source_removed(tmp_path):
    source = tmp_path / "source.wasm"
    source.write_bytes((EXAMPLES / "memory_string.wasm").read_bytes())
    checkpoint = tmp_path / "model.pt"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "compile-wasm",
            str(source),
            "--checkpoint",
            str(checkpoint),
        ],
        capture_output=True,
        check=True,
    )
    source.unlink()
    data = tmp_path / "input.bin"
    data.write_bytes(b"world\0")
    memory = tmp_path / "memory.bin"
    report = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "run-wasm",
            "--checkpoint",
            str(checkpoint),
            "--args",
            "0",
            "87",
            "--memory-input",
            f"64:{data}",
            "--memory-output",
            str(memory),
            "--report",
            str(report),
            "--stdout",
        ],
        capture_output=True,
        check=True,
    )
    assert result.stdout == b"World"
    assert len(memory.read_bytes()) == MEMORY_BYTES
    assert memory.read_bytes()[64:70] == b"World\0"
    assert json.loads(report.read_text())["return_value"] == 5


def test_initialization_input_bounds_and_empty_tail():
    image = bytes(MEMORY_BYTES)
    assert initial_state([], 0, image, [(MEMORY_BYTES, b"")]).memory == image
    for patches in ([(MEMORY_BYTES, b"x")], [(-1, b"")], [(0, bytearray(b"x"))]):
        with pytest.raises(ValueError):
            initial_state([], 0, image, patches)
    with pytest.raises(ValueError, match="declared memory"):
        initial_state([], 0, None, [(0, b"x")])


def test_tampered_memory_checkpoint_rejects_nonbinary_initializer(tmp_path):
    program = wasm_compiler.compile_wasm((EXAMPLES / "memory_string.wasm").read_bytes())
    path = tmp_path / "model.pt"
    wasm_neural.save_model(wasm_neural.compile_model(program), path)
    payload = torch.load(path, weights_only=True)
    payload["initializer"][0, 0] = 0.5
    torch.save(payload, path)
    with pytest.raises(ValueError, match="initializer"):
        wasm_neural.load_model(path)


@pytest.mark.parametrize("phase", ["validation", "initialization"])
def test_cli_distinguishes_initialization_failure_from_invalid_binary(tmp_path, phase):
    source = tmp_path / "bad.wasm"
    binary = (
        b"not wasm"
        if phase == "validation"
        else bytes(
            wasmtime.wat2wasm(
                '(module (memory 1 1) (data (i32.const 65536) "x") (func (export "main")))'
            )
        )
    )
    source.write_bytes(binary)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "compile-wasm",
            str(source),
            "--checkpoint",
            str(tmp_path / "bad.pt"),
        ],
        capture_output=True,
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["phase"] == phase


@pytest.mark.parametrize("weight", [None, torch.tensor(0.0)])
def test_malformed_instruction_projection_is_rejected(weight):
    with pytest.raises(ValueError, match="matrix"):
        wasm_neural.ProgramAttention(None, None, weight)
