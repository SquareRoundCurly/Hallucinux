"""Public runtime and CLI execute saved neural weights without a Wasm engine."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import wasmtime

from neural_vm import circuit, wasm_execution, wasm_neural, wasm_reference
from neural_vm.wasm_types import initial_state

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "wasm"


def test_loaded_stdout_needs_neither_wasm_nor_compilers(tmp_path, monkeypatch):
    from neural_vm import wasm_compiler

    checkpoint = tmp_path / "stdout.pt"
    wasm_neural.save_model(
        wasm_neural.compile_model(
            wasm_compiler.compile_wasm((EXAMPLES / "stdout.wasm").read_bytes())
        ),
        checkpoint,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Neural execution called a compiler or conventional runtime")

    for module, name in (
        (wasm_compiler, "compile_wasm"),
        (wasm_neural, "compile_model"),
        (wasm_neural, "build_transition"),
        (circuit.Circuit, "__init__"),
        (circuit.CompiledCircuit, "__init__"),
        (wasm_reference, "step"),
        (wasm_reference, "_step"),
        (wasm_reference, "run"),
        (wasmtime.Module, "__init__"),
        (wasmtime.Func, "__call__"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    encodings = []
    decodings = []

    def encode_once(state):
        encodings.append(state)
        return wasm_neural.encode_state(state)

    def decode_once(state):
        decodings.append(state)
        return wasm_neural.decode_state(state)

    monkeypatch.setattr(wasm_execution, "encode_state", encode_once)
    monkeypatch.setattr(wasm_execution, "decode_state", decode_once)
    result = wasm_execution.run_wasm(wasm_neural.load_model(checkpoint), [6, 7])
    assert result["status"] == "halted"
    assert result["return_value"] == result["return_bits"] == 42
    assert bytes(result["stdout_bytes"]) == b"r=42\n"
    assert len(encodings) == len(decodings) == 1


def test_cli_separate_process_with_source_removed_and_raw_stdout(tmp_path):
    source = tmp_path / "stdout.wasm"
    source.write_bytes((EXAMPLES / "stdout.wasm").read_bytes())
    checkpoint = tmp_path / "saved" / "stdout.pt"
    compiled = subprocess.run(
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
    assert json.loads(compiled.stdout)["parameters"] == 2
    source.unlink()
    report = tmp_path / "run.json"
    loaded = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "run-wasm",
            "--checkpoint",
            str(checkpoint),
            "--args",
            "6",
            "7",
            "--stdout",
            "--report",
            str(report),
        ],
        capture_output=True,
        check=True,
    )
    assert loaded.stdout == b"r=42\n"
    assert json.loads(report.read_text())["return_bits"] == 42
    limited = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "run-wasm",
            "--checkpoint",
            str(checkpoint),
            "--args",
            "6",
            "7",
            "--stdout",
            "--max-steps",
            "1",
        ],
        capture_output=True,
    )
    assert limited.returncode == 1
    assert limited.stdout == b""
    assert b'"status": "step_limit"' in limited.stderr


def test_traps_preserve_stdout_emitted_before_them():
    from neural_vm.wasm_compiler import compile_wasm

    model = wasm_neural.compile_model(compile_wasm((EXAMPLES / "traps.wasm").read_bytes()))
    result = wasm_execution.run_wasm(model, [0])
    assert result["status"] == "trap"
    assert result["return_value"] is None
    assert result["stdout_bytes"] == [65]
    assert result["error"] == "UNREACHABLE"


@pytest.mark.parametrize(
    "parameters,count", [([], 1), ([0, 1], 1), ([True], 1), ([1 << 32], 1), ([-(1 << 31) - 1], 1)]
)
def test_invalid_arguments_are_rejected(parameters, count):
    with pytest.raises(ValueError):
        initial_state(parameters, count)
