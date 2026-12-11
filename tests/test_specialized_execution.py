"""A saved program executes without a compiler, bytecode, or integer oracle."""

import json
import subprocess
import sys

import pytest
import torch

from neural_vm import circuit, encoding, execution, neural_cpu, programs, reference, specialization
from neural_vm.reference import Instruction, Opcode, State


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_loaded_runtime_needs_no_program_or_compiler(tmp_path, monkeypatch):
    checkpoint = tmp_path / "sum.pt"
    specialization.save_specialized(
        specialization.compile_program(programs.input_sum_program()), checkpoint
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Standalone execution called a compiler or reference interpreter")

    for module, name in (
        (specialization, "compile_program"),
        (neural_cpu, "build_transition"),
        (circuit.Circuit, "__init__"),
        (programs, "input_sum_program"),
        (encoding, "encode_program"),
        (execution, "encode_program"),
        (reference, "step"),
        (reference, "_step"),
        (reference, "run"),
    ):
        monkeypatch.setattr(module, name, forbidden)

    encodings = []
    decodings = []

    def encode_once(state):
        encodings.append(state)
        return encoding.encode_state(state)

    def decode_once(state):
        decodings.append(state)
        return encoding.decode_state(state)

    monkeypatch.setattr(execution, "encode_state", encode_once)
    monkeypatch.setattr(execution, "decode_state", decode_once)
    model = specialization.load_specialized(checkpoint)
    result = execution.run_specialized(model, State(memory=[0, 10] + [0] * 14))
    assert result["status"] == "halted"
    assert result["outputs"] == [55]
    assert result["final_state"]["memory"] == [55] + [0] * 15
    assert result["steps"] == 180
    assert len(encodings) == len(decodings) == 1


def test_specialized_step_budget_and_faults():
    model = specialization.compile_program([Instruction(Opcode.JMP, 0)])
    result = execution.run_specialized(model, max_steps=7)
    assert result["status"] == "step_limit"
    assert result["steps"] == 7
    assert result["final_state"]["error"] == "OK"
    invalid = specialization.compile_program([Instruction(255)])
    result = execution.run_specialized(invalid)
    assert result["status"] == "fault"
    assert result["final_state"]["error"] == "INVALID_OPCODE"


def test_cli_compile_then_run_in_separate_processes(tmp_path):
    checkpoint = tmp_path / "nested" / "sum.pt"
    compiled = subprocess.run(
        [sys.executable, "-m", "neural_vm", "compile-sum", "--checkpoint", str(checkpoint)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(compiled.stdout)["checkpoint_bytes"] == checkpoint.stat().st_size
    loaded = subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_vm",
            "run-specialized",
            "--checkpoint",
            str(checkpoint),
            "--n",
            "10",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(loaded.stdout)["outputs"] == [55]
