"""The ordinary runtime must not depend on the correctness oracle."""

import torch

from neural_vm import reference
from neural_vm.execution import run_neural
from neural_vm.programs import long_loop_program, sum_program
from neural_vm.reference import Instruction


def test_neural_execution_does_not_call_reference(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("The runtime must not execute the reference interpreter")

    monkeypatch.setattr(reference, "step", forbidden)
    monkeypatch.setattr(reference, "_step", forbidden)
    monkeypatch.setattr(reference, "run", forbidden)
    with torch.inference_mode():
        result = run_neural(sum_program(10))
    assert result["status"] == "halted"
    assert result["outputs"] == [55]
    assert result["final_state"]["memory"][0] == 55


def test_step_limit_is_not_a_guest_fault():
    result = run_neural(long_loop_program(), max_steps=14)
    assert result["status"] == "step_limit"
    assert result["steps"] == 14
    assert result["final_state"]["memory"][0] == 2
    assert result["final_state"]["error"] == "OK"


def test_runtime_reports_guest_fault():
    result = run_neural([Instruction(255)])
    assert result["status"] == "fault"
    assert result["steps"] == 1
    assert result["final_state"]["error"] == "INVALID_OPCODE"
