"""The specialization experiment distinguishes inputs, weights and oracle state."""

import pytest
import torch

from neural_vm import specialization_verification as verification
from neural_vm.neural_cpu import MEMORY
from neural_vm.programs import input_sum_program, sum_initial_state
from neural_vm.reference import run


@pytest.mark.parametrize("value", [0, 1, 10, 127, 255])
def test_fixed_sum_uses_initial_memory(value):
    state = sum_initial_state(value)
    state.memory[0] = 123  # The guest program, rather than the host, clears the accumulator.
    result = run(input_sum_program(), state, max_steps=5000)
    answer = value * (value + 1) // 2 % 256
    assert result.outputs == [answer]
    assert result.final_state.memory[:2] == [answer, 0]
    assert result.final_state.halted
    assert not result.final_state.error
    assert len(result.trace) - 1 == 17 * value + 10


@pytest.mark.parametrize("value", [-1, 256, 1.5, True])
def test_sum_input_rejects_non_byte(value):
    with pytest.raises(ValueError):
        sum_initial_state(value)


def test_saved_model_is_reused_and_partial_verification_is_labeled(tmp_path, monkeypatch):
    compile_calls = 0
    load_calls = 0
    original_compile = verification.compile_program
    original_load = verification.load_specialized

    def counted_compile(program):
        nonlocal compile_calls
        compile_calls += 1
        return original_compile(program)

    def counted_load(path):
        nonlocal load_calls
        load_calls += 1
        return original_load(path)

    monkeypatch.setattr(verification, "compile_program", counted_compile)
    monkeypatch.setattr(verification, "load_specialized", counted_load)
    previous_threads = torch.get_num_threads()
    report = verification.verify_specialization(
        tmp_path / "sum.pt", inputs=[0, 1, 2, 10], batch_size=3
    )
    assert compile_calls == load_calls == 1
    assert report["status"] == "passed"
    assert not report["milestone_targets_met"]
    assert report["total_instruction_steps_per_model"] == 261
    assert report["bit_exact_divergences"] == 0
    assert report["summations"]["10"]["output"] == 55
    assert report["checkpoint_bytes"] == (tmp_path / "sum.pt").stat().st_size
    assert len(report["checkpoint_sha256"]) == 64
    assert torch.get_num_threads() == previous_threads


def test_full_state_comparison_detects_unrelated_memory_corruption(tmp_path, monkeypatch):
    original_load = verification.load_specialized

    def corrupted_load(path):
        model = original_load(path)
        original_forward = model.forward

        def corrupt(state):
            result = original_forward(state)
            result[:, MEMORY.start + 8 * 15] = 1
            return result

        model.forward = corrupt
        return model

    monkeypatch.setattr(verification, "load_specialized", corrupted_load)
    previous_threads = torch.get_num_threads()
    with pytest.raises(AssertionError, match="Specialized CPU state divergence for N=0"):
        verification.verify_specialization(tmp_path / "sum.pt", inputs=[0])
    assert torch.get_num_threads() == previous_threads


@pytest.mark.parametrize("inputs", [[], [0, 0], [-1], [256], [True]])
def test_verification_rejects_invalid_input_sets(tmp_path, inputs):
    with pytest.raises(ValueError, match="distinct integers"):
        verification.verify_specialization(tmp_path / "sum.pt", inputs=inputs)


@pytest.mark.parametrize("batch_size", [0, -1, True])
def test_verification_rejects_invalid_batch_size(tmp_path, batch_size):
    with pytest.raises(ValueError, match="batch_size"):
        verification.verify_specialization(tmp_path / "sum.pt", inputs=[0], batch_size=batch_size)
