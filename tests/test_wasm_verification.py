"""Verification must catch internal and externally visible execution errors."""

import pytest
import torch

from neural_vm import wasm_verification as verification
from neural_vm.wasm_neural import LOCALS


def test_reduced_verification_reuses_one_checkpoint_and_checks_stdout(tmp_path, monkeypatch):
    compile_calls = load_calls = 0
    original_compile = verification.compile_model
    original_load = verification.load_model

    def counted_compile(program):
        nonlocal compile_calls
        compile_calls += 1
        return original_compile(program)

    def counted_load(path):
        nonlocal load_calls
        load_calls += 1
        return original_load(path)

    monkeypatch.setattr(verification, "compile_model", counted_compile)
    monkeypatch.setattr(verification, "load_model", counted_load)
    previous_threads = torch.get_num_threads()
    report = verification.verify_wasm(tmp_path, cases={"echo": [(255,), (256,)]})
    assert compile_calls == load_calls == 1
    assert not report["milestone_targets_met"]
    assert report["modules_verified"] == 1
    assert report["invocations_verified"] == 2
    assert report["max_state_bit_error"] == 0
    rows = report["modules"]["echo"]["invocations"]
    assert [row["stdout_hex"] for row in rows] == ["ff", "00"]
    assert all(row["result_u32"] is None and row["trap"] is None for row in rows)
    assert report["modules"]["echo"]["checkpoint_bytes"] == (tmp_path / "echo.pt").stat().st_size
    assert torch.get_num_threads() == previous_threads


def test_full_state_check_catches_unrelated_local_corruption(tmp_path, monkeypatch):
    original_load = verification.load_model

    def corrupted_load(path):
        model = original_load(path)
        original_forward = model.forward

        def corrupt(state):
            result = original_forward(state)
            result[:, LOCALS.stop - 1] = 1
            return result

        model.forward = corrupt
        return model

    monkeypatch.setattr(verification, "load_model", corrupted_load)
    previous_threads = torch.get_num_threads()
    with pytest.raises(AssertionError, match="state divergence at instruction 1"):
        verification.verify_wasm(tmp_path, cases={"echo": [(65,)]})
    assert torch.get_num_threads() == previous_threads


def test_external_runtime_comparison_catches_stdout_disagreement(tmp_path, monkeypatch):
    monkeypatch.setattr(
        verification,
        "_native_run",
        lambda *args: {"result": None, "stdout": b"wrong", "trap": None},
    )
    with pytest.raises(AssertionError, match="disagrees with Wasmtime"):
        verification.verify_wasm(tmp_path, cases={"echo": [(65,)]})


@pytest.mark.parametrize("cases", [{}, {"echo": []}, {"../echo": [(1,)]}])
def test_invalid_case_configuration(tmp_path, cases):
    with pytest.raises(ValueError):
        verification.verify_wasm(tmp_path, cases=cases)


def test_host_limit_cannot_report_success(tmp_path):
    with pytest.raises(AssertionError, match="exceeded 1 instructions"):
        verification.verify_wasm(tmp_path, cases={"echo": [(65,)]}, max_steps=1)
