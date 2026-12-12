"""Verification observes actual session recurrence and persistent independent state."""

import pytest
import torch

from neural_vm import wasm_session_verification as verification
from neural_vm.wasm_session_verification import SessionCase, command_case


def test_accumulator_persistence_snapshot_reset_and_model_reuse(tmp_path, monkeypatch):
    compiled = loaded = 0
    original_compile = verification.compile_model
    original_load = verification.load_model

    def count_compile(program):
        nonlocal compiled
        compiled += 1
        return original_compile(program)

    def count_load(path):
        nonlocal loaded
        loaded += 1
        return original_load(path)

    monkeypatch.setattr(verification, "compile_model", count_compile)
    monkeypatch.setattr(verification, "load_model", count_load)
    previous_threads = torch.get_num_threads()
    report = verification.verify_sessions(
        tmp_path,
        cases={
            "session_accumulator": [
                SessionCase((5,)),
                SessionCase((7,)),
                SessionCase((3,), snapshot_before=True),
                SessionCase((2,), reset_before=True),
            ]
        },
    )
    assert compiled == loaded == 1
    assert report["status"] == "passed"
    assert not report["milestone_targets_met"]
    assert report["sequence_invocations"] == 4
    assert report["session_call_executions"] == 5
    assert report["persistent_wasmtime_comparisons"] == 4
    assert report["snapshot_continuations"] == 1
    assert report["resets"] == 1
    assert report["isolation_checks"] == 4
    assert report["memory_bytes_compared_per_state"] == 65536
    module = report["modules"]["session_accumulator"]
    assert [row["return_bits"] for row in module["invocations"]] == [5, 12, 15, 2]
    assert module["snapshots"][0]["bytes"] < 66000
    assert report["state_divergences"] == report["memory_divergences"] == 0
    assert torch.get_num_threads() == previous_threads


def test_guest_commands_run_with_persistent_native_and_reference_state(tmp_path):
    report = verification.verify_sessions(
        tmp_path,
        cases={
            "workspace": [
                command_case(b"write hi"),
                command_case(b"append \x00\xff!"),
                command_case(b"read", snapshot_before=True),
                command_case(b"write"),
                command_case(b"read"),
                command_case(b"read", reset_before=True),
            ]
        },
    )
    rows = report["modules"]["workspace"]["invocations"]
    assert [row["return_bits"] for row in rows] == [2, 5, 5, 0xFFFFFFFF, 5, 0]
    assert rows[2]["stdout_hex"] == rows[4]["stdout_hex"] == b"hi\x00\xff!".hex()
    assert rows[5]["stdout_hex"] == ""
    assert all(row["compared_with_wasmtime"] for row in rows)


def test_traps_budget_abort_and_snapshot_preserve_prior_writes(tmp_path):
    report = verification.verify_sessions(
        tmp_path,
        cases={
            "memory_bounds": [
                SessionCase((65532, 0x12345678)),
                SessionCase((0, 0xABCD)),
                SessionCase((65532, 0xAABBCCDD), max_steps=5),
                SessionCase((8, 3), snapshot_before=True),
                SessionCase((0, 7), reset_before=True),
            ]
        },
    )
    rows = report["modules"]["memory_bounds"]["invocations"]
    assert [row["status"] for row in rows] == ["trap", "halted", "step_limit", "halted", "halted"]
    assert rows[0]["error"] == "MEMORY_OUT_OF_BOUNDS"
    assert rows[2]["steps"] == 5
    assert all(row["stdout_hex"] == "41" for row in rows)
    assert [row["compared_with_wasmtime"] for row in rows] == [True, True, False, False, True]
    assert report["persistent_wasmtime_comparisons"] == 3


def test_saved_initializer_is_independently_checked(tmp_path, monkeypatch):
    original_load = verification.load_model

    def wrong_initializer(path):
        model = original_load(path)
        with torch.no_grad():
            model.initializer[-1, -1] = 1
        return model

    monkeypatch.setattr(verification, "load_model", wrong_initializer)
    with pytest.raises(AssertionError, match="initial memory disagrees with reference"):
        verification.verify_sessions(tmp_path, cases={"session_accumulator": [SessionCase((5,))]})


def test_untouched_memory_corruption_is_detected_after_first_actual_step(tmp_path, monkeypatch):
    original_load = verification.load_model

    def corrupted_load(path):
        model = original_load(path)
        original_forward = model.forward

        def corrupt(state):
            core, memory = original_forward(state)
            memory = memory.clone()
            memory[0, -1, -1] = 1
            return core, memory

        model.forward = corrupt
        return model

    monkeypatch.setattr(verification, "load_model", corrupted_load)
    previous_threads = torch.get_num_threads()
    with pytest.raises(AssertionError, match="memory divergence at instruction 1"):
        verification.verify_sessions(tmp_path, cases={"session_accumulator": [SessionCase((5,))]})
    assert torch.get_num_threads() == previous_threads


def test_native_memory_disagreement_is_detected(tmp_path, monkeypatch):
    original_call = verification._NativeSession.call

    def wrong_memory(self, case):
        result, stdout, fault, image = original_call(self, case)
        memory = bytearray(image)
        memory[-1] ^= 128
        return result, stdout, fault, bytes(memory)

    monkeypatch.setattr(verification._NativeSession, "call", wrong_memory)
    with pytest.raises(AssertionError, match="disagrees with persistent Wasmtime"):
        verification.verify_sessions(tmp_path, cases={"session_accumulator": [SessionCase((5,))]})


@pytest.mark.parametrize(
    "cases",
    [{}, {"workspace": []}, {"../outside": [SessionCase()]}, {"workspace": [(1, 2)]}],
)
def test_invalid_cases_are_rejected(tmp_path, cases):
    with pytest.raises(ValueError):
        verification.verify_sessions(tmp_path, cases=cases)


def test_unexpected_host_limit_cannot_report_success(tmp_path):
    with pytest.raises(AssertionError, match="exceeded 1 instructions"):
        verification.verify_sessions(
            tmp_path, cases={"session_accumulator": [SessionCase((5,))]}, max_steps=1
        )


def test_seeded_command_sequences_are_reproducible_and_keep_coverage_explicit():
    first = verification.default_cases(16)
    assert first == verification.default_cases(16)
    assert set(first) == {"session_accumulator", "workspace", "memory_bounds"}
    assert len(first["workspace"]) == len(verification.default_cases(0)["workspace"]) + 16
    assert any(case.snapshot_before for case in first["workspace"])
    assert any(case.reset_before for case in first["workspace"])
    assert any(case.max_steps is not None for case in first["memory_bounds"])


@pytest.mark.parametrize("arguments", [{"seed_commands": -1}, {"max_steps": 0}])
def test_invalid_verification_limits_are_rejected(tmp_path, arguments):
    with pytest.raises(ValueError):
        verification.verify_sessions(tmp_path, **arguments)
