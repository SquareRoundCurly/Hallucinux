"""The memory verifier must inspect complete state, saved data and external results."""

import pytest
import torch

from neural_vm import wasm_memory_verification as verification
from neural_vm.wasm_memory_verification import MemoryCase


def test_reduced_verifier_reuses_saved_model_and_compares_every_byte(tmp_path, monkeypatch):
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
    report = verification.verify_memory(
        tmp_path,
        cases={"memory_access": [MemoryCase((1, 0x89ABCDEF)), MemoryCase((65532, 0x8000FF80))]},
    )
    assert compiled == loaded == 1
    assert report["status"] == "passed"
    assert not report["milestone_targets_met"]
    assert report["memory_bytes_compared_per_state"] == 65536
    assert report["completed_memory_accesses"] == 18
    assert report["memory_divergences"] == report["runtime_disagreements"] == 0
    assert report["full_memory_bytes_compared"] == (report["instruction_steps"] + 2) * 65536
    assert len(report["initialization_cases"]) == 7
    assert sum(case["initialization_failure"] for case in report["initialization_cases"]) == 3
    assert torch.get_num_threads() == previous_threads


def test_saved_initializer_is_independently_checked(tmp_path, monkeypatch):
    original_load = verification.load_model

    def wrong_initializer(path):
        model = original_load(path)
        with torch.no_grad():
            model.initializer[-1, -1] = 1
        return model

    monkeypatch.setattr(verification, "load_model", wrong_initializer)
    with pytest.raises(AssertionError, match="memory divergence at instruction 0"):
        verification.verify_memory(tmp_path, cases={"memory_access": [MemoryCase((1, 23))]})


def test_unrelated_memory_corruption_is_detected_after_first_step(tmp_path, monkeypatch):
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
        verification.verify_memory(tmp_path, cases={"memory_access": [MemoryCase((1, 23))]})
    assert torch.get_num_threads() == previous_threads


def test_external_final_memory_disagreement_is_detected(tmp_path, monkeypatch):
    original_native = verification._native_run

    def wrong_memory(*args):
        result = original_native(*args)
        memory = bytearray(result["memory"])
        memory[-1] ^= 128
        result["memory"] = bytes(memory)
        return result

    monkeypatch.setattr(verification, "_native_run", wrong_memory)
    with pytest.raises(AssertionError, match="disagrees with Wasmtime"):
        verification.verify_memory(tmp_path, cases={"memory_size": [MemoryCase((0,))]})


def test_runtime_input_buffer_and_trap_memory_match(tmp_path):
    report = verification.verify_memory(
        tmp_path,
        cases={
            "memory_sum": [MemoryCase((17, 2), ((17, b"\xff\xff\xff\xff\x02\x00\x00\x00"),))],
            "memory_bounds": [MemoryCase((65532, 0x12345678)), MemoryCase((65533, 0x12345678))],
        },
    )
    assert report["modules"]["memory_sum"]["invocations"][0]["result_u32"] == 1
    rows = report["modules"]["memory_bounds"]["invocations"]
    assert [row["trap"] for row in rows] == ["MEMORY_OUT_OF_BOUNDS"] * 2
    assert [row["completed_memory_accesses"] for row in rows] == [1, 0]
    assert [row["stdout_hex"] for row in rows] == ["41", "41"]


@pytest.mark.parametrize(
    "cases",
    [{}, {"memory_access": []}, {"../outside": [MemoryCase()]}, {"memory_access": [(1, 2)]}],
)
def test_invalid_cases_are_rejected(tmp_path, cases):
    with pytest.raises(ValueError):
        verification.verify_memory(tmp_path, cases=cases)


def test_host_limit_cannot_report_success(tmp_path):
    with pytest.raises(AssertionError, match="exceeded 1 instructions"):
        verification.verify_memory(
            tmp_path, cases={"memory_access": [MemoryCase((0, 0))]}, max_steps=1
        )


def test_seeded_case_generation_is_reproducible_and_spans_the_page():
    first = verification.default_cases(256)
    assert first == verification.default_cases(256)
    addresses = [case.parameters[0] for case in first["memory_access"][:256]]
    assert len(addresses) == 256
    assert min(addresses) < 1024
    assert max(addresses) > 64512
    assert all(0 <= address <= 65532 for address in addresses)
    assert set(first) == {
        "memory_access",
        "memory_sum",
        "memory_mutate",
        "memory_copy",
        "memory_string",
        "memory_bounds",
        "memory_offsets",
        "memory_size",
    }
