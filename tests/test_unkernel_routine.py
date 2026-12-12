"""An original compiled kernel leaf remains unchanged and executes from weights."""

import hashlib
import json

import pytest
import torch
import wasmtime

from neural_vm import circuit, wasm_compiler, wasm_neural, wasm_reference
from neural_vm import unkernel_routine as routine
from neural_vm.wasm_audit import parse_audit_module
from neural_vm.wasm_execution import run_wasm


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_fixture_preserves_exact_original_body_and_signature():
    metadata = json.loads((routine.FIXTURES / "provenance.json").read_text())
    binary = (routine.FIXTURES / f"{routine.FUNCTION}.wasm").read_bytes()
    module = parse_audit_module(binary)
    assert len(module.functions) == 1
    function = module.functions[0]
    assert function.body_bytes == bytes.fromhex(metadata["body_hex"])
    assert hashlib.sha256(function.body_bytes).hexdigest() == routine.BODY_SHA256
    assert hashlib.sha256(binary).hexdigest() == routine.FIXTURE_SHA256
    assert module.types[function.type_index] == metadata["signature"]
    assert function.opcode_counts == {
        "local.get": 2,
        "i32.const": 2,
        "i32.eq": 2,
        "i32.and": 1,
        "end": 1,
    }
    assert not module.imports
    assert routine._wrap_body(function.body_bytes) == binary


def test_fixture_verification_is_explicitly_partial_without_full_artifact(tmp_path):
    result = routine.verify_unkernel_routine(tmp_path, seed_cases=0)
    assert result["status"] == "passed"
    assert result["artifact_body_verified"] is False
    assert result["milestone_targets_met"] is False
    assert result["invocations_verified"] == 185
    assert result["instruction_steps"] == 1480
    assert result["positive_results"] == 1
    assert result["negative_results"] == 184
    assert result["runtime_disagreements"] == result["state_divergences"] == 0


@pytest.mark.parametrize("seed_cases", [-1, True, 1.5])
def test_invalid_case_count_is_rejected(seed_cases):
    with pytest.raises(ValueError, match="seed_cases"):
        routine.routine_cases(seed_cases)


def test_corrupt_kernel_rejected_before_decoder(monkeypatch):
    def forbidden(*args):
        raise AssertionError("must reject an unpinned artifact before parsing it")

    monkeypatch.setattr(routine, "parse_audit_module", forbidden)
    with pytest.raises(ValueError, match="pinned SHA-256"):
        routine.extract_pinned_routine(b"not the pinned kernel")


@pytest.mark.parametrize("corruption", ["fixture", "provenance"])
def test_changed_retained_evidence_is_rejected(tmp_path, corruption):
    metadata = json.loads((routine.FIXTURES / "provenance.json").read_text())
    binary = (routine.FIXTURES / f"{routine.FUNCTION}.wasm").read_bytes()
    if corruption == "fixture":
        binary = binary[:-1] + b"\x00"
    else:
        metadata["function_index"] = 0
    (tmp_path / "provenance.json").write_text(json.dumps(metadata))
    (tmp_path / f"{routine.FUNCTION}.wasm").write_bytes(binary)
    with pytest.raises(ValueError, match="checksum|provenance"):
        routine.verify_unkernel_routine(tmp_path / "out", fixture_dir=tmp_path, seed_cases=0)


def test_saved_kernel_routine_needs_no_source_compiler_or_oracle(tmp_path, monkeypatch):
    source = tmp_path / "source.wasm"
    source.write_bytes((routine.FIXTURES / f"{routine.FUNCTION}.wasm").read_bytes())
    checkpoint = tmp_path / "routine.pt"
    wasm_neural.save_model(
        wasm_neural.compile_model(wasm_compiler.compile_wasm(source.read_bytes())), checkpoint
    )
    source.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("runtime invoked source extraction, compiler or oracle")

    for module, name in (
        (routine, "extract_pinned_routine"),
        (routine, "parse_audit_module"),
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
    model = wasm_neural.load_model(checkpoint)
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert run_wasm(model, [6, 35])["return_value"] == 1
    assert run_wasm(model, [6, 34])["return_value"] == 0
    assert run_wasm(model, [7, 35])["return_value"] == 0
    assert run_wasm(model, [-1, -1])["return_value"] == 0
