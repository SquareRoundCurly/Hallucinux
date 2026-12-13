"""The authentic-initializer harness preserves bytes and declares its limited scope."""

import hashlib

import pytest
import torch
import wasmtime

from neural_vm.kernel_initialization_probe import extract_initializer, verify_initializer
from neural_vm.wasm_audit import parse_audit_module


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


SOURCE = """(module (import "env" "memory" (memory 1 4))
 (data (i32.const 16) "initial data")
 (func $unused (param i64) (result i64) local.get 0)
 (func $init i32.const 18 i32.const 0 i32.const 5 memory.fill
   i32.const 65536 i32.const 0 i32.const 0 memory.fill)
 (start $init))"""


def test_extraction_preserves_whole_function_body_and_active_data():
    binary = bytes(wasmtime.wat2wasm(SOURCE))
    probe, provenance = extract_initializer(
        binary, expected_sha256=hashlib.sha256(binary).hexdigest(), pages=1
    )
    original, extracted = parse_audit_module(binary), parse_audit_module(probe)
    assert extracted.functions[0].body_bytes == original.functions[original.start].body_bytes
    assert extracted.data == original.data
    assert extracted.start is None
    assert provenance["source_defined_functions"] == 2
    assert provenance["retained_defined_functions"] == 1
    assert provenance["source_function_index"] == original.start


def test_saved_initializer_matches_two_oracles_and_keeps_scope_explicit(tmp_path):
    binary = bytes(wasmtime.wat2wasm(SOURCE))
    source = tmp_path / "source.wasm"
    source.write_bytes(binary)
    report = verify_initializer(
        source,
        expected_sha256=hashlib.sha256(binary).hexdigest(),
        pages=1,
        artifacts=tmp_path / "run",
        memory_backend="byte",
        memory_schedule="dense",
    )
    assert report["complete_kernel_compiled"] is False
    assert report["kernel_entry_executed"] is False
    assert report["weights"]["trainable_coefficients"] == 0
    assert [case["steps"] for case in report["cases"]] == [9, 9]
    assert report["cases"][0]["final_memory_sha256"] != report["cases"][1]["final_memory_sha256"]


def test_unpinned_or_unhandled_initializer_dependencies_fail():
    binary = bytes(wasmtime.wat2wasm(SOURCE))
    with pytest.raises(ValueError, match="SHA-256"):
        extract_initializer(binary, expected_sha256="0" * 64, pages=1)
    with pytest.raises(ValueError, match="pages"):
        extract_initializer(binary, expected_sha256=hashlib.sha256(binary).hexdigest(), pages=5)
    unsupported = bytes(wasmtime.wat2wasm("(module (memory 1) (func $init nop) (start $init))"))
    with pytest.raises(ValueError, match="dependencies"):
        extract_initializer(
            unsupported, expected_sha256=hashlib.sha256(unsupported).hexdigest(), pages=1
        )
