"""Extract and verify one unchanged compiled Linux function from pinned unkernel.

This is development evidence, not a Linux runtime. The isolated leaf function
uses only its two i32 arguments; no kernel state, host calls or devices are
substituted. Ordinary neural execution continues to use the existing runner.
"""

import hashlib
import json
import random
from pathlib import Path

from neural_vm.wasm_audit import parse_audit_module
from neural_vm.wasm_verification import verify_wasm

FIXTURES = Path(__file__).resolve().parents[2] / "examples" / "unkernel"
FUNCTION = "tcp_bpf_bypass_getsockopt"
SEED = 7007
KERNEL_SHA256 = "00c447f7a6ff672b773d002b7e917982f436cf188a5a858f680d78798e084b69"
BODY_SHA256 = "493393efec0f971a6bc94a48a3fe85be6fdedb22ab4c697b1158525341fbba6d"
FIXTURE_SHA256 = "c1e41f3eaddb7ef110c764a75ece0ce84573cc9570d7a0baf09f7ae8f2684c42"


def _u32(value: int) -> bytes:
    encoded = bytearray()
    while True:
        byte = value & 127
        value >>= 7
        encoded.append(byte | 128 if value else byte)
        if not value:
            return bytes(encoded)


def _section(index: int, data: bytes) -> bytes:
    return bytes([index]) + _u32(len(data)) + data


def _wrap_body(body: bytes) -> bytes:
    """Change only the module container; retain the complete original body."""
    return (
        b"\x00asm\x01\x00\x00\x00"
        + _section(1, b"\x01\x60\x02\x7f\x7f\x01\x7f")
        + _section(3, b"\x01\x00")
        + _section(7, b"\x01\x04main\x00\x00")
        + _section(10, b"\x01" + _u32(len(body)) + body)
    )


def extract_pinned_routine(kernel: bytes) -> bytes:
    """Require the pinned kernel, name, signature and unchanged function body."""
    if hashlib.sha256(kernel).hexdigest() != KERNEL_SHA256:
        raise ValueError("kernel artifact does not match the pinned SHA-256")
    module = parse_audit_module(kernel)
    matches = [function for function in module.functions if function.name == FUNCTION]
    if len(matches) != 1:
        raise ValueError("pinned routine name is missing or ambiguous")
    function = matches[0]
    if function.index != 12432 or module.types[function.type_index] != {
        "parameters": ["i32", "i32"],
        "results": ["i32"],
    }:
        raise ValueError("pinned routine index or signature changed")
    if hashlib.sha256(function.body_bytes).hexdigest() != BODY_SHA256:
        raise ValueError("pinned routine body changed")
    return _wrap_body(function.body_bytes)


def routine_cases(seed_cases: int = 128) -> list[tuple[int, int]]:
    """Positive, near-miss, all bit-flip and signed-boundary cases plus random pairs."""
    if type(seed_cases) is not int or seed_cases < 0:
        raise ValueError("seed_cases must be nonnegative")
    values = (0, 1, 5, 6, 7, 34, 35, 36, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)
    cases = [(left, right) for left in values for right in values]
    cases += [(6 ^ (1 << bit), 35) for bit in range(32)]
    cases += [(6, 35 ^ (1 << bit)) for bit in range(32)]
    rng = random.Random(SEED)
    cases += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(seed_cases)]
    # Deliberate overlaps remain in the report: they exercise repeatability.
    return cases


def verify_unkernel_routine(
    artifact_dir: str | Path,
    *,
    kernel_path: str | Path | None = None,
    seed_cases: int = 128,
    fixture_dir: str | Path = FIXTURES,
) -> dict[str, object]:
    """Check real artifact provenance, then one saved model against both oracles.

    Without kernel_path this only validates the small retained fixture. Reports
    explicitly distinguish that reduced check from artifact-backed acceptance.
    """
    cases = routine_cases(seed_cases)
    fixtures = Path(fixture_dir)
    metadata = json.loads((fixtures / "provenance.json").read_text())
    expected_metadata = {
        "function": FUNCTION,
        "function_index": 12432,
        "artifact_sha256": KERNEL_SHA256,
        "body_sha256": BODY_SHA256,
        "fixture_sha256": FIXTURE_SHA256,
    }
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        raise ValueError("retained provenance metadata does not match the pinned routine")
    binary = (fixtures / f"{FUNCTION}.wasm").read_bytes()
    if hashlib.sha256(binary).hexdigest() != FIXTURE_SHA256:
        raise ValueError("retained routine fixture checksum mismatch")
    if kernel_path is not None:
        extracted = extract_pinned_routine(Path(kernel_path).read_bytes())
        if extracted != binary:
            raise AssertionError("retained fixture differs from the original kernel body")
    artifacts = Path(artifact_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    # Keep the exact independently runnable module alongside the model evidence.
    (artifacts / f"{FUNCTION}.wasm").write_bytes(binary)
    report = verify_wasm(
        artifacts,
        cases={FUNCTION: cases},
        example_dir=artifacts,
    )
    rows = report["modules"][FUNCTION]["invocations"]
    for row in rows:
        level, optname = row["parameters"]
        expected = int(level == 6 and optname == 35)
        if row["result_u32"] != expected:
            raise AssertionError("compiled routine disagrees with its documented Linux predicate")
    report.update(
        {
            "milestone_targets_met": kernel_path is not None and seed_cases >= 128,
            "scope": "one unchanged compiled Linux leaf function, isolated from the kernel",
            "provenance": metadata,
            "artifact_body_verified": kernel_path is not None,
            "seed": SEED,
            "seeded_cases": seed_cases,
            "positive_results": sum(row["result_u32"] == 1 for row in rows),
            "negative_results": sum(row["result_u32"] == 0 for row in rows),
            "isolation_note": (
                "Only the Wasm container, function index and export name change. The original "
                "complete function body is copied unchanged. It has no imports, calls, "
                "globals, tables or memory dependencies. This does not execute a syscall, "
                "network stack, kernel boot path or full Linux instance."
            ),
            "coverage_note": (
                "Cartesian boundary/near-match values, every single-bit mismatch of either "
                "matching argument, and seeded random pairs; finite, not exhaustive over i32."
            ),
        }
    )
    return report
