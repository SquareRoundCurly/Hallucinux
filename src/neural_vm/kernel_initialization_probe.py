"""Development probe for an unchanged unkernel Wasm memory initializer.

This explicitly extracts one function and its data dependencies. It does not
compile the complete kernel, enter Linux, or satisfy Goal 008's boot gates.
"""

import hashlib
import time
from pathlib import Path

import torch

from neural_vm.circuit import weight_statistics
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_reference import PersistentState, initial_state, step
from neural_vm.unkernel_routine import _section, _u32
from neural_vm.wasm_audit import AuditReader, parse_audit_module


def extract_initializer(binary, *, expected_sha256, pages):
    digest = hashlib.sha256(binary).hexdigest()
    if digest != expected_sha256:
        raise ValueError("kernel artifact does not match the requested SHA-256")
    module = parse_audit_module(binary)
    functions = [function for function in module.functions if function.index == module.start]
    if len(functions) != 1:
        raise ValueError("kernel has no defined module start function")
    function = functions[0]
    if module.types[function.type_index] != {"parameters": [], "results": []}:
        raise ValueError("initializer signature is not () -> ()")
    if set(function.opcode_counts) - {"i32.const", "memory.fill", "end"}:
        raise ValueError("initializer dependencies exceed this explicit fill-only probe")
    memories = module.memories + [entry for entry in module.imports if entry["kind"] == "memory"]
    if len(memories) != 1:
        raise ValueError("initializer probe requires exactly one memory")
    declaration = memories[0]
    if (
        type(pages) is not int
        or not declaration["minimum"] <= pages <= 1024
        or declaration["shared"]
        or declaration["address_bits"] != 32
        or (declaration["maximum"] is not None and pages > declaration["maximum"])
    ):
        raise ValueError("configured pages do not satisfy the source memory")
    reader = AuditReader(binary)
    reader.take(8)
    data = b""
    while reader.position < len(binary):
        section_id = reader.byte()
        payload = reader.take(reader.integer())
        if section_id == 11:
            data = _section(11, payload)
    probe = (
        b"\0asm\x01\0\0\0"
        + _section(1, b"\x01\x60\0\0")
        + _section(3, b"\x01\0")
        + _section(5, b"\x01\x01" + _u32(pages) + _u32(pages))
        + _section(7, b"\x02\x0ainitialize\0\0\x06memory\x02\0")
        + _section(10, b"\x01" + _u32(len(function.body_bytes)) + function.body_bytes)
        + data
    )
    # Validate active segment dependencies and the complete generated container;
    # this step never invokes the initializer.
    compile_kernel_wasm(probe)
    return probe, {
        "kernel_sha256": digest,
        "source_function_index": function.index,
        "source_function_name": function.name,
        "body_sha256": hashlib.sha256(function.body_bytes).hexdigest(),
        "probe_sha256": hashlib.sha256(probe).hexdigest(),
        "source_defined_functions": len(module.functions),
        "retained_defined_functions": 1,
        "source_data_segments": len(module.data),
        "instructions": sum(function.opcode_counts.values()),
        "pages": pages,
    }


@torch.inference_mode()
def verify_initializer(
    kernel_path,
    *,
    expected_sha256,
    pages,
    artifacts,
    memory_backend="byte",
    memory_schedule="conditional",
):
    import wasmtime

    binary, provenance = extract_initializer(
        Path(kernel_path).read_bytes(), expected_sha256=expected_sha256, pages=pages
    )
    artifacts = Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "initializer.wasm").write_bytes(binary)
    module = compile_kernel_wasm(binary)
    limits = Limits(call_depth=2, operand_values=8, locals_per_frame=1)
    started = time.perf_counter()
    model = compile_kernel_model(
        module, limits=limits, memory_backend=memory_backend, memory_schedule=memory_schedule
    )
    construction_seconds = time.perf_counter() - started
    model_path = artifacts / "initializer.pt"
    save_kernel_model(model, model_path)
    model = load_kernel_model(model_path)
    store = wasmtime.Store()
    native = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), []).exports(store)
    cases = []
    for label, image in (
        ("actual_data_image", module.memory_image),
        ("nonzero_sentinel_image", bytes([0xA5]) * (pages * 65536)),
    ):
        raw = model.initial_state("initialize", memory=model.memory_module.encode(image))
        native["memory"].write(store, image)
        native["initialize"](store)
        expected = initial_state(
            module, "initialize", persistent=PersistentState((), image), limits=limits
        )
        steps = 0
        execution_seconds = 0
        while raw.control[0, 3].item() == 0:
            started = time.perf_counter()
            raw = model(raw)
            execution_seconds += time.perf_counter() - started
            expected = step(module, expected, limits)
            # Encode the oracle for comparison only; never feed it into model.
            if not torch.equal(raw.memory, model.memory_module.encode(expected.memory)):
                raise AssertionError(f"raw memory disagrees after initializer step {steps + 1}")
            steps += 1
            if steps > 100:
                raise AssertionError("initializer exceeded its bounded straight-line trace")
        if raw.control[0, 3].item() != 1 or expected.status != "returned":
            raise AssertionError("initializer did not return successfully")
        final = model.memory_module.decode(raw.memory)[0]
        if final != bytes(native["memory"].read(store)):
            raise AssertionError("initializer final memory disagrees with Wasmtime")
        cases.append(
            {
                "case": label,
                "steps": steps,
                "neural_seconds": execution_seconds,
                "final_memory_sha256": hashlib.sha256(final).hexdigest(),
                "compared_bytes_per_step": len(final),
            }
        )
    return {
        "scope": "unchanged isolated Wasm memory initializer; not kernel entry or boot",
        "complete_kernel_compiled": False,
        "kernel_entry_executed": False,
        "provenance": provenance,
        "memory_backend": memory_backend,
        "memory_schedule": memory_schedule,
        "construction_seconds": construction_seconds,
        "checkpoint_bytes": model_path.stat().st_size,
        "weights": weight_statistics(model),
        "cases": cases,
    }
