"""Compile every retained function of a pinned unkernel module into frozen weights."""

import argparse
import gc
import hashlib
import json
import resource
import time
from collections import Counter
from pathlib import Path

import torch

from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_host_replay import code_section_sha256
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--pages", type=int, default=256)
    parser.add_argument("--circuit-backend", choices=("sparse", "compact"), default="sparse")
    parser.add_argument(
        "--outer-gates",
        action="store_true",
        help="enable optional bank gates (changes the pinned v3 model identity)",
    )
    parser.add_argument(
        "--memory-schedule",
        choices=("dense", "conditional", "conditional-grouped"),
        default="conditional",
    )
    parser.add_argument("--call-depth", type=int, default=128)
    parser.add_argument("--operand-values", type=int, default=512)
    parser.add_argument("--locals-per-frame", type=int, default=80)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/unkernel/full-model/model.pt")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    source = args.kernel.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()
    if source_hash != args.sha256:
        parser.error("kernel SHA-256 does not match the explicitly pinned input")
    module = compile_kernel_wasm(
        source, imported_memory_pages=args.pages, allow_function_imports=True
    )
    frontend_seconds = time.perf_counter() - start
    counts = Counter(
        instruction.op for function in module.functions for instruction in function.instructions
    )
    report = {
        "status": "building",
        "kernel_sha256": source_hash,
        "kernel_bytes": len(source),
        "code_section_sha256": code_section_sha256(source),
        "guest_pages": args.pages,
        "functions": len(module.functions),
        "defined_functions": sum(function.host_import is None for function in module.functions),
        "host_imports": sum(function.host_import is not None for function in module.functions),
        "lowered_instructions": sum(counts.values()),
        "operation_counts": dict(sorted(counts.items())),
        "globals": len(module.globals),
        "table_entries": len(module.table_elements or ()),
        "module_start": module.start,
        "frontend_seconds": frontend_seconds,
        "coverage": "All retained functions and operations; no reachability pruning.",
        "execution": "Unverified by this compilation command; requires independent neural replay.",
    }
    print(
        json.dumps(
            {key: report[key] for key in ("functions", "lowered_instructions", "frontend_seconds")}
        ),
        flush=True,
    )
    build_start = time.perf_counter()
    model = compile_kernel_model(
        module,
        limits=Limits(args.call_depth, args.operand_values, args.locals_per_frame),
        memory_backend="packed",
        memory_schedule=args.memory_schedule,
        table_storage="packed",
        float_schedule="conditional",
        integer_schedule="conditional",
        outer_gate=args.outer_gates,
        circuit_backend=args.circuit_backend,
    )
    report["build_seconds"] = time.perf_counter() - build_start
    report["outer_gates"] = args.outer_gates
    report["model_options"] = {
        key: getattr(model, key)
        for key in (
            "memory_backend",
            "memory_schedule",
            "table_storage",
            "float_schedule",
            "integer_schedule",
            "circuit_backend",
        )
    }
    report["frozen_coefficients"] = sum(
        parameter._nnz() if parameter.is_sparse else parameter.numel()
        for parameter in model.parameters()
    )
    report["trainable_coefficients"] = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    report["topology_buffer_bytes"] = sum(
        buffer.numel() * buffer.element_size() for buffer in model.buffers()
    )
    report["model_sha256"] = model_fingerprint(model)
    print(
        json.dumps(
            {key: report[key] for key in ("build_seconds", "frozen_coefficients", "model_sha256")}
        ),
        flush=True,
    )
    save_start = time.perf_counter()
    save_kernel_model(model, args.output)
    report["save_seconds"] = time.perf_counter() - save_start
    report["checkpoint_bytes"] = args.output.stat().st_size
    report["checkpoint_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    del model, module, source
    gc.collect()
    load_start = time.perf_counter()
    restored = load_kernel_model(args.output)
    report["load_seconds"] = time.perf_counter() - load_start
    if model_fingerprint(restored) != report["model_sha256"]:
        raise AssertionError("restored frozen model differs")
    state = restored.initial_state(restored.start)
    report["raw_state_bytes"] = sum(
        tensor.numel() * tensor.element_size() for tensor in state.tensors()
    )
    report["limits"] = {
        key: getattr(restored.limits, key)
        for key in ("call_depth", "operand_values", "locals_per_frame")
    }
    report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    report["elapsed_seconds"] = time.perf_counter() - start
    report["status"] = "complete_module_weights_saved_and_restored"
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    provenance = {
        "schema": "neural-vm.host-replay-model.v1",
        "kernel_sha256": report["kernel_sha256"],
        "code_section_sha256": report["code_section_sha256"],
        "model_sha256": report["model_sha256"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "memory_pages": args.pages,
        "function_count": report["functions"],
        "retained_ir_instructions": report["lowered_instructions"],
        "limits": report["limits"],
        "model_options": report["model_options"],
    }
    Path(str(args.output) + ".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "status",
                    "checkpoint_bytes",
                    "raw_state_bytes",
                    "peak_rss_bytes",
                    "elapsed_seconds",
                )
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
