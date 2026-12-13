"""Audit a bounded kernel prefix against the independent typed IR executor."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import load_kernel_session
from neural_vm.kernel_host_replay import code_section_sha256, sha256
from neural_vm.kernel_state_audit import StateAudit, audit_prefix


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(args, provenance_path):
    recording = json.loads(args.recording.read_bytes())
    provenance = json.loads(provenance_path.read_bytes())
    binary = args.kernel.read_bytes()
    if (
        recording["schema"] != "neural-vm.host-replay.v1"
        or provenance["schema"] != "neural-vm.host-replay-model.v1"
        or sha256(binary) != recording["kernel_sha256"]
        or code_section_sha256(binary) != recording["instrumentation"]["code_section_sha256"]
        or digest(args.model) != provenance["checkpoint_sha256"]
    ):
        raise ValueError("invalid input provenance or mismatched kernel/checkpoint")
    model = load_kernel_model(args.model)
    pages = recording["memory_mib"] * 16
    module = compile_kernel_wasm(binary, imported_memory_pages=pages, allow_function_imports=True)
    for key, value in {
        "kernel_sha256": recording["kernel_sha256"],
        "code_section_sha256": recording["instrumentation"]["code_section_sha256"],
        "model_sha256": model_fingerprint(model),
        "memory_pages": pages,
        "function_count": len(module.functions),
        "retained_ir_instructions": sum(len(f.instructions) for f in module.functions),
        "limits": asdict(model.limits),
    }.items():
        if provenance[key] != value:
            raise ValueError(f"checkpoint provenance differs for {key}")
    report, state = audit_prefix(
        module,
        model,
        recording,
        max_steps=args.max_steps,
        dense_steps=args.dense_steps,
        interval=args.interval,
    )
    report.update(
        schema="neural-vm.kernel-state-audit.v1",
        kernel_sha256=sha256(binary),
        checkpoint_sha256=provenance["checkpoint_sha256"],
        recording_sha256=digest(args.recording),
    )
    if args.compare_session:
        saved = load_kernel_session(model, args.compare_session)
        if saved.state is None:
            raise ValueError("session has no guest state")
        StateAudit(module, model).check(saved.state, state)
        report["matching_session_sha256"] = digest(args.compare_session)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", type=Path, help="source for the reference only")
    parser.add_argument("model", type=Path, help="restored compact fused checkpoint")
    parser.add_argument(
        "--recording",
        type=Path,
        default=Path("examples/unkernel/minimal/first-console-replay.json"),
    )
    parser.add_argument("--compare-session", type=Path, help="compare another final raw state")
    parser.add_argument("--max-steps", type=int, default=16_000)
    parser.add_argument("--dense-steps", type=int, default=256)
    parser.add_argument("--interval", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    provenance = Path(str(args.model) + ".provenance.json")
    inputs = (args.model, provenance, args.kernel, args.recording, args.compare_session)
    if args.output and any(args.output.resolve() == p.resolve() for p in inputs if p):
        parser.error("output must differ from the evidence inputs")
    torch.set_num_threads(1)
    try:
        report = verify(args, provenance)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        report = {"status": "failed", "error": str(exc)}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(output + "\n")
    print(output)
    return 0 if report["status"] == "bounded_states_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
