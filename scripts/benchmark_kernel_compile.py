"""Benchmark fullgraph PyTorch compilation against exact eager frozen inference."""

import argparse
import faulthandler
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import torch

from neural_vm.kernel_checkpoint import load_kernel_model, model_fingerprint
from neural_vm.kernel_compile_experiment import assert_same_raw_state, compiled_transition
from neural_vm.kernel_neural import NeuralState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--mode", default="default")
    parser.add_argument("--scope", choices=("whole", "core"), default="whole")
    parser.add_argument("--verify-entry-steps", type=int, default=8)
    parser.add_argument("--benchmark-steps", type=int, default=100)
    parser.add_argument("--expected-memory-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch._inductor.config.compile_threads = 2
    os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "2"
    faulthandler.dump_traceback_later(180, repeat=True)
    report = {
        "status": "running",
        "device": args.device,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "compiler_backend": args.backend,
        "compiler_mode": args.mode,
        "fullgraph": args.scope == "whole",
        "compiler_scope": args.scope,
        "cpu_threads": 1,
        "compiler_workers": 2,
        "process_id": os.getpid(),
        "scope": (
            "Complete frozen graph compilation; no host opcode dispatch or source Wasm."
            if args.scope == "whole"
            else "Compiled core graphs and unchanged eager tensor experts; no host guest semantics."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def record(event, **fields):
        report["stage"] = event
        report.update(fields)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": event, **fields}), flush=True)

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    try:
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; no fallback is permitted")
            report["gpu"] = torch.cuda.get_device_name()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model = load_kernel_model(args.model)
        report["model_sha256"] = model_fingerprint(model)
        initial = model.initial_state(model.start)
        entry_template = model.initial_state("_start")
        model.to(args.device)
        initial = NeuralState(*(value.to(args.device) for value in initial.tensors()))
        record("loaded", load_seconds=time.perf_counter() - started)
        transition = compiled_transition(
            model, backend=args.backend, mode=args.mode, scope=args.scope
        )

        with torch.inference_mode():
            # First eager result is a validation observation only. The compiled
            # state follows its own previous tensor state throughout execution.
            eager_started = time.perf_counter()
            record("eager_first_transition_started")
            expected = model(initial)
            synchronize()
            record(
                "eager_first_transition_done",
                eager_cold_seconds=time.perf_counter() - eager_started,
            )
            compile_started = time.perf_counter()
            record("compiled_first_transition_started")
            state = transition(initial)
            synchronize()
            assert_same_raw_state(expected, state, "first transition")
            record(
                "compiled_first_transition_done",
                compile_and_first_step_seconds=time.perf_counter() - compile_started,
            )
            initialization_steps = 1
            while int(state.control[0, 3].item()) == 0 and initialization_steps < 100:
                expected = model(state)
                actual = transition(state)
                assert_same_raw_state(
                    expected, actual, f"initializer transition {initialization_steps}"
                )
                state = actual
                initialization_steps += 1
            if int(state.control[0, 3].item()) != 1:
                raise AssertionError("module initialization did not return")
            memory = model.memory_module.decode(state.memory.cpu())[0]
            memory_hash = hashlib.sha256(memory).hexdigest()
            if args.expected_memory_sha256 and memory_hash != args.expected_memory_sha256:
                raise AssertionError("independent initialized RAM hash differs")
            record(
                "initialization_verified",
                initialization_steps=initialization_steps,
                initialized_memory_sha256=memory_hash,
            )
            entry = NeuralState(
                *(tensor.to(args.device) for tensor in entry_template.tensors()[:4]),
                state.globals,
                state.memory,
            )
            state = entry
            for index in range(args.verify_entry_steps):
                expected = model(state)
                actual = transition(state)
                assert_same_raw_state(expected, actual, f"entry transition {index}")
                state = actual
            record("entry_prefix_verified", verified_entry_steps=args.verify_entry_steps)

            def timed(step):
                value = entry
                synchronize()
                begin = time.perf_counter()
                for _ in range(args.benchmark_steps):
                    value = step(value)
                synchronize()
                seconds = time.perf_counter() - begin
                if int(value.control[0, 3].item()) != 0:
                    raise AssertionError("benchmark prefix reached a stop; reduce its step count")
                return value, {
                    "steps": args.benchmark_steps,
                    "seconds": seconds,
                    "steps_per_second": args.benchmark_steps / seconds,
                }

            eager_state, eager_time = timed(model)
            record("eager_benchmark_done", eager=eager_time)
            compiled_state, compiled_time = timed(transition)
            assert_same_raw_state(eager_state, compiled_state, "final benchmark state")
            report["status"] = "exact_bounded_compilation_verified"
            if args.device == "cuda":
                report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            record(
                "complete",
                compiled=compiled_time,
                speedup=eager_time["seconds"] / compiled_time["seconds"],
                final_control=compiled_state.control[0, :5].cpu().tolist(),
            )
    except Exception as error:
        report["status"] = "failed"
        record(
            "failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        return 1
    finally:
        faulthandler.cancel_dump_traceback_later()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
