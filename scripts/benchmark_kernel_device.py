"""Measure source-free full-kernel transitions on CPU or CUDA without ABI emulation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from neural_vm.kernel_checkpoint import load_kernel_model
from neural_vm.kernel_neural import NeuralState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--entry-steps", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable; no fallback is permitted")
    report = {"device": args.device, "torch": torch.__version__, "cuda_runtime": torch.version.cuda}
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    model = load_kernel_model(args.model)
    initial = model.initial_state(model.start)
    entry_template = model.initial_state("_start")
    model.to(args.device)
    state = NeuralState(*(tensor.to(args.device) for tensor in initial.tensors()))

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def run(state, budget, label):
        synchronize()
        started = time.perf_counter()
        steps = 0
        with torch.inference_mode():
            while steps < budget and int(state.control[0, 3].item()) == 0:
                state = model(state)
                steps += 1
        synchronize()
        seconds = time.perf_counter() - started
        report[label] = {
            "steps": steps,
            "seconds": seconds,
            "steps_per_second": steps / seconds,
            "control": state.control[0, :5].cpu().tolist(),
        }
        print(json.dumps({label: report[label]}), flush=True)
        return state

    state = run(state, 100, "initialization")
    if int(state.control[0, 3].item()) != 1:
        raise AssertionError("module initialization did not return")
    # Decode only the completed external boundary, never guest load/store addresses.
    raw_memory = state.memory.cpu()
    memory_module = model.memory_module.cpu()
    memory = memory_module.decode(raw_memory)[0]
    report["initialized_memory_sha256"] = hashlib.sha256(memory).hexdigest()
    memory_module.to(args.device)
    # No external IRQ is injected here. This measures a bounded early entry only.
    entry = NeuralState(
        *(tensor.to(args.device) for tensor in entry_template.tensors()[:4]),
        state.globals,
        state.memory,
    )
    state = run(entry, args.entry_steps, "entry")
    if args.device == "cuda":
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    report["scope"] = "Full module initialization and bounded entry; not console or Linux boot."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
