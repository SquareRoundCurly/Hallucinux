"""Measure the full-page neural memory component separately from the whole CPU."""

import argparse
import json
import platform
import resource
from pathlib import Path
from time import perf_counter

import torch

from neural_vm.wasm_memory import NeuralMemory, decode_memory, encode_memory
from neural_vm.wasm_neural import FETCH_WIDTH, encode_state
from neural_vm.wasm_types import MEMORY_BYTES, MachineState, Op


def benchmark(steps=128):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        started = perf_counter()
        model = NeuralMemory().eval()
        construction = perf_counter() - started
        memory = encode_memory(bytes(MEMORY_BYTES))
        store_state = encode_state(MachineState(sp=2, stack=[65532, 0xDEADBEEF] + [0] * 14))
        load_state = encode_state(MachineState(sp=1, stack=[65532] + [0] * 15))
        store = torch.zeros((1, FETCH_WIDTH), dtype=torch.float64)
        load = store.clone()
        store[0, Op.STORE] = 1
        load[0, Op.LOAD] = 1
        with torch.inference_mode():
            _, fault, memory = model(store_state, store, memory)
            assert not fault.item()
            started = perf_counter()
            for index in range(steps):
                core, fetch = (store_state, store) if index % 2 == 0 else (load_state, load)
                _, fault, memory = model(core, fetch, memory)
                assert not fault.item()
            elapsed = perf_counter() - started
        assert decode_memory(memory)[-4:] == bytes.fromhex("efbeadde")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "status": "passed",
            "component": "full-page neural memory",
            "construction_seconds": construction,
            "steps": steps,
            "execution_seconds": elapsed,
            "memory_steps_per_second": steps / elapsed,
            "process_peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024,
            "model": model.statistics(),
            "threads": 1,
            "batch_size": 1,
            "benchmark_note": (
                "Synthetic alternating full-width stores/loads at byte65532; memory tensor feeds "
                "back raw. This measures only the memory component, not guest Wasm or full-CPU "
                "throughput. Peak RSS includes PyTorch and working tensors."
            ),
        }
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    report = benchmark(args.steps)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
