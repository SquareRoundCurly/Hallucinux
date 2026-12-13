"""Measure optional grouped memory scheduling against the original schedule."""

import argparse
import json
import time

import torch

from neural_vm.kernel_packed_memory import PackedKernelMemory
from neural_vm.kernel_scheduling import ConditionalKernelMemory, KernelMemorySchedule


def request_for(kind):
    request = torch.zeros((1, 237), dtype=torch.float64)
    if kind in ("load", "store"):
        request[:, 64] = 1
        request[:, 128:136] = 1
        request[:, 136] = kind == "store"
        request[:, 137] = 1
    elif kind == "grow_zero":
        request[:, 138] = 1
    elif kind in ("fill", "copy"):
        request[:, 139] = 1  # destination 1
        request[:, 171] = kind == "fill"  # fill byte 1, copy source 0
        request[:, 206] = 1  # length 8
        request[:, 235] = kind == "copy"
        request[:, 236] = 1
    return request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=175)
    parser.add_argument("--backend", choices=("packed", "byte"), default="packed")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bulk", action="store_true", help="also scan full RAM for fill/copy")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("iterations must be positive")
    torch.set_num_threads(args.threads)
    constructor = PackedKernelMemory if args.backend == "packed" else ConditionalKernelMemory
    module = constructor(args.pages)
    memory = module.encode(b"abcdefgh")
    modes = ("conditional", "conditional-grouped")
    models = {mode: KernelMemorySchedule(mode, scalar=True, bulk=True, grow=True) for mode in modes}
    kinds = ["inactive", "load", "store", "grow_zero"]
    if args.bulk:
        kinds += ["fill", "copy"]
    report = {
        "backend": args.backend,
        "declared_pages": args.pages,
        "guest_backing_bytes": module.layout.backing_bytes,
        "host_state_bytes": memory.numel() * memory.element_size(),
        "threads": args.threads,
        "iterations": args.iterations,
        "schedules": {},
    }
    with torch.inference_mode():
        for mode, model in models.items():
            inactive = request_for("inactive")
            start = time.perf_counter()
            model(module, memory, inactive)
            timing = {"cold_inactive_s": time.perf_counter() - start}
            for kind in kinds:
                request = request_for(kind)
                expected = models["conditional"](module, memory, request)
                actual = model(module, memory, request)
                if not all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True)):
                    raise AssertionError(f"different results for {mode} {kind}")
                start = time.perf_counter()
                for _ in range(args.iterations):
                    model(module, memory, request)
                timing[kind + "_ms"] = (time.perf_counter() - start) * 1000 / args.iterations
            report["schedules"][mode] = timing
            print(json.dumps({mode: timing}), flush=True)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
