import json
import time

import torch

from neural_vm.kernel_memory import KernelMemory
from neural_vm.kernel_packed_memory import PackedKernelMemory
from neural_vm.kernel_scheduling import ConditionalKernelMemory, KernelMemorySchedule

torch.set_num_threads(1)


def word(request, start, value):
    request[:, start : start + 32] = torch.tensor(
        [(value >> bit) & 1 for bit in range(32)], dtype=torch.float64
    )


with torch.inference_mode():
    for mode in ("dense", "conditional"):
        for backend in ("byte", "packed"):
            cls = (
                PackedKernelMemory
                if backend == "packed"
                else (ConditionalKernelMemory if mode == "conditional" else KernelMemory)
            )
            component = cls(16)
            memory = component.encode()
            scheduler = KernelMemorySchedule(mode, scalar=True, bulk=True, grow=False)
            cases = {}
            for operation in ("inactive", "fill", "copy"):
                request = torch.zeros((1, 237), dtype=torch.float64)
                if operation != "inactive":
                    word(request, 139, int(operation == "copy"))
                    word(request, 171, 85 if operation == "fill" else 0)
                    word(request, 203, 1048576 - int(operation == "copy"))
                    request[:, 235] = int(operation == "copy")
                    request[:, 236] = 1
                started = time.perf_counter()
                scheduler(component, memory, request)
                warmup = time.perf_counter() - started
                samples = []
                for _ in range(3):
                    started = time.perf_counter()
                    scheduler(component, memory, request)
                    samples.append((time.perf_counter() - started) * 1000)
                cases[operation] = {
                    "warmup_seconds": round(warmup, 4),
                    "median_ms": round(sorted(samples)[1], 3),
                }
            print(
                json.dumps(
                    {
                        "schedule": mode,
                        "backend": backend,
                        "guest_bytes": 1048576,
                        "state_bytes": memory.numel() * memory.element_size(),
                        "cases": cases,
                    }
                ),
                flush=True,
            )
