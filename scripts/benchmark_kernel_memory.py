"""Measure the exact memory component, including its inactive-path cost."""

import argparse
import json
import resource
import time

import torch

from neural_vm.circuit import weight_statistics
from neural_vm.kernel_memory import PAGE_BYTES, KernelMemory
from neural_vm.kernel_packed_memory import PackedKernelMemory


def bits(value, width):
    return torch.tensor([[(value >> bit) & 1 for bit in range(width)]], dtype=torch.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=175)
    parser.add_argument("--backing-mib", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--bulk", action="store_true")
    parser.add_argument("--backend", choices=("byte", "packed"), default="byte")
    args = parser.parse_args()
    if args.pages < 1 or args.iterations < 1 or args.threads < 1:
        parser.error("pages, iterations and threads must be positive")
    torch.set_num_threads(args.threads)
    memory_class = KernelMemory if args.backend == "byte" else PackedKernelMemory
    model = memory_class(args.pages, backing_bytes=args.backing_mib * 1024 * 1024)
    memory = model.encode(b"abcdefgh")
    destination = bits(args.pages * PAGE_BYTES - 8, 32)
    source = bits(0, 32)
    length = bits(8, 32)
    value = bits(int.from_bytes(b"abcdefgh", "little"), 64)
    one = torch.ones((1, 1), dtype=torch.float64)
    zero = torch.zeros((1, 1), dtype=torch.float64)
    modes = []
    with torch.inference_mode():
        for name, active in (("active", one), ("inactive", zero)):
            start = time.perf_counter()
            for _ in range(args.iterations):
                if args.bulk:
                    fault, proposed = model.bulk(memory, destination, source, length, one, active)
                else:
                    _, fault, proposed = model(
                        memory,
                        destination,
                        source,
                        value,
                        torch.ones((1, 8), dtype=torch.float64),
                        one,
                        active,
                    )
            elapsed = (time.perf_counter() - start) / args.iterations
            assert not bool(fault.any())
            if name == "inactive":
                assert torch.equal(proposed, memory)
            else:
                assert model.decode(proposed)[0][-8:] == b"abcdefgh"
            modes.append({"mode": name, "seconds": elapsed})
            del proposed
    print(
        json.dumps(
            {
                "pages": args.pages,
                "backend": args.backend,
                "padded_guest_bytes": model.layout.backing_bytes,
                "raw_state_bytes": model.layout.storage_bytes,
                "bulk": args.bulk,
                "iterations": args.iterations,
                "threads": args.threads,
                "timings": modes,
                "weights": weight_statistics(model),
                "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "torch": torch.__version__,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
