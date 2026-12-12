"""Measure compact neural access components; this is not a Linux boot benchmark."""

import argparse
import gc
import json
import platform
import random
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from neural_vm.scaling import (
    AttentionProgramFetch,
    BitPlaneMemory,
    FactorizedProgramFetch,
    PackedByteMemory,
    bits,
)

SEED = 7007


def coefficients(model):
    return sum(parameter.numel() for parameter in model.parameters())


def memory_benchmark(capacity, steps):
    rng = random.Random(SEED + capacity)
    image = rng.randbytes(capacity)
    reference = bytearray(image)
    inputs = []
    expected_reads = []
    for index in range(steps):
        address = (0, 1, capacity - 4)[index] if index < 3 else rng.randrange(capacity - 3)
        value = rng.getrandbits(32)
        writing = int(index % 2 == 0)
        expected_reads.append(
            torch.cat([bits(byte, 8) for byte in reference[address : address + 4]]).unsqueeze(0)
        )
        if writing:
            reference[address : address + 4] = value.to_bytes(4, "little")
        inputs.append(
            (
                bits(address, 32),
                bits(value, 32),
                torch.ones((1, 4), dtype=torch.float64),
                torch.tensor([[writing]], dtype=torch.float64),
            )
        )
    rows = []
    for cls in (BitPlaneMemory, PackedByteMemory):
        before = perf_counter()
        model = cls(capacity).eval()
        construction = perf_counter() - before
        memory = model.encode(image)
        model(memory, *inputs[0])  # Warm only a discarded result; actual state stays initial.
        seconds = 0.0
        for arguments, expected in zip(inputs, expected_reads, strict=True):
            before = perf_counter()
            read, fault, memory = model(memory, *arguments)
            seconds += perf_counter() - before
            if not torch.equal(read, expected) or bool(fault.any()):
                raise AssertionError(f"{cls.__name__} returned an incorrect byte or bounds result")
        if cls is PackedByteMemory:
            expected_memory = torch.from_numpy(
                np.frombuffer(bytes(reference), dtype=np.uint8).copy()
            )
            expected_memory = expected_memory.to(torch.float64).reshape(memory.shape)
        else:
            expected_bits = np.unpackbits(
                np.frombuffer(bytes(reference), dtype=np.uint8), bitorder="little"
            )
            expected_memory = (
                torch.from_numpy(expected_bits).to(torch.float64).reshape(memory.shape)
            )
        if not torch.equal(memory, expected_memory):
            raise AssertionError(f"{cls.__name__} final full memory differs from reference")
        rows.append(
            {
                "variant": cls.__name__,
                "guest_bytes": capacity,
                "live_state_bytes": memory.numel() * memory.element_size(),
                "stored_coefficients": coefficients(model),
                "construction_seconds": construction,
                "accesses": steps,
                "seconds": seconds,
                "accesses_per_second": steps / seconds,
                "read_bytes_compared": steps * 4,
                "final_memory_bytes_compared": capacity,
            }
        )
        del model, memory, expected_memory
        gc.collect()
    return rows


def fetch_benchmark(capacity, steps):
    generator = torch.Generator().manual_seed(SEED + capacity)
    program = torch.randint(0, 2, (capacity, 64), generator=generator).to(torch.float64)
    rng = random.Random(SEED + capacity)
    positions = [0, capacity - 1] + [rng.randrange(capacity) for _ in range(steps - 2)]
    inputs = [bits(position, capacity.bit_length() - 1) for position in positions]
    rows = []
    for cls in (AttentionProgramFetch, FactorizedProgramFetch):
        before = perf_counter()
        model = cls(program).eval()
        construction = perf_counter() - before
        model(inputs[0])
        seconds = 0.0
        error = 0.0
        for address, position in zip(inputs, positions, strict=True):
            before = perf_counter()
            actual = model(address)
            seconds += perf_counter() - before
            expected = program[position : position + 1]
            error = max(error, float((actual - expected).abs().max()))
            if (
                not torch.equal(actual, expected)
                if cls is FactorizedProgramFetch
                else not torch.allclose(actual, expected, rtol=0, atol=1e-20)
            ):
                raise AssertionError(f"{cls.__name__} fetched the wrong instruction")
        rows.append(
            {
                "variant": cls.__name__,
                "instruction_positions": capacity,
                "instruction_bits": 64,
                "stored_coefficients": coefficients(model),
                "weight_bytes": coefficients(model) * 8,
                "construction_seconds": construction,
                "fetches": steps,
                "seconds": seconds,
                "fetches_per_second": steps / seconds,
                "maximum_output_bit_error": error,
            }
        )
        del model
        gc.collect()
    return rows


def benchmark(steps=64):
    if type(steps) is not int or steps < 2:
        raise ValueError("steps must be at least two")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    try:
        with torch.inference_mode():
            memory = [
                row for size in (65536, 262144, 1048576) for row in memory_benchmark(size, steps)
            ]
            fetch = [row for size in (1024, 16384, 65536) for row in fetch_benchmark(size, steps)]
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "status": "passed",
            "seed": SEED,
            "threads": 1,
            "batch_size": 1,
            "dtype": "float64",
            "device": "cpu",
            "pytorch": str(torch.__version__),
            "memory": memory,
            "instruction_fetch": fetch,
            "estimated_48mib_guest": {
                "guest_bytes": 48 * 1024**2,
                "bitplane_live_bytes": 48 * 1024**2 * 64,
                "packed_live_bytes": 48 * 1024**2 * 8,
                "bitplane_live_plus_initializer_bytes": 48 * 1024**2 * 128,
                "packed_live_plus_initializer_bytes": 48 * 1024**2 * 16,
                "packed_power_of_two_64mib_live_plus_initializer_bytes": 64 * 1024**2 * 16,
                "measured": False,
                "note": "Representation arithmetic only; excludes temporaries and code weights.",
            },
            "process_peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024,
            "total_seconds": perf_counter() - started,
            "memory_comparison": (
                "Both variants have identical four-lane unsigned address and bounds circuitry. "
                "Timed accesses alternate four-byte stores and loads. Both omit CPU opcode "
                "decoding and sign extension; this is not a full-CPU throughput comparison. "
                "Read bytes are checked each step and complete final memory is compared."
            ),
            "fetch_comparison": (
                "64-bit synthetic instruction rows. Attention is the existing fetch design "
                "generalized to larger capacities; compact fetch uses frozen packed weights "
                "and factorized exact selectors. Neither executes instructions."
            ),
            "limitations": [
                "Component probes only; the integrated Wasm CPU remains unchanged.",
                "All variants retain O(N) dense memory/code access work.",
                "Memory inputs have no Wasm immediate offset or signed-load extension.",
                "No guest address is decoded to a Python integer or used for host indexing.",
                "Packing is exact only under documented integral-byte/binary-address inputs.",
                "CPU FP64 results do not establish FP32, GPU, full-kernel or boot performance.",
                "48 MiB numbers are extrapolated storage only; that size was not allocated.",
                "This probe requires power-of-two capacity, so 48 MiB would be padded to 64 MiB.",
                "RSS is process-wide peak, including all variants, checks and allocator caching.",
            ],
        }
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least two")
    report = benchmark(args.steps)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
