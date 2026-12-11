"""Optional exhaustive audit of the CPU's separately compiled ADD/SUB circuits.

Run with: ./scripts/uv run --locked python scripts/verify_cpu_arithmetic.py
This is deliberately separate from the fast test suite. It checks all 65,536
operand pairs for each opcode and compares the entire 282-coordinate next state
with an independent integer formula, rather than calling the reference stepper.
"""

import argparse
import json
from time import perf_counter

import torch

from neural_vm.encoding import encode_program
from neural_vm.neural_cpu import NeuralCPU
from neural_vm.reference import Instruction, Opcode


def verify(batch_size: int = 128) -> dict[str, object]:
    if not 1 <= batch_size <= 2048:
        raise ValueError("batch size must be in 1..2048")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    checks = {}
    try:
        model = NeuralCPU().eval()
        shifts = torch.arange(8, dtype=torch.int64)
        with torch.inference_mode():
            for opcode in (Opcode.ADD, Opcode.SUB):
                tokens = encode_program([Instruction(opcode)])
                mismatches = 0
                max_error = 0.0
                first_mismatch = None
                opcode_started = perf_counter()
                for start in range(0, 65536, batch_size):
                    pairs = torch.arange(start, min(start + batch_size, 65536))
                    left, right = pairs // 256, pairs % 256
                    state = torch.zeros((len(pairs), 282), dtype=torch.float64)
                    # State layout is specified independently in Experiment 002.
                    state[:, 9] = 1  # SP=2, with LSB-first pointer bits at 8:13.
                    state[:, 13:21] = (left[:, None] >> shifts) & 1
                    state[:, 21:29] = (right[:, None] >> shifts) & 1

                    expected = torch.zeros_like(state)
                    expected[:, 0] = 1  # PC=1 after a successful instruction.
                    expected[:, 8] = 1  # SP=1, with the popped slot cleared.
                    # Ordinary arithmetic is confined to this independent oracle.
                    result = (left + right if opcode == Opcode.ADD else left - right) % 256
                    expected[:, 13:21] = (result[:, None] >> shifts) & 1

                    actual = model(state, tokens)
                    wrong = (actual != expected).any(dim=-1)
                    mismatches += int(wrong.sum())
                    max_error = max(max_error, float((actual - expected).abs().max()))
                    if first_mismatch is None and bool(wrong.any()):
                        index = int(torch.nonzero(wrong)[0, 0])
                        first_mismatch = {
                            "left": int(left[index]),
                            "right": int(right[index]),
                            "expected_byte": int(result[index]),
                        }
                checks[opcode.name] = {
                    "operand_pairs": 65536,
                    "mismatched_complete_states": mismatches,
                    "max_bit_error": max_error,
                    "verification_seconds": perf_counter() - opcode_started,
                    "first_mismatch": first_mismatch,
                }
        elapsed = perf_counter() - started
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "status": "passed"
        if all(check["mismatched_complete_states"] == 0 for check in checks.values())
        else "failed",
        "scope": "All operand pairs for CPU ADD/SUB at PC=0 and stack depth=2",
        "checks": checks,
        "total_operand_pairs": 131072,
        "dtype": "torch.float64",
        "device": "cpu",
        "threads": 1,
        "batch_size": batch_size,
        "pytorch": str(torch.__version__),
        "verification_seconds": elapsed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    try:
        report = verify(args.batch_size)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"Arithmetic audit failed: {error}\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
