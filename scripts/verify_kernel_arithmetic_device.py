"""Check exact CPU/CUDA equivalence of retained frozen arithmetic circuitry."""

import argparse
import json
from pathlib import Path

import torch

from neural_vm.float_experts import FloatExperts
from neural_vm.integer_experts import DEFAULT_OPERATIONS, IntegerExperts


def bits(values):
    return torch.tensor(
        [[(value >> bit) & 1 for bit in range(64)] for value in values], dtype=torch.float64
    )


def check(factory, operations, examples):
    cpu = factory(operations, conditional=False, circuit_backend="compact")
    gpu = factory.from_payload(cpu.tensor_payload()).cuda()
    opcodes, left, right = [], [], []
    for index, operation in enumerate(operations):
        width = (
            64
            if operation.endswith("demote_f64")
            else 32
            if operation.endswith("promote_f32")
            else int(operation[1:3])
        )
        for a, b in examples(width):
            opcodes.append(index + 1)
            left.append(a & ((1 << width) - 1))
            right.append(b & ((1 << width) - 1))
    opcode = torch.tensor(opcodes, dtype=torch.float64)
    a, b = bits(left), bits(right)
    with torch.inference_mode():
        expected = cpu(opcode, a, b)
        actual = gpu(opcode.cuda(), a.cuda(), b.cuda()).cpu()
    if not torch.equal(actual, expected):
        raise AssertionError("CPU/CUDA arithmetic bit mismatch")
    if not bool(torch.all((actual == 0) | (actual == 1))):
        raise AssertionError("nonbinary arithmetic result")
    return {"operations": operations, "cases": len(opcodes), "exact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/unkernel/full-model/cuda-arithmetic.json")
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no fallback")
    floating = [
        "f32.div",
        "f32.gt",
        "f32.lt",
        "f32.sqrt",
        "f32.demote_f64",
        "f64.add",
        "f64.div",
        "f64.eq",
        "f64.gt",
        "f64.lt",
        "f64.mul",
        "f64.sqrt",
        "f64.sub",
        "f64.promote_f32",
    ]

    def float_examples(width):
        exponent = 8 if width == 32 else 11
        fraction = width - exponent - 1
        infinity = ((1 << exponent) - 1) << fraction
        one = ((1 << (exponent - 1)) - 1) << fraction
        sign = 1 << (width - 1)
        return [
            (0, 0),
            (sign, one),
            (one, one + (1 << fraction)),
            (1, 2),
            (infinity, infinity),
            (infinity | 1, one),
            (infinity - 1, one),
            (one | sign, one),
        ]

    report = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "scope": (
            "CPU/CUDA bit equivalence; independent arithmetic conformance is covered separately."
        ),
    }
    report["float"] = check(FloatExperts, floating, float_examples)
    print(json.dumps({"float": report["float"]}), flush=True)
    report["integer"] = check(
        IntegerExperts,
        sorted(DEFAULT_OPERATIONS),
        lambda width: [
            (0, 0),
            (1, 0),
            (19, 3),
            (2 ** (width - 1), -1),
            (-1, 7),
            (2**width - 1, 2),
            (2 ** (width - 1) - 1, -2),
        ],
    )
    report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"integer": report["integer"], "status": "exact"}), flush=True)


if __name__ == "__main__":
    main()
