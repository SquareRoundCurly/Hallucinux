"""Compare exact sparse, full-residual and liveness-compacted circuit execution."""

import argparse
import json
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import wasmtime

from neural_vm.compact_circuit import CompactCircuit
from neural_vm.float_circuits import build_float_circuit
from neural_vm.float_experts import FixedWireCircuit
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_ir import Limits
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.word_circuits import build_word_circuit


def bits(value, width=64):
    return [(value >> bit) & 1 for bit in range(width)]


def fixture(name):
    if name == "controller":
        wat = """(module
          (global $sum (mut i64) (i64.const 17))
          (func $divide (param i64) (result i64) local.get 0 i64.const 3 i64.div_s)
          (func (export "main") (param i64) (result i64)
            local.get 0 call $divide i64.const 7 i64.mul
            global.get $sum i64.add global.set $sum global.get $sum))"""
        model = compile_kernel_model(
            compile_kernel_wasm(bytes(wasmtime.wat2wasm(wat))),
            limits=Limits(call_depth=5, operand_values=16, locals_per_frame=8),
            integer_schedule="dense",
            circuit_backend="sparse",
        )
        captured = []
        hook = model.transition.register_forward_pre_hook(
            lambda _, arguments: captured.append(arguments[0].detach().clone())
        )
        state = model.initial_state(parameters=[(1 << 63) - 1234])
        with torch.inference_mode():
            for _ in range(8):
                state = model(state)
        hook.remove()
        return model.transition, captured[-1]
    kind, operation = name.split(".")
    if kind == "f64":
        source = build_float_circuit(operation, 64)
        values = [0x4000000000000000]
        if source.input_width == 128:
            values.append(0x4008000000000000)
    else:
        source = build_word_circuit(operation, 64)
        values = [(1 << 63) - 1234, 17]
    return source, torch.tensor([sum((bits(value) for value in values), [])], dtype=torch.float64)


def tensor_memory_profile(model, inputs):
    # This version's public CPU memory timeline reports preexisting tensors and
    # allocation lifetimes. It excludes Python/profiler bookkeeping and is not RSS.
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
        record_shapes=True,
        with_stack=True,
    ) as profile:
        model(inputs)
    with TemporaryDirectory() as temporary:
        path = Path(temporary) / "memory.json"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            profile.export_memory_timeline(str(path), device="cpu")
        _, sizes = json.loads(path.read_text())
    totals = [sum(row) for row in sizes]
    return {
        "preexisting_tensor_bytes": totals[0],
        "peak_tensor_bytes": max(totals),
        "extra_peak_tensor_bytes": max(totals) - totals[0],
    }


def storage(model):
    coefficient_bytes, sparse_index_bytes = 0, 0
    for parameter in model.parameters():
        if parameter.is_sparse:
            parameter = parameter.coalesce()
            coefficient_bytes += parameter.values().numel() * parameter.element_size()
            sparse_index_bytes += parameter.indices().numel() * parameter.indices().element_size()
        else:
            coefficient_bytes += parameter.numel() * parameter.element_size()
    return {
        "coefficient_bytes": coefficient_bytes,
        "topology_bytes": sparse_index_bytes
        + sum(buffer.numel() * buffer.element_size() for buffer in model.buffers()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=("controller", "f64.add", "i64.div_s"),
        choices=("controller", "f64.add", "f64.div", "f64.sqrt", "i64.div_s"),
    )
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--profile-memory", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1 or args.threads < 1:
        parser.error("iterations and threads must be positive")
    torch.set_num_threads(args.threads)
    with torch.inference_mode():
        for name in args.cases:
            source, inputs = fixture(name)
            start = time.perf_counter()
            compact = CompactCircuit(source)
            compact_seconds = time.perf_counter() - start
            models = (("sparse", source), ("fixed", FixedWireCircuit(source)), ("compact", compact))
            expected = source(inputs)
            variants = {}
            for variant, model in models:
                assert torch.equal(model(inputs), expected)
                start = time.perf_counter()
                for _ in range(args.iterations):
                    result = model(inputs)
                elapsed = (time.perf_counter() - start) / args.iterations
                assert torch.equal(result, expected)
                variants[variant] = {"forward_seconds": elapsed, **storage(model)}
                if args.profile_memory:
                    variants[variant]["memory"] = tensor_memory_profile(model, inputs)
            print(
                json.dumps(
                    {
                        "case": name,
                        "iterations": args.iterations,
                        "threads": args.threads,
                        "compaction_seconds": compact_seconds,
                        "compact_statistics": compact.statistics(),
                        "variants": variants,
                        "torch": torch.__version__,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
