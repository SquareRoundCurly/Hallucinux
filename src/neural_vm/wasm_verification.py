"""Differential evidence for real Wasm binaries, neural weights and stdout.

Wasmtime is an independent development oracle only. Neural recurrence receives
its own previous tensor, never the oracle's state or a Wasmtime-computed value.
"""

import hashlib
import importlib.metadata
import platform
import random
import resource
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter

import torch

from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_neural import (
    HALTED,
    OUTPUT,
    OUTPUT_VALID,
    compile_model,
    decode_state,
    encode_state,
    load_model,
    save_model,
)
from neural_vm.wasm_reference import step
from neural_vm.wasm_types import WORD_MASK, Fault, initial_state

DEFAULT_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "wasm"


def default_cases() -> dict[str, list[tuple[int, ...]]]:
    """Finite, deterministic coverage; 32-bit input space is not exhausted."""
    rng = random.Random(4004)
    arithmetic = [
        (0, 0),
        (0, WORD_MASK),
        (1, WORD_MASK),
        (WORD_MASK, 1),
        (WORD_MASK, WORD_MASK),
        (0x7FFFFFFF, 1),
        (0x80000000, 1),
        (0x80000000, WORD_MASK),
        (65536, 65536),
        (0xAAAAAAAA, 0x55555555),
        (6, 7),
        (0x7FFFFFFF, 0x7FFFFFFF),
    ]
    arithmetic += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(16)]
    return {
        "arithmetic": arithmetic,
        "functions": [(n,) for n in (0, 1, -1, 17, 0x7FFFFFFF, 0x80000000, WORD_MASK)],
        "sum": [(n,) for n in (0, 1, 2, 10, 31)],
        "stdout": [(0, 8), (1, 9), (6, 7), (9, 11)],
        "branches": [(n,) for n in (-1, -0x80000000, 0, 1, 19, 0x7FFFFFFF)],
        "traps": [(0,), (1,)],
        "echo": [(n,) for n in (0, 65, 255, 256, WORD_MASK)],
    }


def _native_run(wasmtime, engine, module, args):
    """Execute only the independent oracle, with fresh host I/O per invocation."""
    store = wasmtime.Store(engine)
    store.set_fuel(1_000_000)
    stdout = bytearray()
    linker = wasmtime.Linker(engine)
    linker.define_func(
        "env",
        "putchar",
        wasmtime.FuncType([wasmtime.ValType.i32()], []),
        lambda value: stdout.append(value & 255),
    )
    instance = linker.instantiate(store, module)
    parameters = [((value & WORD_MASK) ^ (1 << 31)) - (1 << 31) for value in args]
    try:
        value = instance.exports(store)["main"](store, *parameters)
        return {
            "result": None if value is None else value & WORD_MASK,
            "stdout": bytes(stdout),
            "trap": None,
        }
    except wasmtime.Trap as error:
        if error.trap_code != wasmtime.TrapCode.UNREACHABLE:
            raise AssertionError(f"Unexpected independent runtime trap: {error}") from error
        return {"result": None, "stdout": bytes(stdout), "trap": "UNREACHABLE"}


def verify_wasm(
    artifact_dir: str | Path,
    *,
    cases: Mapping[str, Sequence[Sequence[int]]] | None = None,
    example_dir: str | Path = DEFAULT_EXAMPLES,
    max_steps: int = 10_000,
) -> dict[str, object]:
    """Verify fixture invocations through one saved/reloaded model per module.

    Model-call timing is sequential batch-one CPU execution. Decoding only reads
    output events and the final state; the reference never supplies model input.
    A reduced case mapping is useful for focused checks and is labeled partial.
    """
    import wasmtime

    supplied_cases = (
        default_cases() if cases is None else {name: list(rows) for name, rows in cases.items()}
    )
    if not supplied_cases or any(not rows for rows in supplied_cases.values()):
        raise ValueError("verification needs at least one invocation per named module")
    if any(not isinstance(name, str) or not name.isidentifier() for name in supplied_cases):
        raise ValueError("fixture names must be plain identifiers")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be positive")
    artifacts = Path(artifact_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    examples = Path(example_dir)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    config = wasmtime.Config()
    config.consume_fuel = True
    engine = wasmtime.Engine(config)
    module_reports = {}
    total_steps = total_cases = 0
    inference_seconds = 0.0
    try:
        with torch.inference_mode():
            for name, invocations in supplied_cases.items():
                binary = (examples / f"{name}.wasm").read_bytes()
                native_module = wasmtime.Module(engine, binary)
                before = perf_counter()
                lowered = compile_wasm(binary)
                model = compile_model(lowered)
                compile_seconds = perf_counter() - before
                checkpoint = artifacts / f"{name}.pt"
                save_model(model, checkpoint)
                del model
                before = perf_counter()
                model = load_model(checkpoint)
                load_seconds = perf_counter() - before
                rows = []
                module_seconds = 0.0
                module_steps = 0
                for parameters in invocations:
                    native = _native_run(wasmtime, engine, native_module, parameters)
                    reference = initial_state(parameters, lowered.parameter_count)
                    state = encode_state(reference)
                    stdout = bytearray()
                    steps = 0
                    for _ in range(max_steps):
                        if bool(state[0, HALTED]):
                            break
                        before = perf_counter()
                        state = model(state)
                        elapsed = perf_counter() - before
                        module_seconds += elapsed
                        reference = step(lowered.instructions, reference)
                        expected = encode_state(reference)
                        steps += 1
                        if not torch.equal(state, expected):
                            maximum = float((state - expected).abs().max())
                            raise AssertionError(
                                f"{name}{tuple(parameters)} state divergence at instruction "
                                f"{steps}; maximum bit error {maximum}"
                            )
                        if bool(state[0, OUTPUT_VALID]):
                            byte = sum(
                                int(value) << bit
                                for bit, value in enumerate(state[0, OUTPUT].tolist())
                            )
                            stdout.append(byte)
                    final = decode_state(state)
                    if not final.halted:
                        raise AssertionError(
                            f"{name}{tuple(parameters)} exceeded {max_steps} instructions"
                        )
                    if final.error not in (Fault.OK, Fault.UNREACHABLE):
                        raise AssertionError(
                            f"{name}{tuple(parameters)} backend fault: {final.error.name}"
                        )
                    trap = None if final.error == Fault.OK else final.error.name
                    if not trap and final.sp != lowered.result_count:
                        raise AssertionError(
                            f"{name}{tuple(parameters)} has incorrect return stack depth"
                        )
                    result = None if trap or not lowered.result_count else final.stack[0]
                    if (result, bytes(stdout), trap) != (
                        native["result"],
                        native["stdout"],
                        native["trap"],
                    ):
                        raise AssertionError(
                            f"{name}{tuple(parameters)} disagrees with Wasmtime result/stdout/trap"
                        )
                    rows.append(
                        {
                            "parameters": list(parameters),
                            "result_u32": result,
                            "stdout_hex": stdout.hex(),
                            "stdout_text": stdout.decode("utf-8", errors="replace"),
                            "trap": trap,
                            "steps": steps,
                        }
                    )
                    module_steps += steps
                module_reports[name] = {
                    "binary_sha256": hashlib.sha256(binary).hexdigest(),
                    "lowered_instructions": len(lowered.instructions),
                    "parameter_count": lowered.parameter_count,
                    "result_count": lowered.result_count,
                    "local_count": lowered.local_count,
                    "checkpoint": str(checkpoint),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "compile_seconds": compile_seconds,
                    "load_seconds": load_seconds,
                    "inference_seconds": module_seconds,
                    "instruction_steps": module_steps,
                    "model": model.statistics(),
                    "invocations": rows,
                }
                total_steps += module_steps
                total_cases += len(rows)
                inference_seconds += module_seconds
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "status": "passed",
            "milestone_targets_met": supplied_cases == default_cases(),
            "scope": (
                "restricted real Wasm i32 arithmetic, functions, structured control and stdout"
            ),
            "modules_verified": len(module_reports),
            "invocations_verified": total_cases,
            "instruction_steps": total_steps,
            "max_state_bit_error": 0.0,
            "state_divergences": 0,
            "runtime_disagreements": 0,
            "compiled_models": len(module_reports),
            "loaded_checkpoints": len(module_reports),
            "inference_seconds": inference_seconds,
            "instructions_per_second": total_steps / inference_seconds if inference_seconds else 0,
            "verification_seconds": perf_counter() - started,
            "process_peak_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024,
            "benchmark_note": (
                "CPU FP64, one thread, batch one. Timing covers model calls only; excludes "
                "oracle, compilation, I/O and comparisons. Process RSS includes PyTorch, "
                "Wasmtime and verification allocations."
            ),
            "coverage_note": (
                "Finite boundary and seeded inputs, arithmetic seed 4004; not exhaustive over "
                "32-bit operands or all Wasm modules. One saved/reloaded model per fixture is "
                "reused across its runtime inputs."
            ),
            "recurrence_note": (
                "Each model receives its own raw tensor output. Full-state oracle comparisons "
                "precede halt handling; Wasmtime computes independent external results only."
            ),
            "stdout_abi": "env.putchar(i32)->(); emit low eight bits as one byte",
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "wasmtime": importlib.metadata.version("wasmtime"),
            "threads": 1,
            "batch_size": 1,
            "modules": module_reports,
        }
    finally:
        torch.set_num_threads(previous_threads)
