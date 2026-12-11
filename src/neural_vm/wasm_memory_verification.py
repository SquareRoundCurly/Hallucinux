"""Full-page memory evidence against independent backend and Wasm execution.

Every neural step is compared with all core state bits and every memory bit.
Only the model's own raw tensors are fed back. Wasmtime is an external oracle,
and initial input bytes are supplied identically to the independent instances.
"""

import hashlib
import importlib.metadata
import platform
import random
import resource
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from neural_vm.wasm_binary import WasmInstantiationError
from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_neural import (
    HALTED,
    OUTPUT,
    OUTPUT_VALID,
    compile_model,
    decode_full_state,
    encode_full_state,
    encode_state,
    load_model,
    save_model,
)
from neural_vm.wasm_reference import step
from neural_vm.wasm_types import MEMORY_BYTES, WORD_MASK, Fault, Op, initial_state

DEFAULT_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "wasm"
ACCESS_OPS = frozenset(
    (Op.LOAD, Op.LOAD8_S, Op.LOAD8_U, Op.LOAD16_S, Op.LOAD16_U, Op.STORE, Op.STORE8, Op.STORE16)
)
SEED = 5005


@dataclass(frozen=True)
class MemoryCase:
    parameters: tuple[int, ...] = ()
    inputs: tuple[tuple[int, bytes], ...] = ()


def default_cases(seed_cases: int = 256) -> dict[str, list[MemoryCase]]:
    """Fixed examples plus reproducible address/value pairs across the full page."""
    rng = random.Random(SEED)
    access = [
        MemoryCase((rng.randrange(MEMORY_BYTES - 3), rng.getrandbits(32)))
        for _ in range(seed_cases)
    ]
    access += [
        MemoryCase((address, value))
        for address, value in (
            (0, 0),
            (1, 0x80FF81FE),
            (255, 0xFFFF8000),
            (256, WORD_MASK),
            (32767, 0x80000000),
            (65532, 0xABCDEF01),
        )
    ]
    words = b"".join(value.to_bytes(4, "little") for value in (WORD_MASK, 2, 0x80000000, 7, 9))
    return {
        "memory_access": access,
        "memory_sum": [MemoryCase((16, count)) for count in (0, 1, 4)]
        + [MemoryCase((257, 5), ((257, words),))],
        "memory_mutate": [
            MemoryCase((index, delta)) for index, delta in ((0, 5), (1, WORD_MASK), (3, 0x80000000))
        ],
        "memory_copy": [
            MemoryCase((destination, source, count))
            for destination, source, count in (
                (128, 64, 10),
                (66, 64, 8),
                (64, 66, 8),
                (64, 64, 10),
                (0, 0, 0),
            )
        ],
        "memory_string": [
            MemoryCase((0, 72)),
            MemoryCase((4, 33)),
            MemoryCase((1, 255)),
            MemoryCase((2, 88), ((64, b"neural\x00"),)),
        ],
        "memory_bounds": [
            MemoryCase((address, value))
            for address, value in (
                (0, 0x12345678),
                (1, WORD_MASK),
                (65531, 0x80FF00AA),
                (65532, 0x12345678),
                (65533, WORD_MASK),
                (WORD_MASK, WORD_MASK),
            )
        ],
        "memory_offsets": [
            MemoryCase((address, value))
            for address, value in ((0, 42), (1, 42), (WORD_MASK, WORD_MASK))
        ],
        "memory_size": [MemoryCase((growth,)) for growth in (0, 1, WORD_MASK)],
    }


def _encoded_memory(image: bytes) -> torch.Tensor:
    """Independent comparison codec; it never replaces the live model memory."""
    values = np.frombuffer(image, dtype=np.uint8)
    bits = np.unpackbits(values, bitorder="little").reshape(1, MEMORY_BYTES, 8)
    return torch.from_numpy(bits).to(torch.float64)


def _assert_state(actual, expected_core, expected_memory, name, parameters, instruction):
    core, memory = actual
    if not torch.equal(core, expected_core):
        raise AssertionError(
            f"{name}{tuple(parameters)} core state divergence at instruction {instruction}"
        )
    if not torch.equal(memory, expected_memory):
        raise AssertionError(
            f"{name}{tuple(parameters)} memory divergence at instruction {instruction}"
        )


def _native_run(wasmtime, engine, module, case: MemoryCase):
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
    memory = instance.exports(store)["memory"]
    if memory.data_len(store) != MEMORY_BYTES:
        raise AssertionError("Independent memory does not contain exactly one page")
    for offset, data in case.inputs:
        memory.write(store, data, offset)
    parameters = [((value & WORD_MASK) ^ (1 << 31)) - (1 << 31) for value in case.parameters]
    trap = None
    result = None
    try:
        result = instance.exports(store)["main"](store, *parameters)
        result = None if result is None else result & WORD_MASK
    except wasmtime.Trap as error:
        if error.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS:
            trap = "MEMORY_OUT_OF_BOUNDS"
        elif error.trap_code == wasmtime.TrapCode.UNREACHABLE:
            trap = "UNREACHABLE"
        else:
            raise AssertionError(f"Unexpected independent runtime trap: {error}") from error
    return {
        "result": result,
        "stdout": bytes(stdout),
        "trap": trap,
        "memory": bytes(memory.read(store)),
    }


def _verify_initialization(wasmtime, engine) -> list[dict[str, object]]:
    """Compare valid images and failure phase, including empty boundary segments."""
    cases = (
        ("zero", "", False),
        ("ordered_overlap", '(data (i32.const 5) "ABCD") (data (i32.const 7) "xy")', False),
        ("last_byte", '(data (i32.const 65535) "z")', False),
        ("empty_at_end", '(data (i32.const 65536) "")', False),
        ("cross_end", '(data (i32.const 65535) "xy")', True),
        ("empty_after_end", '(data (i32.const 65537) "")', True),
        ("unsigned_negative", '(data (i32.const -1) "x")', True),
    )
    reports = []
    for name, segments, fails in cases:
        source = f'(module (memory (export "memory") 1 1) {segments} (func (export "main")))'
        binary = bytes(wasmtime.wat2wasm(source))
        module = wasmtime.Module(engine, binary)
        own_failed = False
        image = None
        try:
            image = compile_wasm(binary).memory_image
        except WasmInstantiationError:
            own_failed = True
        native_failed = False
        native_image = None
        store = wasmtime.Store(engine)
        store.set_fuel(1_000_000)
        try:
            instance = wasmtime.Instance(store, module, [])
            native_image = bytes(instance.exports(store)["memory"].read(store))
        except wasmtime.Trap as error:
            if error.trap_code != wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS:
                raise AssertionError(f"Unexpected initialization trap: {error}") from error
            native_failed = True
        if own_failed != fails or native_failed != fails or image != native_image:
            raise AssertionError(f"Initialization case {name} disagrees with Wasmtime")
        reports.append(
            {
                "case": name,
                "initialization_failure": fails,
                "memory_bytes_compared": 0 if fails else MEMORY_BYTES,
            }
        )
    return reports


def verify_memory(
    artifact_dir: str | Path,
    *,
    cases: Mapping[str, Sequence[MemoryCase]] | None = None,
    seed_cases: int = 256,
    example_dir: str | Path = DEFAULT_EXAMPLES,
    max_steps: int = 10_000,
) -> dict[str, object]:
    """Reload one model per binary and compare complete independent executions."""
    import wasmtime

    if type(seed_cases) is not int or seed_cases < 0:
        raise ValueError("seed_cases must be nonnegative")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be positive")
    full_suite = cases is None
    supplied = (
        default_cases(seed_cases)
        if full_suite
        else {name: list(rows) for name, rows in cases.items()}
    )
    if not supplied or any(not rows for rows in supplied.values()):
        raise ValueError("verification needs at least one invocation per named module")
    if any(not isinstance(name, str) or not name.isidentifier() for name in supplied):
        raise ValueError("fixture names must be plain identifiers")
    if any(not isinstance(case, MemoryCase) for rows in supplied.values() for case in rows):
        raise ValueError("invocations must be MemoryCase objects")
    artifacts = Path(artifact_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    total_steps = total_cases = memory_attempts = memory_completed = 0
    model_seconds = 0.0
    module_reports = {}
    try:
        config = wasmtime.Config()
        config.consume_fuel = True
        engine = wasmtime.Engine(config)
        initialization = _verify_initialization(wasmtime, engine)
        with torch.inference_mode():
            for name, invocations in supplied.items():
                binary = (Path(example_dir) / f"{name}.wasm").read_bytes()
                native_module = wasmtime.Module(engine, binary)
                before = perf_counter()
                lowered = compile_wasm(binary)
                model = compile_model(lowered)
                construction_seconds = perf_counter() - before
                if lowered.memory_image is None:
                    raise ValueError("memory verification fixtures must declare a memory")
                checkpoint = artifacts / f"{name}.pt"
                save_model(model, checkpoint)
                del model
                before = perf_counter()
                model = load_model(checkpoint)
                load_seconds = perf_counter() - before
                rows = []
                module_steps = module_attempts = module_completed = 0
                module_seconds = 0.0
                for case in invocations:
                    native = _native_run(wasmtime, engine, native_module, case)
                    reference = initial_state(
                        case.parameters, lowered.parameter_count, lowered.memory_image, case.inputs
                    )
                    state = encode_full_state(
                        initial_state(
                            case.parameters, model.parameter_count, model.memory_image, case.inputs
                        )
                    )
                    expected_image = reference.memory
                    expected_memory = _encoded_memory(expected_image)
                    _assert_state(
                        state, encode_state(reference), expected_memory, name, case.parameters, 0
                    )
                    stdout = bytearray()
                    steps = attempts = completed = 0
                    for _ in range(max_steps):
                        if bool(state[0][0, HALTED]):
                            break
                        is_memory_access = lowered.instructions[reference.pc].op in ACCESS_OPS
                        before = perf_counter()
                        state = model(state)
                        module_seconds += perf_counter() - before
                        reference = step(lowered.instructions, reference)
                        steps += 1
                        if is_memory_access:
                            attempts += 1
                            completed += int(reference.error == Fault.OK)
                        if reference.memory is not expected_image:
                            expected_image = reference.memory
                            expected_memory = _encoded_memory(expected_image)
                        _assert_state(
                            state,
                            encode_state(reference),
                            expected_memory,
                            name,
                            case.parameters,
                            steps,
                        )
                        if bool(state[0][0, OUTPUT_VALID]):
                            stdout.append(
                                sum(
                                    int(value) << bit
                                    for bit, value in enumerate(state[0][0, OUTPUT].tolist())
                                )
                            )
                    final = decode_full_state(state)
                    if not final.halted:
                        raise AssertionError(
                            f"{name}{case.parameters} exceeded {max_steps} instructions"
                        )
                    if final.error not in (Fault.OK, Fault.UNREACHABLE, Fault.MEMORY_OUT_OF_BOUNDS):
                        raise AssertionError(f"Unexpected backend fault: {final.error.name}")
                    trap = None if final.error == Fault.OK else final.error.name
                    if not trap and final.sp != lowered.result_count:
                        raise AssertionError("Incorrect final return-stack depth")
                    result = None if trap or not lowered.result_count else final.stack[0]
                    if (result, bytes(stdout), trap, final.memory) != (
                        native["result"],
                        native["stdout"],
                        native["trap"],
                        native["memory"],
                    ):
                        raise AssertionError(
                            f"{name}{case.parameters} disagrees with Wasmtime "
                            "memory/result/stdout/trap"
                        )
                    rows.append(
                        {
                            "parameters": list(case.parameters),
                            "runtime_inputs": [
                                {"offset": offset, "hex": data.hex()}
                                for offset, data in case.inputs
                            ],
                            "steps": steps,
                            "memory_access_attempts": attempts,
                            "completed_memory_accesses": completed,
                            "result_u32": result,
                            "stdout_hex": stdout.hex(),
                            "stdout_text": stdout.decode("utf-8", errors="replace"),
                            "trap": trap,
                            "final_memory_sha256": hashlib.sha256(final.memory).hexdigest(),
                        }
                    )
                    module_steps += steps
                    module_attempts += attempts
                    module_completed += completed
                module_reports[name] = {
                    "binary_sha256": hashlib.sha256(binary).hexdigest(),
                    "lowered_instructions": len(lowered.instructions),
                    "checkpoint": str(checkpoint),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    "initializer_bytes": len(lowered.memory_image),
                    "model": model.statistics(),
                    "construction_seconds": construction_seconds,
                    "load_seconds": load_seconds,
                    "inference_seconds": module_seconds,
                    "instruction_steps": module_steps,
                    "memory_access_attempts": module_attempts,
                    "completed_memory_accesses": module_completed,
                    "invocations": rows,
                }
                total_steps += module_steps
                total_cases += len(rows)
                memory_attempts += module_attempts
                memory_completed += module_completed
                model_seconds += module_seconds
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        actual_seed_cases = seed_cases if full_suite else 0
        return {
            "status": "passed",
            "milestone_targets_met": full_suite
            and actual_seed_cases >= 256
            and memory_completed >= 1000,
            "modules_verified": len(module_reports),
            "invocations_verified": total_cases,
            "seed": SEED,
            "seeded_access_cases": actual_seed_cases,
            "instruction_steps": total_steps,
            "memory_access_attempts": memory_attempts,
            "completed_memory_accesses": memory_completed,
            "memory_bytes_compared_per_state": MEMORY_BYTES,
            "full_memory_bytes_compared": (total_steps + total_cases) * MEMORY_BYTES,
            "state_divergences": 0,
            "memory_divergences": 0,
            "runtime_disagreements": 0,
            "max_state_bit_error": 0.0,
            "initialization_cases": initialization,
            "compiled_models": len(module_reports),
            "loaded_checkpoints": len(module_reports),
            "inference_seconds": model_seconds,
            "instructions_per_second": total_steps / model_seconds if model_seconds else 0,
            "completed_memory_accesses_per_second": memory_completed / model_seconds
            if model_seconds
            else 0,
            "verification_seconds": perf_counter() - started,
            "process_peak_rss_bytes": peak if platform.system() == "Darwin" else peak * 1024,
            "benchmark_note": (
                "CPU FP64, one thread, batch one. Timing covers model calls only, including "
                "the full-page memory circuitry. It excludes oracles, comparison, serialization "
                "and I/O. RSS includes both runtimes and verification."
            ),
            "comparison_note": (
                "Every core bit and all 65536 memory bytes are checked after every neural "
                "instruction, plus initialization. Cached reference encodings only avoid "
                "re-encoding unchanged immutable bytes; all equality scans still occur. "
                "Report hashes identify artifacts and never replace equality checks."
            ),
            "recurrence_note": (
                "Raw model core and memory tensors feed back unchanged; both conventional "
                "executors are independent oracles. Runtime input bytes are applied once "
                "before execution."
            ),
            "coverage_note": (
                "Finite boundary and seeded accesses, not exhaustive over all "
                "address/value/program combinations."
            ),
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "wasmtime": importlib.metadata.version("wasmtime"),
            "threads": 1,
            "batch_size": 1,
            "modules": module_reports,
        }
    finally:
        torch.set_num_threads(previous_threads)
