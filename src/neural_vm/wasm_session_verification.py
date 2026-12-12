"""Observe real session execution against independent, persistent oracles.

Hooks compare every raw state but never return a replacement. Conventional
execution supplies expected values only; session execution owns its recurrence.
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

from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_neural import compile_model, encode_state, load_model, save_model
from neural_vm.wasm_reference import step
from neural_vm.wasm_session import WasmSession, load_session, save_session
from neural_vm.wasm_types import MEMORY_BYTES, WORD_MASK, Fault, initial_state

DEFAULT_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "wasm"
SEED = 6006


@dataclass(frozen=True)
class SessionCase:
    parameters: tuple[int, ...] = ()
    inputs: tuple[tuple[int, bytes], ...] = ()
    reset_before: bool = False
    snapshot_before: bool = False
    max_steps: int | None = None


def command_case(command: bytes, **kwargs) -> SessionCase:
    """Transport raw command bytes; only the guest recognizes their meaning."""
    return SessionCase((1024, len(command)), ((1024, command),), **kwargs)


def default_cases(seed_commands: int = 16) -> dict[str, list[SessionCase]]:
    rng = random.Random(SEED)
    commands = [
        command_case(b"write hi"),
        command_case(b"append \x00\xff!"),
        command_case(b"read", snapshot_before=True),
        command_case(b"write "),
        command_case(b"read"),
        command_case(b"append a\n"),
        command_case(b"read"),
        command_case(b"write"),
        command_case(b"read x"),
        command_case(b"append"),
        command_case(b"clear"),
        command_case(b"unknown"),
        SessionCase((1023, 1)),
        SessionCase((2048, 1)),
        SessionCase((1024, 1025)),
        # Boundary setup is explicit host input, identical in all three engines.
        SessionCase(
            (1024, 8),
            ((0, (1023).to_bytes(4, "little")), (4096, b"x" * 1023), (1024, b"append !")),
        ),
        command_case(b"append x"),
        command_case(b"clear"),
        SessionCase((1024, 4), ((0, (1025).to_bytes(4, "little")), (1024, b"read"))),
        command_case(b"read", reset_before=True),
    ]
    for index in range(seed_commands):
        operation = rng.choice((b"write ", b"append ", b"read", b"clear", b"bad"))
        payload = bytes(rng.randrange(256) for _ in range(rng.randrange(5)))
        command = operation + payload if operation.endswith(b" ") else operation
        commands.append(command_case(command, snapshot_before=index == seed_commands // 2))
    return {
        "session_accumulator": [
            SessionCase((5,)),
            SessionCase((7,)),
            SessionCase((3,), snapshot_before=True),
            SessionCase((0xFFFFFFF1,)),
            SessionCase((0x80000000,)),
            SessionCase((-1,)),
            SessionCase((2,), reset_before=True),
        ],
        "workspace": commands,
        "memory_bounds": [
            SessionCase((65532, 0x12345678)),
            SessionCase((0, 0xABCD)),
            SessionCase((65533, WORD_MASK)),
            SessionCase((4, 0x80FF00AA), snapshot_before=True),
            SessionCase((65532, 0xAABBCCDD), max_steps=5),
            SessionCase((8, 3), snapshot_before=True),
            SessionCase((0, 7), reset_before=True),
        ],
    }


def _encoded_memory(image: bytes) -> torch.Tensor:
    bits = np.unpackbits(np.frombuffer(image, dtype=np.uint8), bitorder="little")
    return torch.from_numpy(bits.reshape(1, MEMORY_BYTES, 8)).to(torch.float64)


class _Observation:
    def __init__(self, lowered, memory, case, name):
        self.lowered = lowered
        self.state = initial_state(case.parameters, lowered.parameter_count, memory, case.inputs)
        self.expected_image = self.state.memory
        self.expected_memory = _encoded_memory(self.expected_image)
        self.name = name
        self.steps = 0
        self.stdout = bytearray()
        self.previous = None
        self.started = 0.0
        self.inference_seconds = 0.0

    def _compare(self, actual):
        if not torch.equal(actual[0], encode_state(self.state)):
            raise AssertionError(f"{self.name} core divergence at instruction {self.steps}")
        if self.state.memory is not self.expected_image:
            self.expected_image = self.state.memory
            self.expected_memory = _encoded_memory(self.expected_image)
        if not torch.equal(actual[1], self.expected_memory):
            raise AssertionError(f"{self.name} memory divergence at instruction {self.steps}")

    def before(self, model, arguments):
        actual = arguments[0]
        if self.previous is not None and (
            actual[0] is not self.previous[0] or actual[1] is not self.previous[1]
        ):
            raise AssertionError(f"{self.name} did not feed back its own raw state tensors")
        if self.steps == 0:
            self._compare(actual)
        self.started = perf_counter()

    def after(self, model, arguments, actual):
        self.inference_seconds += perf_counter() - self.started
        self.state = step(self.lowered.instructions, self.state)
        self.steps += 1
        self._compare(actual)
        if self.state.output_valid:
            self.stdout.append(self.state.output_value)
        self.previous = actual


def _checked_call(session, lowered, memory, case, max_steps, name):
    observation = _Observation(lowered, memory, case, name)
    before = session.model.register_forward_pre_hook(observation.before)
    after = session.model.register_forward_hook(observation.after)
    budget = max_steps if case.max_steps is None else case.max_steps
    try:
        report = session.call(case.parameters, budget, memory_inputs=case.inputs)
    finally:
        before.remove()
        after.remove()
    state = observation.state
    status = "trap" if state.error else "halted" if state.halted else "step_limit"
    if status == "step_limit" and case.max_steps is None:
        raise AssertionError(f"{name} exceeded {budget} instructions")
    result = state.stack[0] if status == "halted" and lowered.result_count else None
    if status == "halted" and state.sp != lowered.result_count:
        raise AssertionError(f"{name} incorrect final return-stack depth")
    if (
        report["status"],
        report["error"],
        report["steps"],
        report["return_bits"],
        bytes(report["stdout_bytes"]),
        session.memory_bytes(),
    ) != (
        status,
        state.error.name,
        observation.steps,
        result,
        bytes(observation.stdout),
        state.memory,
    ):
        raise AssertionError(f"{name} session report or persistent memory disagrees with reference")
    return report, observation


class _NativeSession:
    def __init__(self, wasmtime, engine, module):
        self.wasmtime = wasmtime
        self.store = wasmtime.Store(engine)
        self.store.set_fuel(1_000_000)
        self.stdout = bytearray()
        linker = wasmtime.Linker(engine)
        linker.define_func(
            "env",
            "putchar",
            wasmtime.FuncType([wasmtime.ValType.i32()], []),
            lambda value: self.stdout.append(value & 255),
        )
        self.instance = linker.instantiate(self.store, module)
        self.memory = self.instance.exports(self.store)["memory"]
        if self.memory.data_len(self.store) != MEMORY_BYTES:
            raise AssertionError("Independent memory does not contain exactly one page")

    def call(self, case):
        self.stdout.clear()
        self.store.set_fuel(1_000_000)
        for offset, data in case.inputs:
            self.memory.write(self.store, data, offset)
        parameters = [((value & WORD_MASK) ^ (1 << 31)) - (1 << 31) for value in case.parameters]
        result = None
        fault = Fault.OK.name
        try:
            value = self.instance.exports(self.store)["main"](self.store, *parameters)
            result = None if value is None else value & WORD_MASK
        except self.wasmtime.Trap as error:
            if error.trap_code == self.wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS:
                fault = Fault.MEMORY_OUT_OF_BOUNDS.name
            elif error.trap_code == self.wasmtime.TrapCode.UNREACHABLE:
                fault = Fault.UNREACHABLE.name
            else:
                raise AssertionError(f"Unexpected independent runtime trap: {error}") from error
        return result, bytes(self.stdout), fault, bytes(self.memory.read(self.store))


def verify_sessions(
    artifact_dir: str | Path,
    *,
    cases: Mapping[str, Sequence[SessionCase]] | None = None,
    seed_commands: int = 16,
    example_dir: str | Path = DEFAULT_EXAMPLES,
    max_steps: int = 10_000,
) -> dict[str, object]:
    """Verify actual saved-model sessions, their snapshots and independent state."""
    import wasmtime

    if type(seed_commands) is not int or seed_commands < 0:
        raise ValueError("seed_commands must be nonnegative")
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError("max_steps must be positive")
    full_suite = cases is None
    supplied = default_cases(seed_commands) if full_suite else dict(cases)
    if not supplied or any(not rows for rows in supplied.values()):
        raise ValueError("verification needs at least one invocation per named module")
    if any(not isinstance(name, str) or not name.isidentifier() for name in supplied):
        raise ValueError("fixture names must be plain identifiers")
    if any(not isinstance(case, SessionCase) for rows in supplied.values() for case in rows):
        raise ValueError("invocations must be SessionCase objects")
    artifacts = Path(artifact_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    module_reports = {}
    total_steps = calls = native_calls = snapshot_calls = resets = 0
    model_seconds = 0.0
    try:
        config = wasmtime.Config()
        config.consume_fuel = True
        engine = wasmtime.Engine(config)
        with torch.inference_mode():
            for name, invocations in supplied.items():
                binary = (Path(example_dir) / f"{name}.wasm").read_bytes()
                lowered = compile_wasm(binary)
                if lowered.memory_image is None:
                    raise ValueError("session verification fixtures must declare a memory")
                checkpoint = artifacts / f"{name}.pt"
                save_model(compile_model(lowered), checkpoint)
                model = load_model(checkpoint)
                session = WasmSession(model)
                isolated = WasmSession(model)
                archived = []
                reference_memory = lowered.memory_image
                native_module = wasmtime.Module(engine, binary)
                native = _NativeSession(wasmtime, engine, native_module)
                rows, snapshots = [], []
                module_steps = module_calls = 0
                module_seconds = 0.0
                if session.memory_bytes() != reference_memory:
                    raise AssertionError(f"{name} initial memory disagrees with reference")
                for index, case in enumerate(invocations):
                    if case.reset_before:
                        session.reset()
                        reference_memory = lowered.memory_image
                        native = _NativeSession(wasmtime, engine, native_module)
                        resets += 1
                    restored = None
                    if case.snapshot_before:
                        snapshot = artifacts / f"{name}-{index}.session"
                        save_session(session, snapshot)
                        restored = load_session(model, snapshot)
                        if restored.memory_bytes() != reference_memory:
                            raise AssertionError(f"{name} restored snapshot changed memory")
                        snapshots.append({"path": str(snapshot), "bytes": snapshot.stat().st_size})
                    report, observed = _checked_call(
                        session, lowered, reference_memory, case, max_steps, f"{name}[{index}]"
                    )
                    compared_native = native is not None and report["status"] != "step_limit"
                    if compared_native:
                        expected = native.call(case)
                        actual = (
                            report["return_bits"],
                            bytes(report["stdout_bytes"]),
                            report["error"],
                            session.memory_bytes(),
                        )
                        if actual != expected:
                            raise AssertionError(
                                f"{name}[{index}] disagrees with persistent Wasmtime"
                            )
                        native_calls += 1
                    else:
                        # Wasmtime fuel does not correspond to lowered instruction counts.
                        # Never repair its memory from either neural or reference execution.
                        native = None
                    module_steps += observed.steps
                    module_seconds += observed.inference_seconds
                    module_calls += 1
                    if restored is not None:
                        restored_report, restored_observed = _checked_call(
                            restored,
                            lowered,
                            reference_memory,
                            case,
                            max_steps,
                            f"{name}[{index}] restored",
                        )
                        keys = ("status", "error", "steps", "return_bits", "stdout_bytes")
                        if any(restored_report[key] != report[key] for key in keys) or (
                            restored.memory_bytes() != session.memory_bytes()
                        ):
                            raise AssertionError(f"{name} resumed continuation differs")
                        archived.append((session, session.memory_bytes()))
                        session = restored
                        module_steps += restored_observed.steps
                        module_seconds += restored_observed.inference_seconds
                        module_calls += 1
                        snapshot_calls += 1
                    reference_memory = observed.state.memory
                    if isolated.memory_bytes() != lowered.memory_image or any(
                        original.memory_bytes() != image for original, image in archived
                    ):
                        raise AssertionError(f"{name} independent session memory was modified")
                    rows.append(
                        {
                            "parameters": list(case.parameters),
                            "inputs": [
                                {"offset": offset, "hex": data.hex()}
                                for offset, data in case.inputs
                            ],
                            "reset_before": case.reset_before,
                            "snapshot_before": case.snapshot_before,
                            "status": report["status"],
                            "error": report["error"],
                            "steps": observed.steps,
                            "return_bits": report["return_bits"],
                            "stdout_hex": bytes(report["stdout_bytes"]).hex(),
                            "compared_with_wasmtime": compared_native,
                            "memory_sha256": hashlib.sha256(reference_memory).hexdigest(),
                        }
                    )
                module_reports[name] = {
                    "binary_sha256": hashlib.sha256(binary).hexdigest(),
                    "checkpoint": str(checkpoint),
                    "checkpoint_bytes": checkpoint.stat().st_size,
                    "lowered_instructions": len(lowered.instructions),
                    "model": model.statistics(),
                    "instruction_steps": module_steps,
                    "session_call_executions": module_calls,
                    "inference_seconds": module_seconds,
                    "snapshots": snapshots,
                    "invocations": rows,
                }
                total_steps += module_steps
                calls += module_calls
                model_seconds += module_seconds
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {
            "status": "passed",
            "milestone_targets_met": full_suite and seed_commands >= 16,
            "modules_verified": len(module_reports),
            "compiled_models": len(module_reports),
            "loaded_checkpoints": len(module_reports),
            "session_call_executions": calls,
            "sequence_invocations": calls - snapshot_calls,
            "persistent_wasmtime_comparisons": native_calls,
            "snapshot_continuations": snapshot_calls,
            "resets": resets,
            "isolation_checks": calls - snapshot_calls,
            "seed": SEED,
            "seeded_commands": seed_commands if full_suite else 0,
            "instruction_steps": total_steps,
            "memory_bytes_compared_per_state": MEMORY_BYTES,
            "state_divergences": 0,
            "memory_divergences": 0,
            "runtime_disagreements": 0,
            "inference_seconds": model_seconds,
            "instructions_per_second": total_steps / model_seconds if model_seconds else 0,
            "verification_seconds": perf_counter() - started,
            "process_peak_rss_bytes": peak if platform.system() == "Darwin" else peak * 1024,
            "comparison_note": (
                "Observational hooks compare every core bit and all 65536 memory bytes after "
                "each actual session instruction, plus initial input state when a step runs. "
                "Hooks never replace output. Each call checks full persistent memory and "
                "result/stdout/trap against independent reference state. Ordinary sequences "
                "also use a retained Wasmtime instance; snapshots execute both continuations."
            ),
            "budget_note": (
                "A lowered-instruction step limit aborts the invocation and retains completed "
                "writes. Budgeted runs and subsequent calls use the integer oracle only until "
                "reset: Wasmtime fuel counts different instructions. No oracle repairs memory."
            ),
            "benchmark_note": (
                "CPU FP64, one thread, batch one. Timing spans actual model forward calls, "
                "excluding observation comparisons, oracles, initialization, reports and I/O. "
                "Process RSS includes verification and both runtimes."
            ),
            "coverage_note": "Finite command sequences and boundaries; not exhaustive.",
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "wasmtime": importlib.metadata.version("wasmtime"),
            "threads": 1,
            "batch_size": 1,
            "modules": module_reports,
        }
    finally:
        torch.set_num_threads(previous_threads)
