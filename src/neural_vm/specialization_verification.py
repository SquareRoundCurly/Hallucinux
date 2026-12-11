"""Compare a saved program-specific model with the CPU and integer oracle.

Both neural paths feed back their own raw tensor output. Oracle states are
encoded only for comparison, never as the input to a later neural step.
"""

import hashlib
import platform
import resource
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

import torch

from neural_vm.encoding import encode_program, encode_state
from neural_vm.neural_cpu import HALTED, NeuralCPU
from neural_vm.programs import input_sum_program, sum_initial_state
from neural_vm.reference import step
from neural_vm.specialization import compile_program, load_specialized, save_specialized


def _assert_equal(actual, expected, model_name, active_inputs, instruction):
    if torch.equal(actual, expected):
        return
    differences = (actual - expected).abs()
    row = int(torch.nonzero(torch.any(actual != expected, dim=1))[0, 0])
    raise AssertionError(
        f"{model_name} state divergence for N={active_inputs[row]} at instruction "
        f"{instruction}; max bit error {float(differences.max())}"
    )


def verify_specialization(
    checkpoint_path: str | Path,
    *,
    inputs: Iterable[int] = range(256),
    batch_size: int = 8,
) -> dict[str, object]:
    """Compile once, reload once, then compare every active instruction state.

    Small batches share one model and program. Halted rows are removed only
    after the entire output state has matched the independent interpreter.
    Reduced input sets are useful in tests but do not meet the milestone.
    """
    values = list(inputs)
    if (
        not values
        or any(type(value) is not int or not 0 <= value <= 255 for value in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("inputs must be distinct integers in 0..255")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be positive")
    path = Path(checkpoint_path)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    try:
        # This single program and checkpoint are reused across all runtime N.
        program = input_sum_program()
        before = perf_counter()
        compiled = compile_program(program)
        construction_seconds = perf_counter() - before
        path.parent.mkdir(parents=True, exist_ok=True)
        before = perf_counter()
        save_specialized(compiled, path)
        save_seconds = perf_counter() - before
        del compiled
        before = perf_counter()
        specialized = load_specialized(path)
        load_seconds = perf_counter() - before
        universal = NeuralCPU()
        tokens = encode_program(program)
        universal_seconds = 0.0
        specialized_seconds = 0.0
        total_steps = 0
        summations = {}
        with torch.inference_mode():
            for offset in range(0, len(values), batch_size):
                active_inputs = values[offset : offset + batch_size]
                reference = [sum_initial_state(value) for value in active_inputs]
                universal_state = torch.cat([encode_state(state) for state in reference])
                specialized_state = universal_state.clone()
                outputs = {value: [] for value in active_inputs}
                instruction = 0
                while active_inputs:
                    instruction += 1
                    if instruction > 4345:
                        raise AssertionError("Summation exceeded its maximum instruction count")
                    before = perf_counter()
                    universal_state = universal(universal_state, tokens)
                    universal_seconds += perf_counter() - before
                    before = perf_counter()
                    specialized_state = specialized(specialized_state)
                    specialized_seconds += perf_counter() - before
                    reference = [step(program, state) for state in reference]
                    expected = torch.cat([encode_state(state) for state in reference])
                    _assert_equal(
                        universal_state, expected, "Universal CPU", active_inputs, instruction
                    )
                    _assert_equal(
                        specialized_state, expected, "Specialized CPU", active_inputs, instruction
                    )
                    total_steps += len(active_inputs)
                    for value, state in zip(active_inputs, reference, strict=True):
                        if state.output_valid:
                            outputs[value].append(state.output_value)
                        if state.halted:
                            answer = value * (value + 1) // 2 % 256
                            if (
                                state.error
                                or state.sp != 0
                                or state.memory[0] != answer
                                or state.memory[1] != 0
                                or outputs[value] != [answer]
                                or instruction != 17 * value + 10
                            ):
                                raise AssertionError(
                                    f"N={value} disagrees with summation formula or clean halt"
                                )
                            summations[str(value)] = {
                                "steps": instruction,
                                "output": answer,
                                "memory_0": state.memory[0],
                                "halted": True,
                            }
                    # This is host scheduling only, after equality was established.
                    # It does not interpret opcodes or alter a live guest state.
                    alive = specialized_state[:, HALTED] == 0
                    live_rows = torch.nonzero(alive).flatten().tolist()
                    universal_state = universal_state[alive]
                    specialized_state = specialized_state[alive]
                    active_inputs = [active_inputs[row] for row in live_rows]
                    reference = [reference[row] for row in live_rows]
        expected_steps = sum(17 * value + 10 for value in values)
        if total_steps != expected_steps:
            raise AssertionError("Active instruction count differs from the independent formula")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = rss if platform.system() == "Darwin" else rss * 1024
        return {
            "status": "passed",
            "scope": "fixed-program specialization of the existing 8-bit recurrent neural CPU",
            "milestone_targets_met": set(values) == set(range(256)),
            "runtime_input": "N in initial memory[1]; initial memory[0] is cleared by the program",
            "program_instructions": len(program),
            "compiled_programs": 1,
            "loaded_checkpoints": 1,
            "inputs_verified": values,
            "summations": summations,
            "total_instruction_steps_per_model": total_steps,
            "expected_instruction_steps_per_model": expected_steps,
            "bit_exact_divergences": 0,
            "max_bit_error": 0.0,
            "specialized_model": specialized.statistics(),
            "universal_model": universal.statistics(),
            "checkpoint": str(path),
            "checkpoint_bytes": path.stat().st_size,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "construction_seconds": construction_seconds,
            "save_seconds": save_seconds,
            "load_seconds": load_seconds,
            "universal_inference_seconds": universal_seconds,
            "specialized_inference_seconds": specialized_seconds,
            "universal_instructions_per_second": total_steps / universal_seconds,
            "specialized_instructions_per_second": total_steps / specialized_seconds,
            "verification_seconds": perf_counter() - started,
            "batch_size_max": batch_size,
            "benchmark_note": (
                "CPU FP64, one thread, batches of independent states with halted rows removed. "
                "Timing covers model calls only, interleaved universal then specialized; "
                "excludes oracle, serialization and comparisons. This is batched throughput, "
                "not single-workspace latency or a comparison with previous single-state runs."
            ),
            "recurrence_note": (
                "Both models feed back their own raw output tensors; oracle states are used "
                "only for exact full-state comparisons. All live steps, including OUT and "
                "HALT, are compared before any halted row is removed."
            ),
            "process_peak_rss_bytes": peak_bytes,
            "memory_note": "Process high-water RSS includes PyTorch, both models and verifier.",
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "threads": 1,
        }
    finally:
        torch.set_num_threads(previous_threads)
