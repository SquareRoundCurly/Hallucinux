"""Differential validation. Oracle states never become neural execution input."""

import platform
import resource
from time import perf_counter

import torch

from neural_vm.adder import verify_adder
from neural_vm.encoding import encode_program, encode_state
from neural_vm.neural_cpu import HALTED, NeuralCPU
from neural_vm.programs import generated_program, long_loop_program, sum_program
from neural_vm.reference import State, step


def _compare_run(model, program, limit, require_halt):
    tokens = encode_program(program)
    reference = State()
    neural = encode_state(reference)
    steps = 0
    inference_seconds = 0.0
    started = perf_counter()
    with torch.inference_mode():
        for index in range(limit):
            if bool(neural[0, HALTED] >= 0.5):
                break
            before = perf_counter()
            neural = model(neural, tokens)  # Raw recurrence; no oracle state injection.
            inference_seconds += perf_counter() - before
            reference = step(program, reference)
            expected = encode_state(reference)
            if not torch.equal(neural, expected):
                difference = (neural - expected).abs()
                raise AssertionError(
                    f"State divergence at instruction {index + 1}; "
                    f"max bit error {float(difference.max())}"
                )
            steps += 1
    if require_halt and (not reference.halted or reference.error):
        raise AssertionError(f"Expected a clean halt, got {reference}")
    if not require_halt and (reference.halted or steps != limit):
        raise AssertionError("Long execution stopped before the active-instruction target")
    return {
        "steps": steps,
        "inference_seconds": inference_seconds,
        "verification_seconds": perf_counter() - started,
        "max_bit_error": 0.0,
        "halted": reference.halted,
        "memory_0": reference.memory[0],
    }


def verify_cpu(program_count: int = 100, long_steps: int = 10_000) -> dict[str, object]:
    """Build fixed weights and check complete states on new runtime programs."""
    if not isinstance(program_count, int) or program_count < 1:
        raise ValueError("program_count must be positive")
    if not isinstance(long_steps, int) or long_steps < 1:
        raise ValueError("long_steps must be positive")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    try:
        adder = verify_adder()
        if adder["status"] != "passed":
            raise AssertionError("The arithmetic component failed exhaustive validation")
        construction_started = perf_counter()
        model = NeuralCPU()
        construction_seconds = perf_counter() - construction_started
        # Same weights for every program and input; no specialization or training.
        summations = {}
        for value in (0, 1, 2, 10, 23, 127, 255):
            result = _compare_run(model, sum_program(value), 5000, True)
            if result["memory_0"] != value * (value + 1) // 2 % 256:
                raise AssertionError("Summation disagrees with independent integer formula")
            summations[str(value)] = result
        generated = [
            _compare_run(model, generated_program(seed), 2000, True)
            for seed in range(program_count)
        ]
        long_run = _compare_run(model, long_loop_program(), long_steps, False)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS bytes; explicitly label process-wide high-water mark.
        peak_bytes = rss if platform.system() == "Darwin" else rss * 1024
        all_runs = list(summations.values()) + generated + [long_run]
        inference_seconds = sum(run["inference_seconds"] for run in all_runs)
        instructions = sum(run["steps"] for run in all_runs)
        return {
            "status": "passed",
            "scope": "bounded recurrent transformer-style CPU; no pretrained language model",
            "milestone_targets_met": program_count >= 100 and long_steps >= 10_000,
            "adder": adder,
            "model": model.statistics(),
            "construction_seconds": construction_seconds,
            "summations": summations,
            "generated_programs": program_count,
            "generated_seed_range": [0, program_count - 1],
            "generated_instruction_steps": sum(run["steps"] for run in generated),
            "long_run": long_run,
            "total_instruction_steps": instructions,
            "bit_exact_divergences": 0,
            "inference_seconds": inference_seconds,
            "instructions_per_second": instructions / inference_seconds,
            "verification_seconds": perf_counter() - started,
            "process_peak_rss_bytes": peak_bytes,
            "memory_note": (
                "Process high-water RSS includes PyTorch, adder tests, and allocator caches; "
                "not model-only memory."
            ),
            "recurrence_note": (
                "One model step per VM instruction; state is 282 recurrent bits, "
                "not an appended token trace."
            ),
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "threads": 1,
        }
    finally:
        torch.set_num_threads(previous_threads)
