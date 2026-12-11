"""Neural execution: generic recurrence and readout, with no reference stepping."""

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from neural_vm.encoding import decode_state, encode_program, encode_state
from neural_vm.neural_cpu import HALTED, OUTPUT, OUTPUT_VALID, NeuralCPU
from neural_vm.reference import Instruction, State

if TYPE_CHECKING:
    from neural_vm.specialization import SpecializedCPU


@torch.inference_mode()
def run_neural(
    program: Sequence[Instruction],
    initial: State | None = None,
    max_steps: int = 10_000,
    model: NeuralCPU | None = None,
) -> dict[str, object]:
    """Feed raw neural states back until HALT or a host instruction limit.

    Integer conversion is exclusively final-state/output readout. Neither the
    decoded state nor the conventional interpreter feeds the next model step.
    """
    model = NeuralCPU() if model is None else model
    tokens = encode_program(program)
    return _run(model, lambda state: model(state, tokens), initial, max_steps)


@torch.inference_mode()
def run_specialized(
    model: SpecializedCPU, initial: State | None = None, max_steps: int = 10_000
) -> dict[str, object]:
    """Run a compiled or loaded model with state only; no bytecode is supplied."""
    return _run(model, model, initial, max_steps)


def _run(
    model: NeuralCPU | SpecializedCPU,
    step: Callable[[torch.Tensor], torch.Tensor],
    initial: State | None,
    max_steps: int,
) -> dict[str, object]:
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    state = encode_state(State() if initial is None else initial)
    outputs = []
    steps = 0
    started = perf_counter()
    for _ in range(max_steps):
        if bool(state[0, HALTED] >= 0.5):
            break
        state = step(state)
        steps += 1
        if bool(state[0, OUTPUT_VALID] >= 0.5):
            values = state[0, OUTPUT].tolist()
            outputs.append(sum(int(value >= 0.5) << bit for bit, value in enumerate(values)))
    elapsed = perf_counter() - started
    final = decode_state(state)
    return {
        "status": "fault" if final.error else "halted" if final.halted else "step_limit",
        "steps": steps,
        "outputs": outputs,
        "final_state": {
            "pc": final.pc,
            "sp": final.sp,
            "stack": final.stack,
            "memory": final.memory,
            "halted": final.halted,
            "error": final.error.name,
            "output_value": final.output_value,
            "output_valid": final.output_valid,
        },
        "execution_seconds": elapsed,
        "threads": torch.get_num_threads(),
        "instructions_per_second": steps / elapsed if elapsed else 0,
        "model": model.statistics(),
    }
