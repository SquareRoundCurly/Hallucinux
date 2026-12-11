"""Neural execution: generic recurrence and readout, with no reference stepping."""

from collections.abc import Sequence
from time import perf_counter

import torch

from neural_vm.encoding import decode_state, encode_program, encode_state
from neural_vm.neural_cpu import HALTED, OUTPUT, OUTPUT_VALID, NeuralCPU
from neural_vm.reference import Instruction, State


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
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    model = NeuralCPU() if model is None else model
    tokens = encode_program(program)
    state = encode_state(State() if initial is None else initial)
    outputs = []
    steps = 0
    started = perf_counter()
    for _ in range(max_steps):
        if bool(state[0, HALTED] >= 0.5):
            break
        state = model(state, tokens)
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
