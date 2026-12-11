"""Run saved Wasm weights with raw recurrence and byte transport only."""

from time import perf_counter

import torch

from neural_vm.wasm_neural import (
    HALTED,
    OUTPUT,
    OUTPUT_VALID,
    WasmCPU,
    decode_state,
    encode_state,
)
from neural_vm.wasm_types import initial_state


@torch.inference_mode()
def run_wasm(
    model: WasmCPU,
    parameters: list[int] | tuple[int, ...] = (),
    max_steps: int = 10_000,
) -> dict[str, object]:
    """Initialize arguments once, then let the neural model execute all guest work.

    Output events are transported as bytes; the host does not format guest
    numbers, call guest functions, inspect opcodes or execute Wasmtime.
    """
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    state = encode_state(initial_state(parameters, model.parameter_count))
    stdout = bytearray()
    steps = 0
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    started = perf_counter()
    try:
        for _ in range(max_steps):
            if bool(state[0, HALTED] >= 0.5):
                break
            state = model(state)
            steps += 1
            if bool(state[0, OUTPUT_VALID] >= 0.5):
                stdout.append(
                    sum(int(value >= 0.5) << bit for bit, value in enumerate(state[0, OUTPUT]))
                )
        elapsed = perf_counter() - started
        final = decode_state(state)
        status = "trap" if final.error else "halted" if final.halted else "step_limit"
        if status == "halted" and final.sp != model.result_count:
            raise RuntimeError("model halted with a stack inconsistent with its return signature")
        result = final.stack[0] if status == "halted" and model.result_count else None
        return {
            "status": status,
            "export": model.export_name,
            "parameters": list(parameters),
            "steps": steps,
            "return_value": result if result is None or result < (1 << 31) else result - (1 << 32),
            "return_bits": result,
            "stdout_bytes": list(stdout),
            "stdout_text": stdout.decode("utf-8", errors="replace"),
            "error": final.error.name,
            "execution_seconds": elapsed,
            "lowered_instructions_per_second": steps / elapsed if elapsed else 0,
            "threads": 1,
            "model": model.statistics(),
        }
    finally:
        torch.set_num_threads(previous_threads)
