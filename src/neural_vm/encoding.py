"""Boundary codecs. These serialize data; they do not execute guest instructions."""

from collections.abc import Sequence

import torch

from neural_vm.neural_cpu import OPCODE_COUNT, STATE_WIDTH, TOKEN_WIDTH
from neural_vm.reference import Error, Instruction, State, validate_program


def bits(value: int, width: int) -> list[int]:
    return [(value >> bit) & 1 for bit in range(width)]


def encode_state(state: State) -> torch.Tensor:
    state = state.copy()  # Validate the external representation at the boundary.
    values = bits(state.pc, 8) + bits(state.sp, 5)
    values += [bit for value in state.stack + state.memory for bit in bits(value, 8)]
    values += [int(state.halted)] + bits(int(state.error), 3)
    values += bits(state.output_value, 8) + [int(state.output_valid)]
    return torch.tensor([values], dtype=torch.float64)


def decode_state(tensor: torch.Tensor) -> State:
    if tensor.shape != (1, STATE_WIDTH):
        raise ValueError(f"Expected a state tensor with shape (1, {STATE_WIDTH})")
    if not bool(torch.all((tensor == 0) | (tensor == 1))):
        raise ValueError("State output is not exactly binary")
    values = tensor[0].to(torch.int64).tolist()
    cursor = 0

    def take(width: int) -> int:
        nonlocal cursor
        result = sum(value << bit for bit, value in enumerate(values[cursor : cursor + width]))
        cursor += width
        return result

    return State(
        pc=take(8),
        sp=take(5),
        stack=[take(8) for _ in range(16)],
        memory=[take(8) for _ in range(16)],
        halted=bool(take(1)),
        error=Error(take(3)),
        output_value=take(8),
        output_valid=bool(take(1)),
    )


def encode_program(program: Sequence[Instruction]) -> torch.Tensor:
    validate_program(program)
    rows = []
    for address in range(256):
        instruction = program[address] if address < len(program) else Instruction(0)
        opcode = int(instruction.op)
        # Fixed token vocabulary: unrecognized opcode bytes embed as INVALID.
        opcode = opcode if opcode < OPCODE_COUNT else 0
        rows.append(
            bits(address, 8)
            + [int(i == opcode) for i in range(OPCODE_COUNT)]
            + bits(instruction.operand, 8)
        )
    return torch.tensor(rows, dtype=torch.float64).reshape(256, TOKEN_WIDTH)
