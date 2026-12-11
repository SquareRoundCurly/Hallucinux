"""Independent integer oracle for the bounded i32 backend.

This module is used by tests and verification only. The neural runner never asks
it to compute arithmetic, choose a branch, or provide the next machine state.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from neural_vm.wasm_types import (
    LOCAL_CAPACITY,
    PROGRAM_CAPACITY,
    STACK_CAPACITY,
    WORD_MASK,
    Fault,
    Instruction,
    MachineState,
    Op,
)


def validate_program(program: Sequence[Instruction]) -> None:
    if not 1 <= len(program) <= PROGRAM_CAPACITY:
        raise ValueError(f"program must contain 1..{PROGRAM_CAPACITY} instructions")
    if any(not isinstance(instruction, Instruction) for instruction in program):
        raise TypeError("program entries must be Instruction objects")


def _signed(value: int) -> int:
    return value - (1 << 32) if value & (1 << 31) else value


def _step(program: Sequence[Instruction], state: MachineState) -> MachineState:
    result = state.copy()
    result.output_value = 0
    result.output_valid = False
    if result.halted:
        return result

    def fault(error: Fault) -> MachineState:
        result.error = error
        result.halted = True
        return result

    if result.pc >= len(program):
        return fault(Fault.INVALID_OPCODE)
    instruction = program[result.pc]
    try:
        opcode = Op(instruction.op)
    except ValueError:
        return fault(Fault.INVALID_OPCODE)
    if opcode == Op.INVALID:
        return fault(Fault.INVALID_OPCODE)

    binary = {Op.ADD, Op.SUB, Op.MUL, Op.EQ, Op.NE, Op.LT_U, Op.LT_S, Op.AND, Op.OR, Op.XOR}
    unary = {Op.EQZ, Op.LOCAL_SET, Op.LOCAL_TEE, Op.DROP, Op.JZ, Op.OUT}
    required = 2 if opcode in binary else 1 if opcode in unary else 0
    if result.sp < required:
        return fault(Fault.STACK_UNDERFLOW)
    if opcode in (Op.CONST, Op.LOCAL_GET) and result.sp == STACK_CAPACITY:
        return fault(Fault.STACK_OVERFLOW)
    if opcode in (Op.LOCAL_GET, Op.LOCAL_SET, Op.LOCAL_TEE):
        if instruction.immediate >= LOCAL_CAPACITY:
            return fault(Fault.INVALID_LOCAL)
    if opcode == Op.TRAP:
        return fault(Fault.UNREACHABLE)

    def pop() -> int:
        result.sp -= 1
        value = result.stack[result.sp]
        result.stack[result.sp] = 0
        return value

    def push(value: int) -> None:
        result.stack[result.sp] = value
        result.sp += 1

    next_pc = (result.pc + 1) % PROGRAM_CAPACITY
    if opcode == Op.CONST:
        push(instruction.immediate)
    elif opcode in binary:
        right, left = pop(), pop()
        if opcode == Op.ADD:
            value = (left + right) & WORD_MASK
        elif opcode == Op.SUB:
            value = (left - right) & WORD_MASK
        elif opcode == Op.MUL:
            value = left * right & WORD_MASK
        elif opcode == Op.EQ:
            value = int(left == right)
        elif opcode == Op.NE:
            value = int(left != right)
        elif opcode == Op.LT_U:
            value = int(left < right)
        elif opcode == Op.LT_S:
            value = int(_signed(left) < _signed(right))
        elif opcode == Op.AND:
            value = left & right
        elif opcode == Op.OR:
            value = left | right
        else:
            value = left ^ right
        push(value)
    elif opcode == Op.EQZ:
        push(int(pop() == 0))
    elif opcode == Op.LOCAL_GET:
        push(result.locals[instruction.immediate])
    elif opcode == Op.LOCAL_SET:
        result.locals[instruction.immediate] = pop()
    elif opcode == Op.LOCAL_TEE:
        result.locals[instruction.immediate] = result.stack[result.sp - 1]
    elif opcode == Op.DROP:
        pop()
    elif opcode == Op.JMP:
        next_pc = instruction.immediate % PROGRAM_CAPACITY
    elif opcode == Op.JZ:
        if pop() == 0:
            next_pc = instruction.immediate % PROGRAM_CAPACITY
    elif opcode == Op.OUT:
        result.output_value = pop() & 255
        result.output_valid = True
    elif opcode == Op.HALT:
        result.halted = True
        return result
    result.pc = next_pc
    return result


def step(program: Sequence[Instruction], state: MachineState) -> MachineState:
    """Return a new integer state; faults preserve persistent state except flags."""
    validate_program(program)
    return _step(program, state)


@dataclass(slots=True)
class RunResult:
    trace: list[MachineState]
    stdout: bytes
    exhausted: bool

    @property
    def final_state(self) -> MachineState:
        return self.trace[-1]


def run(
    program: Sequence[Instruction], initial: MachineState | None = None, max_steps: int = 10_000
) -> RunResult:
    """Run the oracle with a trace and a host budget, preserving guest trap semantics."""
    validate_program(program)
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    state = MachineState() if initial is None else initial.copy()
    trace = [state]
    stdout = bytearray()
    for _ in range(max_steps):
        if state.halted:
            break
        state = _step(program, state)
        trace.append(state)
        if state.output_valid:
            stdout.append(state.output_value)
    return RunResult(trace, bytes(stdout), not state.halted)
