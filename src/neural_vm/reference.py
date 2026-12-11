"""Independent integer interpreter for the initial bounded stack machine.

This module is a correctness oracle. It is never called to produce a neural
model's next state.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

BYTE_MODULUS = 256
STACK_CAPACITY = 16
MEMORY_SIZE = 16
MAX_PROGRAM_LENGTH = 256


class Opcode(IntEnum):
    INVALID = 0
    PUSH = 1
    ADD = 2
    SUB = 3
    EQZ = 4
    DUP = 5
    DROP = 6
    LOAD = 7
    STORE = 8
    JMP = 9
    JZ = 10
    OUT = 11
    HALT = 12


class Error(IntEnum):
    OK = 0
    INVALID_OPCODE = 1
    STACK_UNDERFLOW = 2
    STACK_OVERFLOW = 3
    INVALID_ADDRESS = 4


def _bounded_integer(value: int, lower: int, upper: int, name: str) -> None:
    if not isinstance(value, int) or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in {lower}..{upper}")


@dataclass(frozen=True, slots=True)
class Instruction:
    op: int | Opcode
    operand: int = 0

    def __post_init__(self) -> None:
        _bounded_integer(self.op, 0, BYTE_MODULUS - 1, "opcode")
        _bounded_integer(self.operand, 0, BYTE_MODULUS - 1, "operand")


@dataclass(slots=True)
class State:
    pc: int = 0
    sp: int = 0
    stack: list[int] = field(default_factory=lambda: [0] * STACK_CAPACITY)
    memory: list[int] = field(default_factory=lambda: [0] * MEMORY_SIZE)
    halted: bool = False
    error: Error = Error.OK
    output_value: int = 0
    output_valid: bool = False

    def __post_init__(self) -> None:
        _bounded_integer(self.pc, 0, BYTE_MODULUS - 1, "program counter")
        _bounded_integer(self.sp, 0, STACK_CAPACITY, "stack pointer")
        _bounded_integer(self.output_value, 0, BYTE_MODULUS - 1, "output value")
        if len(self.stack) != STACK_CAPACITY or len(self.memory) != MEMORY_SIZE:
            raise ValueError("stack and memory must each contain exactly 16 slots")
        for value in self.stack:
            _bounded_integer(value, 0, BYTE_MODULUS - 1, "stack value")
        for value in self.memory:
            _bounded_integer(value, 0, BYTE_MODULUS - 1, "memory value")
        if not isinstance(self.halted, bool) or not isinstance(self.output_valid, bool):
            raise ValueError("halted and output_valid must be booleans")
        self.error = Error(self.error)
        # A caller's mutable lists must not become hidden shared machine state.
        self.stack = list(self.stack)
        self.memory = list(self.memory)

    def copy(self) -> State:
        return State(
            pc=self.pc,
            sp=self.sp,
            stack=self.stack,
            memory=self.memory,
            halted=self.halted,
            error=self.error,
            output_value=self.output_value,
            output_valid=self.output_valid,
        )


def validate_program(program: Sequence[Instruction]) -> None:
    if not 1 <= len(program) <= MAX_PROGRAM_LENGTH:
        raise ValueError("program must contain 1..256 instructions")
    if any(not isinstance(instruction, Instruction) for instruction in program):
        raise TypeError("program entries must be Instruction objects")


def _step(program: Sequence[Instruction], state: State) -> State:
    result = state.copy()
    result.output_value = 0
    result.output_valid = False
    if result.halted:
        return result

    def fault(error: Error) -> State:
        result.error = error
        result.halted = True
        return result

    if result.pc >= len(program):
        return fault(Error.INVALID_OPCODE)
    instruction = program[result.pc]
    try:
        opcode = Opcode(instruction.op)
    except ValueError:
        return fault(Error.INVALID_OPCODE)
    if opcode == Opcode.INVALID:
        return fault(Error.INVALID_OPCODE)

    required = {
        Opcode.ADD: 2,
        Opcode.SUB: 2,
        Opcode.EQZ: 1,
        Opcode.DUP: 1,
        Opcode.DROP: 1,
        Opcode.LOAD: 1,
        Opcode.STORE: 2,
        Opcode.JZ: 1,
        Opcode.OUT: 1,
    }.get(opcode, 0)
    if result.sp < required:
        return fault(Error.STACK_UNDERFLOW)
    if opcode in (Opcode.PUSH, Opcode.DUP) and result.sp == STACK_CAPACITY:
        return fault(Error.STACK_OVERFLOW)
    if opcode == Opcode.LOAD and result.stack[result.sp - 1] >= MEMORY_SIZE:
        return fault(Error.INVALID_ADDRESS)
    if opcode == Opcode.STORE and result.stack[result.sp - 2] >= MEMORY_SIZE:
        return fault(Error.INVALID_ADDRESS)

    def pop() -> int:
        result.sp -= 1
        value = result.stack[result.sp]
        result.stack[result.sp] = 0
        return value

    def push(value: int) -> None:
        result.stack[result.sp] = value
        result.sp += 1

    next_pc = (result.pc + 1) % BYTE_MODULUS
    if opcode == Opcode.PUSH:
        push(instruction.operand)
    elif opcode == Opcode.ADD:
        right, left = pop(), pop()
        push((left + right) % BYTE_MODULUS)
    elif opcode == Opcode.SUB:
        right, left = pop(), pop()
        push((left - right) % BYTE_MODULUS)
    elif opcode == Opcode.EQZ:
        push(int(pop() == 0))
    elif opcode == Opcode.DUP:
        push(result.stack[result.sp - 1])
    elif opcode == Opcode.DROP:
        pop()
    elif opcode == Opcode.LOAD:
        push(result.memory[pop()])
    elif opcode == Opcode.STORE:
        value, address = pop(), pop()
        result.memory[address] = value
    elif opcode == Opcode.JMP:
        next_pc = instruction.operand
    elif opcode == Opcode.JZ:
        if pop() == 0:
            next_pc = instruction.operand
    elif opcode == Opcode.OUT:
        result.output_value = pop()
        result.output_valid = True
    elif opcode == Opcode.HALT:
        result.halted = True
        return result

    result.pc = next_pc
    return result


def step(program: Sequence[Instruction], state: State) -> State:
    """Return one transition without changing program or input state.

    Faults preserve PC, SP, stack, and memory, set a terminal error, and clear the
    transient output event. HALT is absorbing except that output events clear.
    """
    validate_program(program)
    return _step(program, state)


@dataclass(slots=True)
class RunResult:
    trace: list[State]
    outputs: list[int]
    exhausted: bool

    @property
    def final_state(self) -> State:
        return self.trace[-1]


def run(
    program: Sequence[Instruction], initial: State | None = None, max_steps: int = 10_000
) -> RunResult:
    """Run up to a host-imposed step limit, keeping the initial state in the trace.

    Budget exhaustion is a runner result, not a guest fault. A halted state is
    not stepped again. Each executed OUT produces one entry in ``outputs``.
    """
    validate_program(program)
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    state = State() if initial is None else initial.copy()
    trace = [state]
    outputs = []
    for _ in range(max_steps):
        if state.halted:
            break
        state = _step(program, state)
        trace.append(state)
        if state.output_valid:
            outputs.append(state.output_value)
    return RunResult(trace=trace, outputs=outputs, exhausted=not state.halted)
