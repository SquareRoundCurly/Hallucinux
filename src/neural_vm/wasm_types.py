"""Shared data contract for the bounded i32 backend; contains no execution logic."""

from dataclasses import dataclass, field
from enum import IntEnum

WORD_BITS = 32
WORD_MASK = (1 << WORD_BITS) - 1
STACK_CAPACITY = 16
LOCAL_CAPACITY = 32
PC_BITS = 10
PROGRAM_CAPACITY = 1 << PC_BITS
SP_BITS = 5
MEMORY_BYTES = 65536


class Op(IntEnum):
    INVALID = 0
    CONST = 1
    ADD = 2
    SUB = 3
    MUL = 4
    EQZ = 5
    EQ = 6
    NE = 7
    LT_U = 8
    LT_S = 9
    AND = 10
    OR = 11
    XOR = 12
    LOCAL_GET = 13
    LOCAL_SET = 14
    LOCAL_TEE = 15
    DROP = 16
    JMP = 17
    JZ = 18
    OUT = 19
    HALT = 20
    TRAP = 21
    LOAD = 22
    LOAD8_S = 23
    LOAD8_U = 24
    LOAD16_S = 25
    LOAD16_U = 26
    STORE = 27
    STORE8 = 28
    STORE16 = 29
    MEMORY_SIZE = 30
    MEMORY_GROW = 31


class Fault(IntEnum):
    OK = 0
    INVALID_OPCODE = 1
    STACK_UNDERFLOW = 2
    STACK_OVERFLOW = 3
    INVALID_LOCAL = 4
    UNREACHABLE = 5
    MEMORY_OUT_OF_BOUNDS = 6


@dataclass(frozen=True, slots=True)
class Instruction:
    op: int | Op
    immediate: int = 0

    def __post_init__(self):
        if type(self.op) is not int and not isinstance(self.op, Op):
            raise ValueError("opcode must be an integer")
        if not 0 <= self.op <= 255:
            raise ValueError("opcode must be in 0..255")
        if type(self.immediate) is not int or not 0 <= self.immediate <= WORD_MASK:
            raise ValueError("immediate must be an unsigned i32 bit pattern")


@dataclass(slots=True)
class MachineState:
    pc: int = 0
    sp: int = 0
    stack: list[int] = field(default_factory=lambda: [0] * STACK_CAPACITY)
    locals: list[int] = field(default_factory=lambda: [0] * LOCAL_CAPACITY)
    halted: bool = False
    error: Fault = Fault.OK
    output_value: int = 0
    output_valid: bool = False
    memory: bytes | None = None

    def __post_init__(self):
        if type(self.pc) is not int or not 0 <= self.pc < PROGRAM_CAPACITY:
            raise ValueError("invalid program counter")
        if type(self.sp) is not int or not 0 <= self.sp <= STACK_CAPACITY:
            raise ValueError("invalid stack pointer")
        if len(self.stack) != STACK_CAPACITY or len(self.locals) != LOCAL_CAPACITY:
            raise ValueError("incorrect stack or local capacity")
        if any(type(n) is not int or not 0 <= n <= WORD_MASK for n in self.stack + self.locals):
            raise ValueError("state words must be unsigned i32 bit patterns")
        if type(self.output_value) is not int or not 0 <= self.output_value <= 255:
            raise ValueError("stdout event must be a byte")
        if type(self.halted) is not bool or type(self.output_valid) is not bool:
            raise ValueError("state flags must be booleans")
        self.error = Fault(self.error)
        self.stack = list(self.stack)
        self.locals = list(self.locals)
        if self.memory is not None and (
            not isinstance(self.memory, bytes) or len(self.memory) != MEMORY_BYTES
        ):
            raise ValueError("memory must be exactly one immutable 65536-byte image")

    def copy(self):
        return MachineState(
            self.pc,
            self.sp,
            self.stack,
            self.locals,
            self.halted,
            self.error,
            self.output_value,
            self.output_valid,
            self.memory,
        )


@dataclass(frozen=True)
class LoweredProgram:
    instructions: tuple[Instruction, ...]
    parameter_count: int
    result_count: int
    local_count: int
    export_name: str
    memory_image: bytes | None = None

    def __post_init__(self):
        if not 1 <= len(self.instructions) <= PROGRAM_CAPACITY:
            raise ValueError("lowered program exceeds instruction capacity")
        if not 0 <= self.parameter_count <= self.local_count <= LOCAL_CAPACITY:
            raise ValueError("lowered program exceeds local capacity")
        if self.result_count not in (0, 1):
            raise ValueError("only zero or one i32 return value is supported")
        if self.memory_image is not None and (
            not isinstance(self.memory_image, bytes) or len(self.memory_image) != MEMORY_BYTES
        ):
            raise ValueError("initial memory must contain exactly 65536 bytes")


def initial_state(
    parameters: list[int] | tuple[int, ...],
    parameter_count: int,
    memory_image: bytes | None = None,
    memory_inputs=(),
) -> MachineState:
    if len(parameters) != parameter_count:
        raise ValueError(f"expected {parameter_count} parameters, got {len(parameters)}")
    if any(type(n) is not int or not -(1 << 31) <= n <= WORD_MASK for n in parameters):
        raise ValueError("parameters must be signed i32 values or unsigned i32 bit patterns")
    state = MachineState(
        locals=[n & WORD_MASK for n in parameters] + [0] * (LOCAL_CAPACITY - len(parameters)),
        memory=memory_image,
    )
    if memory_inputs:
        if state.memory is None:
            raise ValueError("runtime memory input requires a declared memory")
        memory = bytearray(state.memory)
        for offset, data in memory_inputs:
            if (
                type(offset) is not int
                or not isinstance(data, bytes)
                or not 0 <= offset <= offset + len(data) <= MEMORY_BYTES
            ):
                raise ValueError("runtime memory input exceeds the declared page")
            memory[offset : offset + len(data)] = data
        state.memory = bytes(memory)
    return state
