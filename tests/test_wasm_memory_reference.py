"""Independent integer memory semantics, including effects before a trap."""

import pytest

from neural_vm.wasm_reference import run, step
from neural_vm.wasm_types import (
    MEMORY_BYTES,
    STACK_CAPACITY,
    WORD_MASK,
    Fault,
    Instruction,
    MachineState,
    Op,
)


def state(*stack, data=b"", offset=0, **kwargs):
    memory = bytearray(MEMORY_BYTES)
    memory[offset : offset + len(data)] = data
    return MachineState(
        sp=len(stack),
        stack=list(stack) + [0] * (STACK_CAPACITY - len(stack)),
        memory=bytes(memory),
        **kwargs,
    )


@pytest.mark.parametrize(
    "opcode,width,signed",
    [
        (Op.LOAD, 4, False),
        (Op.LOAD8_S, 1, True),
        (Op.LOAD8_U, 1, False),
        (Op.LOAD16_S, 2, True),
        (Op.LOAD16_U, 2, False),
    ],
)
@pytest.mark.parametrize("address", [0, 1, 257, 65532])
def test_loads_are_little_endian_and_extend_to_i32(opcode, width, signed, address):
    data = b"\x81\xf2\x63\xe4"
    original = state(address, data=data, offset=address)
    result = step([Instruction(opcode)], original)
    assert result.stack[0] == int.from_bytes(data[:width], "little", signed=signed) & WORD_MASK
    assert result.sp == 1
    assert result.memory == original.memory
    assert result.pc == 1
    assert result.error == Fault.OK


@pytest.mark.parametrize("opcode,width", [(Op.STORE, 4), (Op.STORE8, 1), (Op.STORE16, 2)])
@pytest.mark.parametrize("address", [0, 1, 257, 65532])
def test_stores_truncate_and_leave_all_other_bytes_unchanged(opcode, width, address):
    original = state(address, 0x89ABCDEF, data=b"\xa5" * MEMORY_BYTES)
    result = step([Instruction(opcode)], original)
    expected = bytearray(original.memory)
    expected[address : address + width] = b"\xef\xcd\xab\x89"[:width]
    assert result.memory == bytes(expected)
    assert original.memory == b"\xa5" * MEMORY_BYTES
    assert result.sp == 0
    assert result.stack == [0] * STACK_CAPACITY


@pytest.mark.parametrize(
    "opcode,width",
    [
        (Op.LOAD, 4),
        (Op.LOAD8_S, 1),
        (Op.LOAD8_U, 1),
        (Op.LOAD16_S, 2),
        (Op.LOAD16_U, 2),
        (Op.STORE, 4),
        (Op.STORE8, 1),
        (Op.STORE16, 2),
    ],
)
def test_last_valid_access_and_first_invalid_access(opcode, width):
    storing = opcode in (Op.STORE, Op.STORE8, Op.STORE16)
    valid = state(*([MEMORY_BYTES - width, 0xFFFFFFFF] if storing else [MEMORY_BYTES - width]))
    assert step([Instruction(opcode)], valid).error == Fault.OK
    invalid = state(
        *([MEMORY_BYTES - width + 1, 0xFFFFFFFF] if storing else [MEMORY_BYTES - width + 1]),
        output_value=77,
        output_valid=True,
    )
    result = step([Instruction(opcode)], invalid)
    assert result.error == Fault.MEMORY_OUT_OF_BOUNDS
    assert result.halted
    assert result.pc == invalid.pc
    assert result.sp == invalid.sp
    assert result.stack == invalid.stack
    assert result.memory == invalid.memory
    assert result.output_value == 0
    assert not result.output_valid


@pytest.mark.parametrize(
    "address,offset", [(1, WORD_MASK), (WORD_MASK, 1), (WORD_MASK, WORD_MASK), (65535, 1)]
)
def test_effective_address_does_not_wrap(address, offset):
    original = state(address, 0x12345678, data=b"\x7f" * MEMORY_BYTES)
    result = step([Instruction(Op.STORE, offset)], original)
    assert result.error == Fault.MEMORY_OUT_OF_BOUNDS
    assert result.memory == original.memory
    assert result.stack == original.stack


def test_offset_is_added_before_access():
    result = step([Instruction(Op.LOAD, 5)], state(2, data=b"\x12\x34\x56\x78", offset=7))
    assert result.stack[0] == 0x78563412


@pytest.mark.parametrize("growth", [0, 1, 65535, WORD_MASK])
def test_fixed_memory_size_and_growth(growth):
    original = state(growth, data=b"retained")
    result = step([Instruction(Op.MEMORY_GROW)], original)
    assert result.sp == 1
    assert result.stack[0] == (1 if growth == 0 else WORD_MASK)
    assert result.memory == original.memory
    result = step([Instruction(Op.MEMORY_SIZE)], state())
    assert result.stack[0] == 1


@pytest.mark.parametrize(
    "opcode,operands",
    [
        (Op.LOAD, [0]),
        (Op.STORE, [0, 1]),
        (Op.MEMORY_SIZE, []),
        (Op.MEMORY_GROW, [0]),
    ],
)
def test_memory_instruction_requires_an_instance(opcode, operands):
    original = MachineState(
        sp=len(operands), stack=operands + [0] * (STACK_CAPACITY - len(operands))
    )
    result = step([Instruction(opcode)], original)
    assert result.error == Fault.MEMORY_OUT_OF_BOUNDS
    assert result.stack == original.stack


def test_stack_faults_precede_memory_faults():
    assert step([Instruction(Op.STORE)], state(WORD_MASK)).error == Fault.STACK_UNDERFLOW
    assert (
        step([Instruction(Op.MEMORY_SIZE)], state(*([0] * STACK_CAPACITY))).error
        == Fault.STACK_OVERFLOW
    )


def test_previous_store_and_stdout_survive_later_trapped_store():
    program = [
        Instruction(Op.CONST, 7),
        Instruction(Op.CONST, 0x12345678),
        Instruction(Op.STORE),
        Instruction(Op.CONST, 65),
        Instruction(Op.OUT),
        Instruction(Op.CONST, 65535),
        Instruction(Op.CONST, WORD_MASK),
        Instruction(Op.STORE),
    ]
    result = run(program, state())
    assert result.stdout == b"A"
    assert result.final_state.error == Fault.MEMORY_OUT_OF_BOUNDS
    assert result.final_state.memory[7:11] == b"\x78\x56\x34\x12"
    assert result.final_state.memory[65535] == 0


def test_overlapping_stores_change_only_the_written_lanes():
    first = step([Instruction(Op.STORE)], state(3, 0x12345678))
    second_input = MachineState(sp=2, stack=[4, 0xABCDEF] + [0] * 14, memory=first.memory)
    second = step([Instruction(Op.STORE16)], second_input)
    assert second.memory[3:7] == b"\x78\xef\xcd\x12"
