"""Independent checks of the documented i32 backend integer contract."""

import pytest

from neural_vm.wasm_reference import run, step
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


def operands(*values):
    return MachineState(sp=len(values), stack=list(values) + [0] * (STACK_CAPACITY - len(values)))


@pytest.mark.parametrize(
    "opcode,left,right,expected",
    [
        (Op.ADD, WORD_MASK, 1, 0),
        (Op.ADD, 0x7FFFFFFF, 1, 0x80000000),
        (Op.SUB, 0, 1, WORD_MASK),
        (Op.SUB, 0x80000000, 1, 0x7FFFFFFF),
        (Op.MUL, WORD_MASK, WORD_MASK, 1),
        (Op.MUL, 65536, 65536, 0),
        (Op.MUL, 6, 7, 42),
        (Op.EQ, WORD_MASK, WORD_MASK, 1),
        (Op.EQ, 0, WORD_MASK, 0),
        (Op.NE, 1, 2, 1),
        (Op.NE, 2, 2, 0),
        (Op.LT_U, 0x80000000, 0, 0),
        (Op.LT_U, 0, WORD_MASK, 1),
        (Op.LT_S, 0x80000000, 0, 1),
        (Op.LT_S, WORD_MASK, 0, 1),
        (Op.LT_S, 0x7FFFFFFF, 0x80000000, 0),
        (Op.AND, 0xAAAAAAAA, 0x55555555, 0),
        (Op.OR, 0xAAAAAAAA, 0x55555555, WORD_MASK),
        (Op.XOR, 0xAAAAAAAA, WORD_MASK, 0x55555555),
    ],
)
def test_arithmetic(opcode, left, right, expected):
    initial = operands(left, right)
    snapshot = initial.copy()
    result = step([Instruction(opcode)], initial)
    assert result.stack == [expected] + [0] * (STACK_CAPACITY - 1)
    assert result.sp == 1
    assert result.pc == 1
    assert initial == snapshot


@pytest.mark.parametrize("value,expected", [(0, 1), (WORD_MASK, 0)])
def test_eqz(value, expected):
    result = step([Instruction(Op.EQZ)], operands(value))
    assert result.stack[0] == expected
    assert result.sp == 1


def test_locals_read_write_and_tee():
    program = [
        Instruction(Op.CONST, WORD_MASK),
        Instruction(Op.LOCAL_TEE, LOCAL_CAPACITY - 1),
        Instruction(Op.DROP),
        Instruction(Op.LOCAL_GET, LOCAL_CAPACITY - 1),
        Instruction(Op.LOCAL_SET, 0),
        Instruction(Op.HALT),
    ]
    result = run(program)
    assert result.final_state.locals[0] == WORD_MASK
    assert result.final_state.locals[-1] == WORD_MASK
    assert result.trace[2].stack[0] == WORD_MASK
    assert result.final_state.sp == 0
    assert result.final_state.stack == [0] * STACK_CAPACITY


def test_stdout_is_low_byte_and_event_clears():
    result = run([Instruction(Op.CONST, 0x1234ABFF), Instruction(Op.OUT), Instruction(Op.HALT)])
    assert result.stdout == b"\xff"
    assert result.trace[2].output_valid
    assert not result.final_state.output_valid
    assert result.final_state.output_value == 0


@pytest.mark.parametrize("condition,target", [(0, 9), (3, 1)])
def test_conditional_branch_pops(condition, target):
    result = step([Instruction(Op.JZ, 9)], operands(condition))
    assert result.pc == target
    assert result.sp == 0
    assert result.stack == [0] * STACK_CAPACITY


def test_program_counter_wrap_and_jump_width():
    program = [Instruction(Op.CONST, 1)] * PROGRAM_CAPACITY
    state = MachineState(pc=PROGRAM_CAPACITY - 1)
    assert step(program, state).pc == 0
    assert step([Instruction(Op.JMP, WORD_MASK)], MachineState()).pc == PROGRAM_CAPACITY - 1


@pytest.mark.parametrize(
    "instruction,state,error",
    [
        (Instruction(255), MachineState(), Fault.INVALID_OPCODE),
        (Instruction(Op.INVALID), MachineState(), Fault.INVALID_OPCODE),
        (Instruction(Op.ADD), operands(1), Fault.STACK_UNDERFLOW),
        (Instruction(Op.LOCAL_SET, WORD_MASK), MachineState(), Fault.STACK_UNDERFLOW),
        (Instruction(Op.LOCAL_TEE, WORD_MASK), MachineState(), Fault.STACK_UNDERFLOW),
        (
            Instruction(Op.LOCAL_GET, WORD_MASK),
            operands(*range(STACK_CAPACITY)),
            Fault.STACK_OVERFLOW,
        ),
        (Instruction(Op.CONST, 1), operands(*range(STACK_CAPACITY)), Fault.STACK_OVERFLOW),
        (Instruction(Op.LOCAL_GET, LOCAL_CAPACITY), MachineState(), Fault.INVALID_LOCAL),
        (Instruction(Op.LOCAL_SET, LOCAL_CAPACITY), operands(1), Fault.INVALID_LOCAL),
        (Instruction(Op.LOCAL_TEE, LOCAL_CAPACITY), operands(1), Fault.INVALID_LOCAL),
        (Instruction(Op.TRAP), operands(123), Fault.UNREACHABLE),
    ],
)
def test_fault_priority_preserves_persistent_state(instruction, state, error):
    state.output_valid = True
    state.output_value = 91
    result = step([instruction], state)
    assert result.halted
    assert result.error == error
    assert (result.pc, result.sp, result.stack, result.locals) == (
        state.pc,
        state.sp,
        state.stack,
        state.locals,
    )
    assert not result.output_valid
    assert result.output_value == 0


def test_missing_program_slot_and_absorbing_halt():
    state = MachineState(pc=1)
    result = step([Instruction(Op.HALT)], state)
    assert result.error == Fault.INVALID_OPCODE
    state = operands(123)
    state.halted = True
    state.error = Fault.UNREACHABLE
    state.output_valid = True
    state.output_value = 8
    result = step([Instruction(Op.ADD)], state)
    assert result.error == Fault.UNREACHABLE
    assert result.stack == state.stack
    assert not result.output_valid


def test_host_limit_is_not_a_guest_fault():
    result = run([Instruction(Op.JMP, 0)], max_steps=17)
    assert result.exhausted
    assert len(result.trace) == 18
    assert not result.final_state.halted
    assert result.final_state.error == Fault.OK
