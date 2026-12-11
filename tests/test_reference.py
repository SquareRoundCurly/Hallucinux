"""Independent examples for the integer oracle's complete transition contract."""

import pytest

from neural_vm.programs import generated_program, long_loop_program, sum_program
from neural_vm.reference import Error, Instruction, Opcode, State, run, step


def state_with_stack(*values: int, **kwargs: object) -> State:
    return State(sp=len(values), stack=list(values) + [0] * (16 - len(values)), **kwargs)


@pytest.mark.parametrize(
    ("instruction", "before", "after"),
    [
        (Instruction(Opcode.PUSH, 255), State(), state_with_stack(255, pc=1)),
        (Instruction(Opcode.ADD), state_with_stack(255, 2), state_with_stack(1, pc=1)),
        (Instruction(Opcode.SUB), state_with_stack(1, 2), state_with_stack(255, pc=1)),
        (Instruction(Opcode.SUB), state_with_stack(20, 7), state_with_stack(13, pc=1)),
        (Instruction(Opcode.EQZ), state_with_stack(0), state_with_stack(1, pc=1)),
        (Instruction(Opcode.EQZ), state_with_stack(255), state_with_stack(0, pc=1)),
        (Instruction(Opcode.DUP), state_with_stack(42), state_with_stack(42, 42, pc=1)),
        (Instruction(Opcode.DROP), state_with_stack(42, 7), state_with_stack(42, pc=1)),
        (Instruction(Opcode.JMP, 123), state_with_stack(9), state_with_stack(9, pc=123)),
        (Instruction(Opcode.JZ, 123), state_with_stack(9, 0), state_with_stack(9, pc=123)),
        (Instruction(Opcode.JZ, 123), state_with_stack(9, 5), state_with_stack(9, pc=1)),
        (
            Instruction(Opcode.OUT),
            state_with_stack(5, 0),
            state_with_stack(5, pc=1, output_value=0, output_valid=True),
        ),
        (Instruction(Opcode.HALT), state_with_stack(42), state_with_stack(42, halted=True)),
    ],
)
def test_instruction_transitions(instruction: Instruction, before: State, after: State) -> None:
    assert step([instruction], before) == after


def test_store_and_load_address_value_order_and_repeated_writes() -> None:
    program = [
        Instruction(Opcode.PUSH, 3),
        Instruction(Opcode.PUSH, 40),
        Instruction(Opcode.STORE),
        Instruction(Opcode.PUSH, 3),
        Instruction(Opcode.PUSH, 91),
        Instruction(Opcode.STORE),
        Instruction(Opcode.PUSH, 3),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.OUT),
        Instruction(Opcode.HALT),
    ]
    result = run(program)
    assert result.outputs == [91]
    assert result.trace[3].memory == [0, 0, 0, 40] + [0] * 12
    assert result.final_state.memory == [0, 0, 0, 91] + [0] * 12
    assert result.final_state.sp == 0
    assert result.final_state.stack == [0] * 16
    assert result.final_state.error == Error.OK
    assert not result.exhausted


@pytest.mark.parametrize("address", [0, 15])
def test_load_boundary_addresses(address: int) -> None:
    memory = [0] * 16
    memory[address] = 87
    before = state_with_stack(address, memory=memory)
    after = step([Instruction(Opcode.LOAD)], before)
    assert after == state_with_stack(87, pc=1, memory=memory)


@pytest.mark.parametrize(
    ("instruction", "before", "error"),
    [
        (Instruction(Opcode.INVALID), State(), Error.INVALID_OPCODE),
        (Instruction(255), state_with_stack(1), Error.INVALID_OPCODE),
        (Instruction(Opcode.ADD), state_with_stack(1), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.SUB), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.EQZ), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.DUP), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.DROP), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.LOAD), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.STORE), state_with_stack(255), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.JZ), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.OUT), State(), Error.STACK_UNDERFLOW),
        (Instruction(Opcode.PUSH, 9), state_with_stack(*range(16)), Error.STACK_OVERFLOW),
        (Instruction(Opcode.DUP), state_with_stack(*range(16)), Error.STACK_OVERFLOW),
        (Instruction(Opcode.LOAD), state_with_stack(16), Error.INVALID_ADDRESS),
        (Instruction(Opcode.LOAD), state_with_stack(255), Error.INVALID_ADDRESS),
        (Instruction(Opcode.STORE), state_with_stack(16, 5), Error.INVALID_ADDRESS),
        (Instruction(Opcode.STORE), state_with_stack(255, 5), Error.INVALID_ADDRESS),
    ],
)
def test_faults_preserve_machine_data(
    instruction: Instruction, before: State, error: Error
) -> None:
    before.output_value = 22
    before.output_valid = True
    after = step([instruction], before)
    expected = before.copy()
    expected.halted = True
    expected.error = error
    expected.output_value = 0
    expected.output_valid = False
    assert after == expected


def test_falling_off_program_faults_without_advancing_pc() -> None:
    result = run([Instruction(Opcode.PUSH, 7)])
    assert result.final_state == state_with_stack(7, pc=1, halted=True, error=Error.INVALID_OPCODE)
    assert len(result.trace) == 3


def test_program_counter_wraps_at_255() -> None:
    program = [Instruction(Opcode.HALT)] * 255 + [Instruction(Opcode.PUSH, 9)]
    after = step(program, State(pc=255))
    assert after == state_with_stack(9, pc=0)


def test_halted_state_absorbs_instructions_and_clears_output_event() -> None:
    before = state_with_stack(
        7, pc=23, halted=True, error=Error.INVALID_ADDRESS, output_value=88, output_valid=True
    )
    after = step([Instruction(Opcode.PUSH, 9)], before)
    expected = before.copy()
    expected.output_value = 0
    expected.output_valid = False
    assert after == expected


def test_each_transition_owns_its_mutable_arrays() -> None:
    before = state_with_stack(5, 12)
    snapshot = before.copy()
    after = step([Instruction(Opcode.STORE)], before)
    assert before == snapshot
    after.memory[0] = 99
    after.stack[0] = 88
    assert before == snapshot


@pytest.mark.parametrize("n", [0, 1, 2, 10, 22, 23, 127, 254, 255])
def test_sum_program(n: int) -> None:
    result = run(sum_program(n))
    expected = sum(range(1, n + 1)) % 256
    assert result.outputs == [expected]
    assert result.final_state.memory[:2] == [expected, 0]
    assert result.final_state.error == Error.OK
    assert result.final_state.sp == 0
    assert not result.exhausted


def test_one_hundred_generated_programs_are_bounded_and_reproducible() -> None:
    programs = [generated_program(seed) for seed in range(100)]
    assert programs == [generated_program(seed) for seed in range(100)]
    assert len({tuple(program) for program in programs}) == 100
    for program in programs:
        result = run(program, max_steps=2_000)
        assert not result.exhausted
        assert result.final_state.error == Error.OK
        assert result.final_state.sp == 0
        assert result.final_state.stack == [0] * 16


def test_long_run_mutates_memory_and_stops_at_host_budget() -> None:
    result = run(long_loop_program(), max_steps=10_000)
    complete_loops, remainder = divmod(10_000, 7)
    writes = complete_loops + int(remainder >= 6)
    assert result.exhausted
    assert not result.final_state.halted
    assert result.final_state.error == Error.OK
    assert len(result.trace) == 10_001
    assert result.final_state.pc == remainder
    assert result.final_state.memory[0] == writes % 256


def test_zero_budget_and_initial_halt() -> None:
    program = [Instruction(Opcode.JMP, 0)]
    result = run(program, max_steps=0)
    assert result.trace == [State()]
    assert result.exhausted
    halted = run(program, initial=State(halted=True), max_steps=100)
    assert halted.trace == [State(halted=True)]
    assert not halted.exhausted


@pytest.mark.parametrize("program", [[], [Instruction(Opcode.HALT)] * 257])
def test_program_size_is_bounded(program: list[Instruction]) -> None:
    with pytest.raises(ValueError):
        step(program, State())


@pytest.mark.parametrize("operand", [-1, 256, 1.5])
def test_instruction_operands_are_bytes(operand: int) -> None:
    with pytest.raises(ValueError):
        Instruction(Opcode.PUSH, operand)
