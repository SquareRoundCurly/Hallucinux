"""Differential checks of neural instruction execution and recurrent state.

The conventional interpreter supplies expected states only. Its values are never
fed into the neural model between recurrent execution steps.
"""

import random
from io import BytesIO

import pytest
import torch

from neural_vm.encoding import decode_state, encode_program, encode_state
from neural_vm.neural_cpu import STATE_WIDTH, NeuralCPU
from neural_vm.programs import long_loop_program, sum_program
from neural_vm.reference import Error, Instruction, Opcode, State, step


@pytest.fixture(scope="module")
def model():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield NeuralCPU().eval()
    finally:
        torch.set_num_threads(previous_threads)


def assert_transitions(
    model: NeuralCPU, program: list[Instruction], states: list[State]
) -> torch.Tensor:
    inputs = torch.cat([encode_state(state) for state in states])
    tokens = encode_program(program)
    input_snapshot = inputs.clone()
    token_snapshot = tokens.clone()
    expected = torch.cat([encode_state(step(program, state)) for state in states])
    with torch.inference_mode():
        actual = model(inputs, tokens)
    assert actual.shape == (len(states), STATE_WIDTH)
    assert bool(torch.all((actual == 0) | (actual == 1)))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(inputs, input_snapshot)
    assert torch.equal(tokens, token_snapshot)
    return actual


@pytest.mark.parametrize("opcode", [*Opcode, 13, 255])
def test_each_opcode_at_every_stack_depth(model: NeuralCPU, opcode: int) -> None:
    program = [Instruction(opcode, 173)] * 256
    states = []
    for depth in range(17):
        for left, right in [(0, 0), (255, 1), (1, 255), (15, 16), (16, 15), (128, 127)]:
            stack = [(index * 19 + 3) % 256 for index in range(16)]
            if depth:
                stack[depth - 1] = right
            if depth >= 2:
                stack[depth - 2] = left
            states.append(
                State(
                    pc=(depth * 17 + left) % 256,
                    sp=depth,
                    stack=stack,
                    memory=[(index * 37 + 11) % 256 for index in range(16)],
                    output_value=219,
                    output_valid=True,
                )
            )
    assert_transitions(model, program, states)


def test_attention_fetches_every_address_and_operand(model: NeuralCPU) -> None:
    # One unchanged model selects 256 distinct runtime operands using only PC bits.
    program = [Instruction(Opcode.PUSH, address) for address in range(256)]
    states = [State(pc=address) for address in range(256)]
    result = assert_transitions(model, program, states)
    for address in (0, 1, 127, 128, 254, 255):
        state = decode_state(result[address : address + 1])
        assert state.stack[0] == address
        assert state.pc == (address + 1) % 256
    # Exercise selection of opcode fields as well as operand fields.
    mixed = [Instruction(address % 14, address ^ 0xA5) for address in range(256)]
    assert_transitions(
        model,
        mixed,
        [State(pc=address, sp=3, stack=[2, 0, 9] + [0] * 13) for address in range(256)],
    )


def test_padding_is_invalid_and_fault_preserves_nonzero_state(model: NeuralCPU) -> None:
    states = [
        State(
            pc=address,
            sp=7,
            stack=list(range(16)),
            memory=list(range(255, 239, -1)),
            output_value=71,
            output_valid=True,
        )
        for address in range(256)
    ]
    actual = assert_transitions(model, [Instruction(Opcode.HALT)], states)
    assert decode_state(actual[0:1]).error == Error.OK
    for address in (1, 127, 255):
        after = decode_state(actual[address : address + 1])
        assert after.halted and after.error == Error.INVALID_OPCODE
        assert after.pc == address and after.sp == states[address].sp
        assert after.stack == states[address].stack
        assert after.memory == states[address].memory
        assert not after.output_valid and after.output_value == 0


@pytest.mark.parametrize("opcode", [Opcode.LOAD, Opcode.STORE])
def test_memory_addresses_and_byte_boundaries(model: NeuralCPU, opcode: Opcode) -> None:
    states = []
    for address in [*range(16), 16, 127, 128, 255]:
        for value in (0, 1, 127, 128, 255):
            stack = [31] * 16
            if opcode == Opcode.LOAD:
                stack[5] = address
                depth = 6
            else:
                stack[4:6] = [address, value]
                depth = 6
            memory = [value] * 16
            states.append(State(sp=depth, stack=stack, memory=memory))
    assert_transitions(model, [Instruction(opcode)], states)


def test_halted_states_absorb_every_opcode_and_reset_output(model: NeuralCPU) -> None:
    program = [Instruction(opcode, 99) for opcode in range(13)]
    states = [
        State(
            pc=opcode,
            sp=16,
            stack=[255] * 16,
            memory=list(range(16)),
            halted=True,
            error=error,
            output_value=255,
            output_valid=True,
        )
        for opcode in range(13)
        for error in Error
    ]
    actual = assert_transitions(model, program, states)
    for index in range(len(states)):
        after = decode_state(actual[index : index + 1])
        assert after.output_value == 0 and not after.output_valid


def test_seeded_diverse_states_match_reference(model: NeuralCPU) -> None:
    rng = random.Random(20261211)
    program = [Instruction(rng.choice([*range(14), 255]), rng.randrange(256)) for _ in range(256)]
    states = []
    for _ in range(512):
        halted = rng.randrange(10) == 0
        states.append(
            State(
                pc=rng.randrange(256),
                sp=rng.randrange(17),
                stack=[rng.randrange(256) for _ in range(16)],
                memory=[rng.randrange(256) for _ in range(16)],
                halted=halted,
                error=rng.choice(list(Error)) if halted else Error.OK,
                output_value=rng.randrange(256),
                output_valid=bool(rng.randrange(2)),
            )
        )
    assert_transitions(model, program, states)


@pytest.mark.parametrize("n", [0, 2, 23])
def test_sum_program_reuses_raw_neural_state(model: NeuralCPU, n: int) -> None:
    program = sum_program(n)
    tokens = encode_program(program)
    reference = State()
    state = encode_state(reference)
    outputs = []
    with torch.inference_mode():
        for _ in range(1_000):
            state = model(state, tokens)
            reference = step(program, reference)
            torch.testing.assert_close(state, encode_state(reference), rtol=0, atol=0)
            decoded = decode_state(state)
            if decoded.output_valid:
                outputs.append(decoded.output_value)
            if decoded.halted:
                break
        else:
            pytest.fail("The bounded sum example did not halt")
    assert outputs == [sum(range(1, n + 1)) % 256]
    assert decoded.error == Error.OK
    assert decoded.memory[:2] == [outputs[0], 0]


def test_long_loop_reads_latest_recurrent_memory_write(model: NeuralCPU) -> None:
    program = long_loop_program()
    tokens = encode_program(program)
    reference = State(memory=[254] + [0] * 15)
    state = encode_state(reference)
    with torch.inference_mode():
        for _ in range(7 * 4):
            state = model(state, tokens)
            reference = step(program, reference)
            torch.testing.assert_close(state, encode_state(reference), rtol=0, atol=0)
    assert decode_state(state).memory[0] == 2
    assert not reference.halted


def test_weights_serialize_and_remain_fixed(model: NeuralCPU) -> None:
    stream = BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    restored = NeuralCPU().eval()
    restored.load_state_dict(torch.load(stream, weights_only=True))
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    assert all(parameter.dtype == torch.float64 for parameter in restored.parameters())
    stats = restored.statistics()
    assert stats["trainable_coefficients"] == 0
    assert stats["logical_dense_coefficients"] > stats["stored_coefficients"] > 0
    assert_transitions(
        restored,
        [Instruction(Opcode.SUB)],
        [State(sp=2, stack=[1, 255] + [0] * 14)],
    )


def test_constructor_preserves_default_dtype_and_rng() -> None:
    dtype = torch.get_default_dtype()
    rng_state = torch.get_rng_state()
    NeuralCPU()
    assert torch.get_default_dtype() == dtype
    assert torch.equal(torch.get_rng_state(), rng_state)


def test_instruction_execution_depends_on_projection_weights() -> None:
    model = NeuralCPU().eval()
    state = encode_state(State())
    program = encode_program([Instruction(Opcode.PUSH, 93)])
    with torch.inference_mode():
        original = model(state, program)
        # Erase only the immediate-value projection. Input bytes are unchanged.
        model.fetch.value[13:, :] = 0
        changed = model(state, program)
    assert decode_state(original).stack[0] == 93
    assert decode_state(changed).stack[0] == 0
    assert not torch.equal(original, changed)
