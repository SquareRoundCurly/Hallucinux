"""Exact i32 neural transitions, raw recurrence and source-free checkpoints."""

import random

import pytest
import torch

from neural_vm import circuit, wasm_neural, wasm_reference
from neural_vm.wasm_neural import (
    OPCODE_COUNT,
    compile_model,
    decode_state,
    encode_state,
    load_model,
    save_model,
)
from neural_vm.wasm_reference import step
from neural_vm.wasm_types import (
    LOCAL_CAPACITY,
    PROGRAM_CAPACITY,
    STACK_CAPACITY,
    WORD_MASK,
    Fault,
    Instruction,
    LoweredProgram,
    MachineState,
    Op,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def lowered(instructions):
    return LoweredProgram(tuple(instructions), 0, 1, LOCAL_CAPACITY, "main")


def compare(model, program, states, batch_size=8):
    with torch.inference_mode():
        for start in range(0, len(states), batch_size):
            selected = states[start : start + batch_size]
            actual = model(torch.cat([encode_state(state) for state in selected]))
            expected = torch.cat([encode_state(step(program, state)) for state in selected])
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.fixture(scope="module")
def opcode_model():
    program = tuple(Instruction(op, 3) for op in Op)
    return compile_model(lowered(program)), program


def test_all_operations_at_every_stack_depth(opcode_model):
    model, program = opcode_model
    states = []
    for op in Op:
        for depth in range(STACK_CAPACITY + 1):
            state = MachineState(
                pc=int(op),
                sp=depth,
                stack=[(index * 0xDEADBEEF) & WORD_MASK for index in range(STACK_CAPACITY)],
                locals=[(index * 0xFFFF1234) & WORD_MASK for index in range(LOCAL_CAPACITY)],
                output_value=255,
                output_valid=True,
            )
            states.append(state)
    compare(model, program, states)


def test_i32_arithmetic_boundaries_and_seeded_pairs(opcode_model):
    model, program = opcode_model
    rng = random.Random(427)
    boundary = [0, 1, 2, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, WORD_MASK]
    pairs = [(a, b) for a in boundary for b in boundary]
    pairs += [((1 << bit) - 1, 1) for bit in range(1, 33)]
    pairs += [(1 << bit, (1 << bit) - 1) for bit in range(32)]
    pairs += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(128)]
    states = [
        MachineState(pc=int(op), sp=2, stack=[a, b] + [0] * (STACK_CAPACITY - 2))
        for op in (Op.ADD, Op.SUB, Op.MUL, Op.EQ, Op.NE, Op.LT_U, Op.LT_S, Op.AND, Op.OR, Op.XOR)
        for a, b in pairs
    ]
    compare(model, program, states)


def test_every_fetch_address_with_full_width_constants():
    program = tuple(
        Instruction(Op.CONST, (address * 0x9E3779B9) & WORD_MASK)
        for address in range(PROGRAM_CAPACITY)
    )
    model = compile_model(lowered(program))
    compare(model, program, [MachineState(pc=address) for address in range(PROGRAM_CAPACITY)])


def test_local_bounds_padding_faults_halt_and_stdout():
    program = tuple(
        Instruction(op, immediate)
        for op in (Op.LOCAL_GET, Op.LOCAL_SET, Op.LOCAL_TEE)
        for immediate in (0, 31, 32, 1 << 31, WORD_MASK)
    ) + (Instruction(Op.OUT), Instruction(Op.HALT), Instruction(255))
    model = compile_model(lowered(program))
    states = []
    for pc in range(len(program) + 1):
        for depth in (0, 1, STACK_CAPACITY):
            states.append(
                MachineState(
                    pc=pc,
                    sp=depth,
                    stack=[0x1234ABFF] * STACK_CAPACITY,
                    locals=list(range(LOCAL_CAPACITY)),
                )
            )
            states.append(
                MachineState(
                    pc=pc,
                    sp=depth,
                    stack=[0x1234ABFF] * STACK_CAPACITY,
                    locals=list(range(LOCAL_CAPACITY)),
                    halted=True,
                    error=Fault.UNREACHABLE,
                    output_value=77,
                    output_valid=True,
                )
            )
    compare(model, program, states)


def test_loop_feeds_back_exact_raw_state():
    # Decrement local zero, output each countdown byte, and exit at zero.
    program = (
        Instruction(Op.LOCAL_GET, 0),
        Instruction(Op.EQZ),
        Instruction(Op.JZ, 4),
        Instruction(Op.HALT),
        Instruction(Op.LOCAL_GET, 0),
        Instruction(Op.CONST, 1),
        Instruction(Op.SUB),
        Instruction(Op.LOCAL_TEE, 0),
        Instruction(Op.OUT),
        Instruction(Op.JMP, 0),
    )
    model = compile_model(lowered(program))
    expected = MachineState(locals=[7] + [0] * (LOCAL_CAPACITY - 1))
    tensor = encode_state(expected)
    outputs = []
    with torch.inference_mode():
        for _ in range(100):
            tensor = model(tensor)
            expected = step(program, expected)
            torch.testing.assert_close(tensor, encode_state(expected), rtol=0, atol=0)
            if expected.output_valid:
                outputs.append(expected.output_value)
            if expected.halted:
                break
    assert expected.halted
    assert outputs == [6, 5, 4, 3, 2, 1, 0]


def test_checkpoint_load_does_not_invoke_compiler_or_oracle(tmp_path, monkeypatch):
    program = lowered(
        [
            Instruction(Op.LOCAL_GET, 0),
            Instruction(Op.CONST, 6),
            Instruction(Op.MUL),
            Instruction(Op.LOCAL_TEE, 0),
            Instruction(Op.OUT),
            Instruction(Op.HALT),
        ]
    )
    model = compile_model(program)
    checkpoint = tmp_path / "model.pt"
    save_model(model, checkpoint)
    del model, program

    def forbidden(*args, **kwargs):
        raise AssertionError("Loading and execution must not compile or interpret")

    monkeypatch.setattr(wasm_neural, "compile_model", forbidden)
    monkeypatch.setattr(wasm_neural, "build_transition", forbidden)
    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(circuit.CompiledCircuit, "__init__", forbidden)
    monkeypatch.setattr(wasm_reference, "step", forbidden)
    monkeypatch.setattr(wasm_reference, "run", forbidden)
    model = load_model(checkpoint)
    tensor = encode_state(MachineState(locals=[7] + [0] * (LOCAL_CAPACITY - 1)))
    outputs = []
    with torch.inference_mode():
        for _ in range(6):
            tensor = model(tensor)
            state = decode_state(tensor)
            if state.output_valid:
                outputs.append(state.output_value)
    assert outputs == [42]
    assert state.halted
    assert state.locals[0] == 42
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert all(parameter.dtype == torch.float64 for parameter in model.parameters())
    assert not list(model.named_buffers())
    assert model.statistics()["program_tokens"] == 0


def test_program_weight_changes_behavior(tmp_path):
    path = tmp_path / "model.pt"
    save_model(compile_model(lowered([Instruction(Op.CONST, 42)])), path)
    payload = torch.load(path, weights_only=True)
    payload["fetch"]["program_weight"][OPCODE_COUNT, 0] = 1
    torch.save(payload, path)
    with torch.inference_mode():
        state = decode_state(load_model(path)(encode_state(MachineState())))
    assert state.stack[0] == 43


@pytest.mark.parametrize("bad", ["format", "metadata", "dtype", "layers"])
def test_checkpoint_rejects_bad_contract(tmp_path, bad):
    path = tmp_path / "model.pt"
    save_model(compile_model(lowered([Instruction(Op.HALT)])), path)
    payload = torch.load(path, weights_only=True)
    if bad == "format":
        payload["format"] = "different-format"
    elif bad == "metadata":
        payload["metadata"]["result_count"] = 2
    elif bad == "dtype":
        payload["fetch"]["program_weight"] = payload["fetch"]["program_weight"].float()
    else:
        payload["transition"]["layers"] = []
    torch.save(payload, path)
    with pytest.raises(ValueError):
        load_model(path)
