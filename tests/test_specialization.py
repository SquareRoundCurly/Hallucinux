"""Program weights replace runtime bytecode without changing CPU semantics."""

import pytest
import torch

from neural_vm import circuit, encoding, neural_cpu, reference, specialization
from neural_vm.encoding import decode_state, encode_program, encode_state
from neural_vm.neural_cpu import OPCODE_COUNT, PC, NeuralCPU
from neural_vm.reference import Instruction, Opcode, State, step
from neural_vm.specialization import compile_program, load_specialized, save_specialized


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("padded", [False, True])
def test_folded_attention_matches_every_address_and_reference(padded):
    program = (
        [Instruction(Opcode.PUSH, 173), Instruction(255, 91)]
        if padded
        else [Instruction(address % 14, address ^ 0xA5) for address in range(256)]
    )
    specialized = compile_program(program)
    universal = NeuralCPU().eval()
    states = [
        State(pc=address, sp=3, stack=[2, 0, 9] + [0] * 13, memory=list(range(16)))
        for address in range(256)
    ]
    inputs = torch.cat([encode_state(state) for state in states])
    tokens = encode_program(program)
    expected = torch.cat([encode_state(step(program, state)) for state in states])
    with torch.inference_mode():
        folded_scores = torch.nn.functional.linear(
            inputs[:, PC], specialized.fetch.address_weight, specialized.fetch.address_bias
        )
        query = torch.nn.functional.linear(inputs, universal.fetch.query, universal.fetch.bias)
        keys = torch.nn.functional.linear(tokens, universal.fetch.key, universal.fetch.bias)
        torch.testing.assert_close(
            folded_scores, query @ keys.T * universal.fetch.scale, rtol=0, atol=0
        )
        # Value-matrix memory layouts can change rounding in vanishing softmax
        # tails. The transition's snap gates must still give exact state bits.
        torch.testing.assert_close(
            specialized.fetch(inputs), universal.fetch(inputs, tokens), rtol=4e-16, atol=0
        )
        actual = specialized(inputs)
        torch.testing.assert_close(actual, universal(inputs, tokens), rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def increment_program():
    return [
        Instruction(Opcode.PUSH, 0),
        Instruction(Opcode.LOAD),
        Instruction(Opcode.PUSH, 1),
        Instruction(Opcode.ADD),
        Instruction(Opcode.OUT),
        Instruction(Opcode.HALT),
    ]


def test_one_program_accepts_all_byte_inputs_and_keeps_raw_recurrence():
    program = increment_program()
    model = compile_program(program)
    expected = [State(memory=[n] + [0] * 15) for n in range(256)]
    tensor = torch.cat([encode_state(state) for state in expected])
    with torch.inference_mode():
        for index in range(len(program)):
            tensor = model(tensor)
            expected = [step(program, state) for state in expected]
            torch.testing.assert_close(
                tensor, torch.cat([encode_state(state) for state in expected]), rtol=0, atol=0
            )
            if index == 4:
                assert [decode_state(tensor[n : n + 1]).output_value for n in range(256)] == [
                    (n + 1) % 256 for n in range(256)
                ]
    assert all(state.halted for state in expected)


def test_checkpoint_runs_without_source_bytecode_or_either_compiler(tmp_path, monkeypatch):
    path = tmp_path / "increment.pt"
    program = increment_program()
    save_specialized(compile_program(program), path)
    del program

    def forbidden(*args, **kwargs):
        raise AssertionError("Loading and inference must not compile or interpret instructions")

    monkeypatch.setattr(specialization, "compile_program", forbidden)
    monkeypatch.setattr(specialization, "build_transition", forbidden)
    monkeypatch.setattr(neural_cpu, "build_transition", forbidden)
    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(circuit.CompiledCircuit, "__init__", forbidden)
    monkeypatch.setattr(reference, "step", forbidden)
    monkeypatch.setattr(reference, "_step", forbidden)
    monkeypatch.setattr(reference, "run", forbidden)
    monkeypatch.setattr(encoding, "encode_program", forbidden)
    restored = load_specialized(path)
    tensor = encode_state(State(memory=[41] + [0] * 15))
    outputs = []
    with torch.inference_mode():
        for _ in range(6):
            tensor = restored(tensor)
            decoded = decode_state(tensor)
            if decoded.output_valid:
                outputs.append(decoded.output_value)
    assert outputs == [42]
    assert decoded.halted
    assert restored.statistics()["program_tokens"] == 0
    assert restored.statistics()["trainable_coefficients"] == 0
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    assert all(parameter.dtype == torch.float64 for parameter in restored.parameters())
    assert list(restored.named_buffers()) == []


def test_saved_program_projection_weights_cause_program_behavior(tmp_path):
    path = tmp_path / "program.pt"
    save_specialized(compile_program([Instruction(Opcode.PUSH, 93)]), path)
    state = encode_state(State())
    with torch.inference_mode():
        original = load_specialized(path)(state)
    checkpoint = torch.load(path, weights_only=True)
    # Change just the low immediate bit at address zero, within the saved weights.
    checkpoint["fetch"]["program_weight"][OPCODE_COUNT, 0] = 0
    torch.save(checkpoint, path)
    with torch.inference_mode():
        changed = load_specialized(path)(state)
    assert decode_state(original).stack[0] == 93
    assert decode_state(changed).stack[0] == 92
    assert not torch.equal(original, changed)


def test_compiler_preserves_dtype_rng_and_source():
    program = increment_program()
    snapshot = list(program)
    dtype = torch.get_default_dtype()
    rng = torch.get_rng_state()
    model = compile_program(program)
    assert program == snapshot
    assert torch.get_default_dtype() == dtype
    assert torch.equal(torch.get_rng_state(), rng)
    assert list(model.named_buffers()) == []


@pytest.mark.parametrize("bad", ["format", "input_width", "dtype", "layers"])
def test_checkpoint_rejects_incompatible_architecture(tmp_path, bad):
    path = tmp_path / "program.pt"
    save_specialized(compile_program([Instruction(Opcode.HALT)]), path)
    checkpoint = torch.load(path, weights_only=True)
    if bad == "format":
        checkpoint["format"] = "unknown-version"
    elif bad == "input_width":
        checkpoint["transition"]["input_width"] = 1
    elif bad == "dtype":
        checkpoint["fetch"]["program_weight"] = checkpoint["fetch"]["program_weight"].float()
    else:
        checkpoint["transition"]["layers"] = []
    torch.save(checkpoint, path)
    with pytest.raises(ValueError):
        load_specialized(path)
