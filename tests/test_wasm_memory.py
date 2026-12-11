"""Full-page memory is addressed and mutated by neural gates, not host indexing."""

import random

import pytest
import torch

from neural_vm import circuit, wasm_memory
from neural_vm.wasm_memory import NeuralMemory, decode_memory, encode_memory
from neural_vm.wasm_neural import FETCH_WIDTH, OPCODE_COUNT, encode_state
from neural_vm.wasm_types import MEMORY_BYTES, WORD_MASK, MachineState, Op

LOADS = {
    Op.LOAD: (4, False),
    Op.LOAD8_S: (1, True),
    Op.LOAD8_U: (1, False),
    Op.LOAD16_S: (2, True),
    Op.LOAD16_U: (2, False),
}
STORES = {Op.STORE: 4, Op.STORE8: 1, Op.STORE16: 2}


@pytest.fixture(scope="module")
def memory_model():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield NeuralMemory().eval()
    finally:
        torch.set_num_threads(previous_threads)


def instruction(opcode, offset=0):
    result = torch.zeros((1, FETCH_WIDTH), dtype=torch.float64)
    result[0, opcode] = 1
    result[0, OPCODE_COUNT:] = torch.tensor([(offset >> bit) & 1 for bit in range(32)])
    return result


def inputs(opcode, address, value=0, *, offset=0, depth=None, halted=False):
    stack = [address, value] if opcode in STORES else [address]
    state = MachineState(
        sp=len(stack) if depth is None else depth,
        stack=stack + [0] * (16 - len(stack)),
        halted=halted,
    )
    return encode_state(state), instruction(opcode, offset)


def word(bits):
    assert torch.all((bits == 0) | (bits == 1))
    return sum(int(value) << bit for bit, value in enumerate(bits[0].tolist()))


def expected_access(image, opcode, address, value=0, offset=0):
    width = STORES[opcode] if opcode in STORES else LOADS[opcode][0]
    effective = address + offset  # Deliberately no 32-bit wrapping in this oracle.
    if effective + width > MEMORY_BYTES:
        return 0, 1, bytes(image)
    expected = bytearray(image)
    if opcode in STORES:
        expected[effective : effective + width] = value.to_bytes(4, "little")[:width]
        return 0, 0, bytes(expected)
    value = int.from_bytes(
        expected[effective : effective + width], "little", signed=LOADS[opcode][1]
    )
    return value & WORD_MASK, 0, bytes(expected)


@pytest.mark.parametrize("opcode", [*LOADS, *STORES])
def test_widths_boundaries_offsets_and_no_partial_store(memory_model, opcode):
    image = bytes(range(256)) * 256
    tensor = encode_memory(image)
    width = STORES[opcode] if opcode in STORES else LOADS[opcode][0]
    cases = [
        (0, 0),
        (1, 0),
        (255, 0),
        (255, 1),
        (MEMORY_BYTES - width, 0),
        (MEMORY_BYTES - width + 1, 0),
        (MEMORY_BYTES - 1, 0),
        (MEMORY_BYTES, 0),
        (WORD_MASK, 1),
        (WORD_MASK, WORD_MASK),
        (0, WORD_MASK),
        (65530, 2),
    ]
    with torch.inference_mode():
        for address, offset in cases:
            loaded, fault, result = memory_model(
                *inputs(opcode, address, 0xDEADBEEF, offset=offset), tensor
            )
            expected_word, expected_fault, expected_image = expected_access(
                image, opcode, address, 0xDEADBEEF, offset
            )
            assert word(loaded) == expected_word
            assert fault.item() == expected_fault
            assert decode_memory(result) == expected_image
    assert decode_memory(tensor) == image


def test_signed_loads_and_little_endian_lane_aliasing(memory_model):
    image = bytearray(MEMORY_BYTES)
    image[0:8] = bytes.fromhex("80ff008001234567")
    memory = encode_memory(image)
    cases = [
        (Op.LOAD8_S, 0, 0xFFFFFF80),
        (Op.LOAD8_U, 0, 128),
        (Op.LOAD16_S, 2, 0xFFFF8000),
        (Op.LOAD16_U, 2, 32768),
        (Op.LOAD, 1, 0x018000FF),
    ]
    with torch.inference_mode():
        for opcode, address, answer in cases:
            loaded, fault, unchanged = memory_model(*inputs(opcode, address), memory)
            assert word(loaded) == answer
            assert fault.item() == 0
            assert torch.equal(unchanged, memory)
        # A narrow store overwrites only its lanes; a later wide load observes it.
        _, _, memory = memory_model(*inputs(Op.STORE16, 1, 0xABCD1234), memory)
        image[1:3] = bytes.fromhex("3412")
        loaded, fault, memory = memory_model(*inputs(Op.LOAD, 0), memory)
        assert word(loaded) == int.from_bytes(image[:4], "little")
        assert fault.item() == 0
        assert decode_memory(memory) == bytes(image)


def test_256_seeded_accesses_compare_every_byte_and_keep_raw_memory(memory_model):
    rng = random.Random(5005)
    expected_image = rng.randbytes(MEMORY_BYTES)
    memory = encode_memory(expected_image)
    with torch.inference_mode():
        for index in range(256):
            opcode = rng.choice([*LOADS, *STORES])
            address = rng.randrange(MEMORY_BYTES)
            offset = rng.randrange(8)
            if index % 7 == 0:
                address = WORD_MASK - rng.randrange(32)
                offset = rng.randrange(64)
            value = rng.getrandbits(32)
            expected_word, expected_fault, expected_image = expected_access(
                expected_image, opcode, address, value, offset
            )
            loaded, fault, memory = memory_model(
                *inputs(opcode, address, value, offset=offset), memory
            )
            assert word(loaded) == expected_word
            assert fault.item() == expected_fault
            assert decode_memory(memory) == expected_image


@pytest.mark.parametrize(
    "opcode,depth,halted",
    [
        (Op.LOAD, 0, False),
        (Op.STORE, 0, False),
        (Op.STORE, 1, False),
        (Op.STORE, 2, True),
        (Op.LOAD, 1, True),
        (Op.ADD, 2, False),
        (Op.MEMORY_GROW, 1, False),
    ],
)
def test_non_access_and_prior_faults_cannot_touch_memory(memory_model, opcode, depth, halted):
    memory = encode_memory(bytes(range(256)) * 256)
    with torch.inference_mode():
        loaded, fault, result = memory_model(
            *inputs(opcode, WORD_MASK, WORD_MASK, depth=depth, halted=halted), memory
        )
    assert word(loaded) == 0
    assert fault.item() == 0
    assert torch.equal(result, memory)


def test_restore_needs_no_circuit_construction_and_weights_control_addressing(
    memory_model, tmp_path, monkeypatch
):
    path = tmp_path / "memory.pt"
    torch.save(memory_model.tensor_payload(), path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Loading memory weights must not construct a circuit")

    monkeypatch.setattr(circuit.Circuit, "__init__", forbidden)
    monkeypatch.setattr(circuit.CompiledCircuit, "__init__", forbidden)
    monkeypatch.setattr(wasm_memory, "build_memory_control", forbidden)
    monkeypatch.setattr(wasm_memory, "build_load_extension", forbidden)
    payload = torch.load(path, weights_only=True)
    restored = NeuralMemory.from_payload(payload)
    image = bytes(range(256)) * 256
    memory = encode_memory(image)
    with torch.inference_mode():
        loaded, fault, unchanged = restored(*inputs(Op.LOAD8_U, 1), memory)
    assert word(loaded) == 1
    assert fault.item() == 0
    assert torch.equal(unchanged, memory)
    assert all(not parameter.requires_grad for parameter in restored.parameters())
    assert all(parameter.dtype == torch.float64 for parameter in restored.parameters())
    assert not list(restored.named_buffers())
    payload["decoder_bias"][1] = -100
    altered = NeuralMemory.from_payload(payload)
    with torch.inference_mode():
        loaded, _, _ = altered(*inputs(Op.LOAD8_U, 1), memory)
    assert word(loaded) == 0


def test_codec_rejects_truncated_images_and_nonbinary_state():
    with pytest.raises(ValueError):
        encode_memory(bytes(256))
    with pytest.raises(ValueError):
        decode_memory(torch.zeros((1, 256, 8), dtype=torch.float64))
    invalid = torch.zeros((1, MEMORY_BYTES, 8), dtype=torch.float64)
    invalid[0, 0, 0] = 0.5
    with pytest.raises(ValueError):
        decode_memory(invalid)


def test_checkpoint_rejects_invalid_shapes(memory_model):
    payload = memory_model.tensor_payload()
    payload["decoder_weight"] = torch.zeros((255, 8), dtype=torch.float64)
    with pytest.raises(ValueError, match="decoder shape"):
        NeuralMemory.from_payload(payload)
