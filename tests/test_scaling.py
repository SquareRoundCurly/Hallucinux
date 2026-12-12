"""Compact selectors preserve exact bytes without host-side address routing."""

import random

import pytest
import torch

from neural_vm.scaling import (
    AttentionProgramFetch,
    BinaryCodec,
    BitPlaneMemory,
    FactorizedAddress,
    FactorizedProgramFetch,
    PackedByteMemory,
    bits,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _image(model, memory):
    if isinstance(model, PackedByteMemory):
        return memory.flatten().to(torch.uint8).numpy().tobytes()
    return (
        (memory @ torch.tensor([2**i for i in range(8)], dtype=torch.float64))
        .to(torch.uint8)
        .numpy()
        .tobytes()
    )


def test_byte_codec_exhaustively_exact_and_frozen():
    model = BinaryCodec(8)
    values = torch.arange(256, dtype=torch.float64)
    expected = ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).to(torch.float64)
    assert torch.equal(model.unpack(values), expected)
    assert torch.equal(model.pack(expected), values)
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_33_bit_address_codec_does_not_wrap_unsigned_boundary():
    values = [0, 1, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, (1 << 32) + 2]
    model = BinaryCodec(33)
    packed = torch.tensor(values, dtype=torch.float64)
    expected = torch.cat([bits(value, 33) for value in values])
    assert torch.equal(model.unpack(packed), expected)
    assert torch.equal(model.pack(expected), packed)


@pytest.mark.parametrize("capacity", [4, 16, 256, 1024])
def test_factorized_decoders_select_every_position(capacity):
    model = FactorizedAddress(capacity)
    high, low = model(torch.cat([bits(index, model.bits) for index in range(capacity)]))
    combined = torch.relu(high.unsqueeze(-1) + low.unsqueeze(-2) - 1).flatten(start_dim=1)
    assert torch.equal(combined, torch.eye(capacity, dtype=torch.float64))


@pytest.mark.parametrize("kind", [PackedByteMemory, BitPlaneMemory])
def test_memory_sequence_matches_independent_full_image(kind):
    rng = random.Random(7007)
    capacity = 1024
    reference = bytearray(rng.randbytes(capacity))
    model = kind(capacity).eval()
    memory = model.encode(bytes(reference))
    cases = [
        (address, width, True, 0x80FF00AA)
        for address in (0, 1, 255, 256, 1023)
        for width in (1, 2, 4)
    ]
    cases += [(address, 4, True, 0xDEADBEEF) for address in (1020, 1021, 0xFFFFFFFF)]
    cases += [
        (rng.randrange(1027), rng.choice((1, 2, 4)), bool(index % 2), rng.getrandbits(32))
        for index in range(128)
    ]
    with torch.inference_mode():
        for address, width, write, value in cases:
            old_tensor = memory
            old_image = _image(model, old_tensor)
            lane_mask = torch.tensor([[int(i < width) for i in range(4)]], dtype=torch.float64)
            actual_read, fault, memory = model(
                memory,
                bits(address, 32),
                bits(value, 32),
                lane_mask,
                torch.tensor([[int(write)]], dtype=torch.float64),
            )
            failed = address + width > capacity
            assert fault.tolist() == [[float(failed)]]
            read = (
                bytes(4)
                if failed
                else bytes(reference[address : address + width]) + bytes(4 - width)
            )
            expected_read = torch.cat([bits(byte, 8) for byte in read]).unsqueeze(0)
            assert torch.equal(actual_read, expected_read)
            if write and not failed:
                reference[address : address + width] = value.to_bytes(4, "little")[:width]
            if kind is PackedByteMemory:
                expected_memory = torch.tensor(list(reference), dtype=torch.float64).reshape(
                    memory.shape
                )
            else:
                expected_memory = torch.cat([bits(byte, 8) for byte in reference]).unsqueeze(0)
            assert torch.equal(memory, expected_memory)
            assert _image(model, memory) == bytes(reference)
            assert _image(model, old_tensor) == old_image
    assert not any(parameter.requires_grad for parameter in model.parameters())


def test_packed_memory_batch_isolation_and_last_byte():
    model = PackedByteMemory(256)
    state = torch.cat([model.encode(bytes(256)), model.encode(bytes([17]) * 256)])
    addresses = torch.cat([bits(255, 32), bits(0, 32)])
    values = torch.cat([bits(42, 32), bits(99, 32)])
    masks = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.float64)
    _, fault, result = model(
        state, addresses, values, masks, torch.ones((2, 1), dtype=torch.float64)
    )
    assert fault.tolist() == [[0], [0]]
    assert result[0].flatten().tolist() == [0] * 255 + [42]
    assert result[1].flatten().tolist() == [99, 0, 0, 0] + [17] * 252


@pytest.mark.parametrize("capacity", [4, 256, 1024])
def test_program_fetch_all_positions_exact_and_matches_attention(capacity):
    generator = torch.Generator().manual_seed(7007)
    program = torch.randint(0, 2, (capacity, 64), generator=generator).to(torch.float64)
    packed, attention = FactorizedProgramFetch(program), AttentionProgramFetch(program)
    addresses = torch.cat([bits(index, capacity.bit_length() - 1) for index in range(capacity)])
    assert torch.equal(packed(addresses), program)
    assert torch.allclose(attention(addresses), program, rtol=0, atol=1e-20)
    assert not any(parameter.requires_grad for parameter in packed.parameters())
    assert packed.program.numel() == program.numel() // 8


def test_program_is_encoded_in_frozen_weights_not_aliased_input(tmp_path):
    program = torch.zeros((16, 64), dtype=torch.float64)
    program[7] = 1
    model = FactorizedProgramFetch(program)
    program.zero_()
    assert model(bits(7, 4)).tolist() == [[1] * 64]
    path = tmp_path / "packed-fetch.pt"
    torch.save(model.state_dict(), path)
    restored = FactorizedProgramFetch(torch.zeros((16, 64), dtype=torch.float64))
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(restored(bits(7, 4)), model(bits(7, 4)))


@pytest.mark.parametrize("capacity", [0, 3, 5, True, 1 << 25])
def test_invalid_capacities_rejected(capacity):
    with pytest.raises(ValueError):
        PackedByteMemory(capacity)


def test_invalid_program_and_memory_inputs_rejected():
    with pytest.raises(ValueError):
        FactorizedProgramFetch(torch.full((16, 64), 0.5, dtype=torch.float64))
    with pytest.raises(ValueError):
        FactorizedProgramFetch(torch.zeros((16, 31), dtype=torch.float64))
    with pytest.raises(ValueError):
        PackedByteMemory(256).encode(bytes(255))
