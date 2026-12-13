"""Exact packed-memory routing, byte preservation and component restoration."""

import random

import pytest
import torch

from neural_vm.kernel_packed_memory import PackedKernelMemory


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value, width):
    return torch.tensor([[(value >> bit) & 1 for bit in range(width)]], dtype=torch.float64)


def request(model, state, address, offset, value, width, write, active=1):
    return model(
        state,
        bits(address, 32),
        bits(offset, 32),
        bits(value, 64),
        torch.tensor([[int(i < width) for i in range(8)]], dtype=torch.float64),
        bits(write, 1),
        bits(active, 1),
    )


@pytest.mark.parametrize("width", [1, 2, 4, 8])
def test_every_alignment_and_byte_preservation_matches_integer_oracle(width):
    generator = random.Random(89021 + width)
    expected = bytearray(generator.randbytes(65536))
    model = PackedKernelMemory(1)
    state = model.encode(bytes(expected))
    addresses = [0, 1, 2, 3, 125, 126, 127, 128, 65536 - width, 65537 - width, 65536, 2**32 - 1]
    addresses += [generator.randrange(65536) for _ in range(30)]
    for index, address in enumerate(addresses):
        offset = 0 if index % 2 else generator.choice((0, 1, 2, 3, 2**32 - 1))
        value = generator.getrandbits(64)
        write = index % 2
        active = int(index % 7 != 0)
        read, fault, updated = request(model, state, address, offset, value, width, write, active)
        effective = address + offset
        bad = bool(active and effective + width > len(expected))
        assert fault.item() == bad
        expected_read = (
            expected[effective : effective + width] if active and not bad else bytes(width)
        )
        expected_word = int.from_bytes(expected_read, "little")
        assert torch.equal(read, bits(expected_word, 64))
        if active and not bad and write:
            expected[effective : effective + width] = (value & ((1 << (8 * width)) - 1)).to_bytes(
                width, "little"
            )
        assert model.decode(updated) == [bytes(expected)]
        assert model.decode(state) != [bytes(expected)] or torch.equal(state, updated)
        state = updated


def test_batched_routes_do_not_mix_words_and_inactive_faults_preserve_state():
    model = PackedKernelMemory(1)
    state = model.encode(bytes(range(256)) * 256).expand(4, -1, -1).clone()
    addresses = torch.cat([bits(value, 32) for value in (1, 2, 3, 65535)])
    values = torch.cat([bits(value, 64) for value in (0x123456789ABCDEF0, 2**64 - 1, 7, 9)])
    read, fault, changed = model(
        state,
        addresses,
        torch.zeros((4, 32), dtype=torch.float64),
        values,
        torch.ones((4, 8), dtype=torch.float64),
        torch.ones((4, 1), dtype=torch.float64),
        torch.tensor([[1], [1], [0], [1]], dtype=torch.float64),
    )
    assert fault[:, 0].tolist() == [0, 0, 0, 1]
    assert torch.equal(changed[2:], state[2:])
    assert torch.count_nonzero(read[2:]) == 0
    decoded = model.decode(changed)
    assert decoded[0][1:9] == bytes.fromhex("f0debc9a78563412")
    assert decoded[1][2:10] == bytes([255]) * 8


def test_growth_and_source_free_restore(tmp_path, monkeypatch):
    model = PackedKernelMemory(1, 3)
    state = model.encode(b"hello")
    previous, state = model.grow(state, bits(2, 32), bits(1, 1))
    assert torch.equal(previous, bits(1, 32))
    assert len(model.decode(state)[0]) == 3 * 65536
    _, fault, state = request(model, state, 2 * 65536 + 3, 0, 0xFFEEDDCCBBAA9988, 8, 1)
    assert fault.item() == 0
    path = tmp_path / "packed.pt"
    torch.save({"model": model.tensor_payload(), "state": state}, path)

    def forbidden(*args, **kwargs):
        raise AssertionError("memory reconstruction used a constructor")

    monkeypatch.setattr(PackedKernelMemory, "__init__", forbidden)
    payload = torch.load(path, weights_only=True)
    restored = PackedKernelMemory.from_payload(payload["model"])
    read, fault, unchanged = request(restored, payload["state"], 2 * 65536, 3, 0, 8, 0)
    assert torch.equal(read, bits(0xFFEEDDCCBBAA9988, 64))
    assert fault.item() == 0 and torch.equal(unchanged, state)
    failed, unchanged = restored.grow(state, bits(1, 32), bits(1, 1))
    assert torch.equal(failed, bits(2**32 - 1, 32)) and torch.equal(unchanged, state)
    fault, copied = restored.bulk(
        state, bits(65537, 32), bits(2 * 65536 + 3, 32), bits(8, 32), bits(1, 1), bits(1, 1)
    )
    assert fault.item() == 0
    assert restored.decode(copied)[0][65537:65545] == bytes.fromhex("8899aabbccddeeff")


def test_full_kernel_capacity_is_four_times_smaller_and_bounded():
    model = PackedKernelMemory(768)
    state = model.encode()
    assert model.layout.backing_bytes == 64 * 1024 * 1024
    assert model.layout.storage_bytes == 134250496
    last = 768 * 65536 - 8
    _, fault, changed = request(model, state, last, 0, 2**64 - 1, 8, 1)
    assert fault.item() == 0
    read, fault, unchanged = request(model, changed, last, 0, 0, 8, 0)
    assert torch.equal(read, bits(2**64 - 1, 64)) and fault.item() == 0
    assert torch.equal(changed, unchanged)
    _, fault, rejected = request(model, changed, last + 1, 0, 9, 8, 1)
    assert fault.item() == 1 and torch.equal(changed, rejected)


def test_noncanonical_cell_fails_explicitly():
    model = PackedKernelMemory(1)
    state = model.encode()
    state[0, 0, 0] = 0.5
    with pytest.raises(ValueError, match="noncanonical"):
        model.decode(state)


@pytest.mark.parametrize("copy", [0, 1])
def test_bulk_packed_alignment_overlap_faults_and_zero_length(copy):
    model = PackedKernelMemory(1)
    expected = bytearray(bytes(range(256)) * 256)
    state = model.encode(bytes(expected))
    cases = [(d, s, 9) for d in range(4) for s in range(4)]
    cases += [
        (3, 1, 19),
        (1, 3, 19),
        (127, 123, 32),
        (65531, 1, 5),
        (65532, 1, 5),
        (65536, 65536, 0),
        (65537, 0, 0),
        (1, 2**32 - 1, 8),
        (2**32 - 1, 0, 2),
    ]
    for destination, source, length in cases:
        fault, updated = model.bulk(
            state,
            bits(destination, 32),
            bits(source, 32),
            bits(length, 32),
            bits(copy, 1),
            bits(1, 1),
        )
        bad = destination + length > len(expected) or bool(copy and source + length > len(expected))
        assert fault.item() == bad
        if not bad:
            expected[destination : destination + length] = (
                bytes(expected[source : source + length])
                if copy
                else bytes([source & 255]) * length
            )
        assert model.decode(updated) == [bytes(expected)]
        state = updated
    fault, updated = model.bulk(
        state,
        bits(2**32 - 1, 32),
        bits(2**32 - 1, 32),
        bits(2**32 - 1, 32),
        bits(copy, 1),
        bits(0, 1),
    )
    assert fault.item() == 0 and torch.equal(updated, state)
