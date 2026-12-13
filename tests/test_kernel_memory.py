"""Full-page memory, memarg overflow, atomic faults, growth and frozen restore."""

import random
from io import BytesIO

import pytest
import torch
import wasmtime

from neural_vm import kernel_memory
from neural_vm.kernel_memory import PAGE_BYTES, KernelMemory


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def bits(value, width):
    return torch.tensor([[(value >> bit) & 1 for bit in range(width)]], dtype=torch.float64)


def scalar(value):
    return torch.tensor([[value]], dtype=torch.float64)


def request(model, memory, base, offset=0, width=8, value=0, write=0, active=1):
    return model(
        memory,
        bits(base, 32),
        bits(offset, 32),
        bits(value, 64),
        torch.tensor([[int(lane < width) for lane in range(8)]], dtype=torch.float64),
        scalar(write),
        scalar(active),
    )


def native_memory():
    functions = []
    for width in (1, 2, 4, 8):
        load = f"load{width * 8}_u" if width < 8 else "load"
        store = f"store{width * 8}" if width < 8 else "store"
        for offset in (0, 1, 7, PAGE_BYTES, (1 << 32) - 1):
            name = f"{width}_{offset}"
            functions.append(
                f'(func (export "load_{name}") (param i32) (result i64) '
                f"local.get 0 i64.{load} offset={offset})"
            )
            functions.append(
                f'(func (export "store_{name}") (param i32 i64) '
                f"local.get 0 local.get 1 i64.{store} offset={offset})"
            )
    functions.extend(
        (
            '(func (export "size") (result i32) memory.size)',
            '(func (export "grow") (param i32) (result i32) local.get 0 memory.grow)',
        )
    )
    store = wasmtime.Store()
    module = wasmtime.Module(
        store.engine,
        bytes(
            wasmtime.wat2wasm('(module (memory (export "memory") 3 5) ' + " ".join(functions) + ")")
        ),
    )
    exports = wasmtime.Instance(store, module, []).exports(store)
    return store, exports


def test_loads_stores_offsets_and_atomic_faults_match_python_and_wasmtime():
    model = KernelMemory(3, 5)
    source = bytes(index % 251 for index in range(3 * PAGE_BYTES))
    memory = model.encode(source)
    reference = bytearray(source)
    store, exports = native_memory()
    exports["memory"].write(store, source)
    limit = len(source)
    rng = random.Random(8008)
    rows = [
        (base, offset, width, rng.getrandbits(64), write)
        for width in (1, 2, 4, 8)
        for offset in (0, 1, 7, PAGE_BYTES, (1 << 32) - 1)
        for base in (0, 1, PAGE_BYTES - 1, limit - width, limit - width + 1, (1 << 32) - 1)
        for write in (0, 1)
    ]
    rows += [
        (
            rng.randrange(limit + 10),
            0,
            rng.choice((1, 2, 4, 8)),
            rng.getrandbits(64),
            rng.randrange(2),
        )
        for _ in range(32)
    ]
    with torch.inference_mode():
        for index, (base, offset, width, value, write) in enumerate(rows):
            read, fault, proposed = request(model, memory, base, offset, width, value, write)
            address = base + offset
            bad = address + width > len(reference)
            assert torch.equal(fault, scalar(int(bad)))
            if bad:
                assert torch.count_nonzero(read) == 0
                assert torch.equal(proposed, memory)
                arguments = [base, value] if write else [base]
                with pytest.raises(wasmtime.Trap) as trapped:
                    exports[f"{'store' if write else 'load'}_{width}_{offset}"](store, *arguments)
                assert trapped.value.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS
            else:
                expected_read = int.from_bytes(reference[address : address + width], "little")
                assert torch.equal(read, bits(expected_read, 64))
                if write:
                    reference[address : address + width] = value.to_bytes(8, "little")[:width]
                    exports[f"store_{width}_{offset}"](store, base, value)
                else:
                    actual = exports[f"load_{width}_{offset}"](store, base)
                    assert actual & ((1 << 64) - 1) == expected_read
                    assert torch.equal(proposed, memory)
            memory = proposed
            if index % 20 == 0:
                assert model.decode(memory) == [bytes(reference)]
                assert bytes(exports["memory"].read(store)) == bytes(reference)
    assert model.decode(memory) == [bytes(reference)]
    assert all(not parameter.requires_grad for parameter in model.parameters())


@pytest.mark.parametrize("base,offset", ((0, 0), (0xFFFFFFFF, 1), (0xFFFFFFFF, 0xFFFFFFFF)))
def test_inactive_and_empty_requests_cannot_fault_or_mutate(base, offset):
    model = KernelMemory(1)
    memory = model.encode(b"unchanged")
    for width, active in ((8, 0), (0, 1), (0, 0)):
        read, fault, proposed = request(
            model, memory, base, offset, width, (1 << 64) - 1, 1, active
        )
        assert torch.count_nonzero(read) == 0
        assert torch.count_nonzero(fault) == 0
        assert torch.equal(memory, proposed)


def test_non_power_of_two_declared_bounds_do_not_expose_padding():
    model = KernelMemory(3)
    assert model.layout.backing_bytes == 4 * PAGE_BYTES
    memory = model.encode()
    read, fault, proposed = request(
        model, memory, 3 * PAGE_BYTES - 3, width=4, value=0x12345678, write=1
    )
    assert torch.equal(fault, scalar(1))
    assert torch.count_nonzero(read) == 0
    assert torch.equal(proposed, memory)
    for address in (3 * PAGE_BYTES, 4 * PAGE_BYTES - 1, 4 * PAGE_BYTES):
        read, fault, proposed = request(model, memory, address, width=1)
        assert torch.equal(fault, scalar(1))
        assert torch.count_nonzero(read) == 0
        assert torch.equal(proposed, memory)


def test_size_and_growth_match_wasmtime_and_preserve_zero_new_pages():
    model = KernelMemory(3, 5)
    memory = model.encode(b"persistent bytes")
    store, exports = native_memory()
    exports["memory"].write(store, b"persistent bytes")
    with torch.inference_mode():
        for delta in (0, 1, 0xFFFFFFFF, 2, 1, 0, 1):
            previous = memory
            expected = exports["grow"](store, delta)
            result, memory = model.grow(memory, bits(delta, 32), scalar(1))
            assert torch.equal(result, bits(expected, 32))
            assert torch.equal(model.size(memory), bits(exports["size"](store), 32))
            assert model.decode(memory) == [bytes(exports["memory"].read(store))]
            if expected == -1 or delta == 0:
                assert torch.equal(memory, previous)
        result, proposed = model.grow(memory, bits(0xFFFFFFFF, 32), scalar(0))
        assert torch.equal(result, bits(0, 32))
        assert torch.equal(proposed, memory)
        _, fault, memory = request(
            model, memory, 5 * PAGE_BYTES - 8, value=0xFEDCBA9876543210, write=1
        )
        assert torch.equal(fault, scalar(0))
        read, fault, _ = request(model, memory, 5 * PAGE_BYTES - 8)
        assert torch.equal(read, bits(0xFEDCBA9876543210, 64))


def test_zero_initial_memory_can_grow_and_fixed_zero_memory_cannot():
    for maximum in (0, 2):
        model = KernelMemory(0, maximum)
        memory = model.encode()
        assert model.decode(memory) == [b""]
        assert torch.equal(model.size(memory), bits(0, 32))
        read, fault, proposed = request(model, memory, 0, width=1)
        assert torch.equal(fault, scalar(1))
        assert torch.count_nonzero(read) == 0
        assert torch.equal(proposed, memory)
        result, grown = model.grow(memory, bits(1, 32), scalar(1))
        assert torch.equal(result, bits(0 if maximum else -1, 32))
        assert model.decode(grown) == [bytes(PAGE_BYTES) if maximum else b""]


def test_batched_requests_do_not_mix_state_or_faults():
    model = KernelMemory(1)
    memory = torch.cat((model.encode(b"abc"), model.encode(b"xyz")), dim=0)
    read, fault, updated = model(
        memory,
        torch.cat((bits(1, 32), bits(PAGE_BYTES - 1, 32))),
        torch.zeros((2, 32), dtype=torch.float64),
        torch.cat((bits(ord("!"), 64), bits(0xFFFF, 64))),
        torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.float64),
        torch.ones((2, 1), dtype=torch.float64),
        torch.ones((2, 1), dtype=torch.float64),
    )
    assert torch.equal(read, torch.cat((bits(ord("b"), 64), bits(0, 64))))
    assert torch.equal(fault, torch.tensor([[0], [1]], dtype=torch.float64))
    assert model.decode(updated)[0][:3] == b"a!c"
    assert torch.equal(updated[1], memory[1])


def test_checkpoint_restores_selectors_and_growth_without_constructors(monkeypatch):
    model = KernelMemory(1, 3)
    memory = model.encode(b"snapshot")
    _, memory = model.grow(memory, bits(1, 32), scalar(1))
    stream = BytesIO()
    torch.save({"model": model.tensor_payload(), "state": memory}, stream)
    stream.seek(0)
    saved = torch.load(stream, weights_only=True)

    def forbidden(*args, **kwargs):
        raise AssertionError("restore or runtime called a memory weight builder")

    monkeypatch.setattr(kernel_memory._Codec, "__init__", forbidden)
    monkeypatch.setattr(kernel_memory._AddressDecoder, "__init__", forbidden)
    monkeypatch.setattr(KernelMemory, "__init__", forbidden)
    restored = KernelMemory.from_payload(saved["model"])
    assert torch.equal(restored.size(saved["state"]), bits(2, 32))
    read, fault, updated = request(
        restored, saved["state"], 0, width=8, value=0xFEDCBA9876543210, write=1
    )
    assert torch.equal(read, bits(int.from_bytes(b"snapshot", "little"), 64))
    assert torch.equal(fault, scalar(0))
    assert restored.decode(updated)[0][:8] == bytes.fromhex("1032547698badcfe")
    result, grown = restored.grow(updated, bits(1, 32), scalar(1))
    assert torch.equal(result, bits(2, 32))
    assert torch.equal(restored.size(grown), bits(3, 32))
    fault, filled = restored.bulk(
        grown, bits(0, 32), bits(ord("!"), 32), bits(4, 32), scalar(0), scalar(1)
    )
    assert torch.equal(fault, scalar(0))
    assert restored.decode(filled)[0][:4] == b"!!!!"


def native_bulk():
    store = wasmtime.Store()
    module = wasmtime.Module(
        store.engine,
        bytes(
            wasmtime.wat2wasm(
                '(module (memory (export "memory") 1) '
                '(func (export "fill") (param i32 i32 i32) '
                "local.get 0 local.get 1 local.get 2 memory.fill) "
                '(func (export "copy") (param i32 i32 i32) '
                "local.get 0 local.get 1 local.get 2 memory.copy))"
            )
        ),
    )
    return store, wasmtime.Instance(store, module, []).exports(store)


def test_bulk_fill_and_overlapping_copy_match_python_and_wasmtime():
    model = KernelMemory(1)
    source = bytes(index % 251 for index in range(PAGE_BYTES))
    memory = model.encode(source)
    reference = bytearray(source)
    store, exports = native_bulk()
    exports["memory"].write(store, source)
    rows = [
        (0, 0x1234ABCD, 7, 0),
        (PAGE_BYTES - 8, 0xFFFFFFFF, 8, 0),
        (100, 103, 200, 1),
        (103, 100, 200, 1),
        (PAGE_BYTES - 8, 0, 8, 1),
        (0, PAGE_BYTES - 8, 8, 1),
        (100, 100, 1000, 1),
        (0, 0, 0, 1),
        (PAGE_BYTES, PAGE_BYTES, 0, 1),
        (PAGE_BYTES, 0xFFFFFFFF, 0, 0),
        (PAGE_BYTES + 1, 0, 0, 0),
        (PAGE_BYTES, PAGE_BYTES + 1, 0, 1),
        (PAGE_BYTES - 3, 0, 4, 0),
        (PAGE_BYTES - 3, 0, 4, 1),
        (0, PAGE_BYTES - 3, 4, 1),
        (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 1),
        (0xFFFFFFFF, 0, 1, 0),
        (0, 0, 0xFFFFFFFF, 0),
    ]
    rng = random.Random(8028)
    for _ in range(24):
        length = rng.randrange(8193)
        copy = rng.randrange(2)
        rows.append(
            (
                rng.randrange(PAGE_BYTES - length + 1),
                rng.randrange(PAGE_BYTES - length + 1) if copy else rng.getrandbits(32),
                length,
                copy,
            )
        )
    with torch.inference_mode():
        for destination, source_or_value, length, copy in rows:
            fault, proposed = model.bulk(
                memory,
                bits(destination, 32),
                bits(source_or_value, 32),
                bits(length, 32),
                scalar(copy),
                scalar(1),
            )
            bad = destination + length > PAGE_BYTES or (
                copy and source_or_value + length > PAGE_BYTES
            )
            assert torch.equal(fault, scalar(int(bad)))
            if bad:
                assert torch.equal(proposed, memory)
                with pytest.raises(wasmtime.Trap) as trapped:
                    exports["copy" if copy else "fill"](store, destination, source_or_value, length)
                assert trapped.value.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS
            else:
                if copy:
                    replacement = bytes(reference[source_or_value : source_or_value + length])
                else:
                    replacement = bytes([source_or_value & 255]) * length
                reference[destination : destination + length] = replacement
                exports["copy" if copy else "fill"](store, destination, source_or_value, length)
                assert model.decode(proposed) == [bytes(reference)]
                assert bytes(exports["memory"].read(store)) == bytes(reference)
            memory = proposed


def test_bulk_inactive_batched_and_non_power_of_two_bounds():
    model = KernelMemory(3)
    memories = [model.encode(b"abcdef"), model.encode(b"uvwxyz"), model.encode(b"ignored")]
    memory = torch.cat(memories)
    fault, updated = model.bulk(
        memory,
        torch.cat((bits(1, 32), bits(3 * PAGE_BYTES - 2, 32), bits(0xFFFFFFFF, 32))),
        torch.cat((bits(0, 32), bits(ord("!"), 32), bits(0xFFFFFFFF, 32))),
        torch.cat((bits(5, 32), bits(3, 32), bits(0xFFFFFFFF, 32))),
        torch.tensor([[1], [0], [1]], dtype=torch.float64),
        torch.tensor([[1], [1], [0]], dtype=torch.float64),
    )
    assert torch.equal(fault, torch.tensor([[0], [1], [0]], dtype=torch.float64))
    assert model.decode(updated)[0][:6] == b"aabcde"
    assert torch.equal(updated[1:], memory[1:])


def test_bulk_can_copy_across_factorized_row_and_padding_wrap_boundaries():
    model = KernelMemory(3)
    memory = model.encode(bytes(index % 251 for index in range(3 * PAGE_BYTES)))
    destinations = [model.layout.columns - 3, 0, 3 * PAGE_BYTES - 9]
    sources = [2 * model.layout.columns - 4, 3 * PAGE_BYTES - 9, 0]
    for destination, source in zip(destinations, sources, strict=True):
        before = model.decode(memory)[0]
        fault, updated = model.bulk(
            memory, bits(destination, 32), bits(source, 32), bits(9, 32), scalar(1), scalar(1)
        )
        expected = bytearray(before)
        expected[destination : destination + 9] = before[source : source + 9]
        assert torch.equal(fault, scalar(0))
        assert model.decode(updated) == [bytes(expected)]
        memory = updated


@pytest.mark.parametrize("pages,backing", ((175, 32 * 1024 * 1024), (768, 64 * 1024 * 1024)))
def test_kernel_scale_allocations_keep_exact_declared_last_byte(pages, backing):
    model = KernelMemory(pages, backing_bytes=backing)
    assert model.layout.storage_bytes == (model.layout.rows + 1) * model.layout.columns * 8
    memory = model.encode()
    assert memory.numel() * memory.element_size() == model.layout.storage_bytes
    assert torch.equal(model.size(memory), bits(pages, 32))
    value = 0xFEDCBA9876543210
    limit = pages * PAGE_BYTES
    with torch.inference_mode():
        read, fault, memory = request(model, memory, limit - 8, value=value, write=1)
        assert torch.equal(read, bits(0, 64))
        assert torch.equal(fault, scalar(0))
        read, fault, proposed = request(model, memory, limit - 8)
        assert torch.equal(read, bits(value, 64))
        assert torch.equal(fault, scalar(0))
        assert torch.equal(proposed, memory)
        del proposed
        read, fault, proposed = request(model, memory, limit - 7, value=0, write=1)
        assert torch.equal(fault, scalar(1))
        assert torch.equal(read, bits(0, 64))
        assert torch.equal(proposed, memory)


@pytest.mark.parametrize(
    "initial,maximum,backing",
    (
        (-1, 1, None),
        (2, 1, None),
        (1, 1025, None),
        (True, 1, None),
        (1, 1, 123),
        (2, 2, PAGE_BYTES),
    ),
)
def test_invalid_memory_configuration_is_rejected(initial, maximum, backing):
    with pytest.raises(ValueError):
        KernelMemory(initial, maximum, backing)


def test_initial_image_and_restore_metadata_are_validated():
    model = KernelMemory(0)
    with pytest.raises(ValueError, match="initial image"):
        model.encode(b"x")
    payload = model.tensor_payload()
    payload["format"] = "wrong"
    with pytest.raises(ValueError, match="format"):
        KernelMemory.from_payload(payload)
    payload = model.tensor_payload()
    payload["weights"]["lanes"] = torch.zeros(7, dtype=torch.float64)
    with pytest.raises(ValueError, match="weight tensor"):
        KernelMemory.from_payload(payload)
