"""The real Wasm guests implement the workspace protocol themselves.

These tests run persistent independent Wasmtime and integer-reference instances;
Goal 006's session verifier separately checks the neural session on the binaries.
"""

from pathlib import Path

import pytest
import wasmtime

from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_reference import run
from neural_vm.wasm_types import WORD_MASK, initial_state

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "wasm"


class PersistentOracles:
    def __init__(self, name="workspace"):
        data = (EXAMPLES / f"{name}.wasm").read_bytes()
        self.program = compile_wasm(data)
        self.image = self.program.memory_image
        config = wasmtime.Config()
        config.consume_fuel = True
        engine = wasmtime.Engine(config)
        self.store = wasmtime.Store(engine)
        self.store.set_fuel(1_000_000)
        self.stdout = bytearray()
        linker = wasmtime.Linker(engine)
        linker.define_func(
            "env",
            "putchar",
            wasmtime.FuncType([wasmtime.ValType.i32()], []),
            lambda value: self.stdout.append(value & 255),
        )
        instance = linker.instantiate(self.store, wasmtime.Module(engine, data))
        self.memory = instance.exports(self.store)["memory"]
        self.entry = instance.exports(self.store)["main"]

    def call(self, parameters, inputs=()):
        self.stdout.clear()
        for offset, data in inputs:
            self.memory.write(self.store, data, offset)
        execution = run(
            self.program.instructions,
            initial_state(parameters, self.program.parameter_count, self.image, inputs),
            max_steps=100_000,
        )
        assert not execution.exhausted
        assert not execution.final_state.error
        assert execution.final_state.sp == 1
        self.image = execution.final_state.memory
        signed = [((value & WORD_MASK) ^ (1 << 31)) - (1 << 31) for value in parameters]
        native_result = self.entry(self.store, *signed)
        assert native_result & WORD_MASK == execution.final_state.stack[0]
        assert bytes(self.stdout) == execution.stdout
        assert bytes(self.memory.read(self.store)) == self.image
        return native_result, bytes(self.stdout)

    def command(self, data, *, offset=1024):
        return self.call((offset, len(data)), ((offset, data),))

    def storage(self):
        return self.image[:4], self.image[4096:5120]


@pytest.mark.parametrize(
    ("name", "instructions", "locals_count"),
    [("session_accumulator", 12, 2), ("workspace", 191, 9)],
)
def test_guest_binaries_match_sources_and_fit_backend(name, instructions, locals_count):
    binary = (EXAMPLES / f"{name}.wasm").read_bytes()
    assert binary == bytes(wasmtime.wat2wasm((EXAMPLES / f"{name}.wat").read_text()))
    program = compile_wasm(binary)
    assert len(program.instructions) == instructions
    assert program.local_count == locals_count
    assert program.result_count == 1
    assert program.memory_image == bytes(65536)


def test_accumulator_persistent_calls_wrap_i32_and_isolate_instances():
    first = PersistentOracles("session_accumulator")
    second = PersistentOracles("session_accumulator")
    assert first.call((5,)) == (5, b"")
    assert first.call((7,)) == (12, b"")
    assert second.call((3,)) == (3, b"")
    assert first.call((3,)) == (15, b"")
    assert first.call((0xFFFFFFFF,)) == (14, b"")
    assert first.call((0x7FFFFFFF,)) == (-2147483635, b"")
    assert first.image[:4] == (0x8000000D).to_bytes(4, "little")
    assert second.image[:4] == (3).to_bytes(4, "little")


def test_workspace_parses_raw_commands_and_preserves_binary_payloads():
    vm = PersistentOracles()
    assert vm.command(b"read") == (0, b"")
    assert vm.command(b"write hi") == (2, b"")
    assert vm.command(b"append \x00\n\xff") == (5, b"")
    assert vm.command(b"read") == (5, b"hi\x00\n\xff")
    assert vm.command(b"write $() `literal`\n") == (14, b"")
    assert vm.command(b"read") == (14, b"$() `literal`\n")
    assert vm.command(b"append ") == (14, b"")
    before = vm.storage()[1]
    assert vm.command(b"clear") == (0, b"")
    assert vm.storage()[1] == before
    assert vm.command(b"read") == (0, b"")
    assert vm.command(b"write x") == (1, b"")
    assert vm.command(b"write ") == (0, b"")
    assert vm.command(b"read") == (0, b"")


@pytest.mark.parametrize(
    "command",
    [
        b"",
        b"r",
        b"read ",
        b"read\x00",
        b"clear\n",
        b"write",
        b"append",
        b"write\x00x",
        b"append\x00x",
        b"wrXte x",
        b"appXnd x",
        b"WRITE x",
        b"unknown",
    ],
)
def test_malformed_commands_preserve_storage_and_have_no_stdout(command):
    vm = PersistentOracles()
    vm.command(b"write keep")
    before = vm.storage()
    assert vm.command(command) == (-1, b"")
    assert vm.storage() == before
    assert vm.command(b"read") == (4, b"keep")


@pytest.mark.parametrize(
    "parameters",
    [
        (0, 4),
        (1023, 1),
        (2049, 0),
        (2048, 1),
        (2047, 2),
        (1024, 1025),
        (0xFFFFFFFF, 1),
        (1024, 0xFFFFFFFF),
        (0xFFFFFFFF, 0xFFFFFFFF),
    ],
)
def test_invalid_input_ranges_never_trap_or_modify_storage(parameters):
    vm = PersistentOracles()
    vm.command(b"write keep")
    before = vm.storage()
    assert vm.call(parameters) == (-2, b"")
    assert vm.storage() == before


def test_input_boundary_and_unaligned_commands():
    vm = PersistentOracles()
    assert vm.command(b"write hi", offset=1025) == (2, b"")
    assert vm.command(b"read", offset=2044) == (2, b"hi")
    assert vm.command(b"write ", offset=2042) == (0, b"")
    assert vm.call((2048, 0)) == (-1, b"")
    assert vm.command(b"x", offset=2047) == (-1, b"")


def test_complete_storage_capacity_and_failed_append_are_atomic():
    vm = PersistentOracles()
    payload = bytes(range(256)) * 3 + bytes(range(250))
    assert len(payload) == 1018
    assert vm.command(b"write " + payload) == (1018, b"")
    assert vm.command(b"append 123456") == (1024, b"")
    before = vm.storage()
    assert vm.command(b"append X") == (-3, b"")
    assert vm.storage() == before
    assert vm.command(b"read") == (1024, payload + b"123456")
    assert vm.command(b"append ") == (1024, b"")
    assert vm.command(b"write short") == (5, b"")
    assert vm.command(b"read") == (5, b"short")
    assert vm.image[4101:5120] == before[1][5:]


@pytest.mark.parametrize("corrupt_length", [1025, 0x80000000, 0xFFFFFFFF])
def test_corrupt_storage_length_is_rejected_without_writes(corrupt_length):
    vm = PersistentOracles()
    vm.command(b"write keep")
    value = corrupt_length.to_bytes(4, "little")
    assert vm.call((1024, 4), ((0, value), (1024, b"read"))) == (-4, b"")
    before = vm.storage()
    assert vm.command(b"write x") == (-4, b"")
    assert vm.command(b"clear") == (-4, b"")
    assert vm.storage() == before
