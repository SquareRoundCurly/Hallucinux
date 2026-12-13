"""Differential checks against independently stepped IR, including dead slots."""

import pytest
import torch
import wasmtime

from neural_vm import kernel_reference as reference
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession
from neural_vm.kernel_fused import FusedRunner
from neural_vm.kernel_host_replay import sha256
from neural_vm.kernel_ir import Function, Instruction, Limits, Module, Value
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_state_audit import StateAudit, audit_prefix

SOURCE = """(module
  (type $sig (func (param i32 i64) (result i64)))
  (import "wasi_snapshot_preview1" "args_sizes_get" (func $args (param i32 i32) (result i32)))
  (memory (export "memory") 3 3)
  (global $n (mut i64) (i64.const 9007199254740993))
  (global (export "wasm_host_irqs") i32 (i32.const 16))
  (table 1 funcref) (elem (i32.const 0) $inner)
  (func $init nop) (start $init)
  (func (export "_start")
    i32.const 0 i32.const 4 call $args drop
    loop $forever nop br $forever end)
  (func $inner (type $sig) (local f32 f64)
    f32.const -0 local.set 2
    f64.const -inf local.set 3
    local.get 0 local.get 1 i64.store
    local.get 0 i64.load global.set $n global.get $n)
  (func $outer (param i32) (result i64)
    i64.const 7 local.get 0 i64.const -9223372036854775807
    i32.const 0 call_indirect (type $sig) i64.add)
  (func (export "main") (param i32) (result i64) local.get 0 call $outer))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(SOURCE)), allow_function_imports=True)
    model = compile_kernel_model(
        module,
        limits=Limits(5, 12, 6),
        circuit_backend="compact",
        memory_backend="packed",
        table_storage="packed",
    )
    path = tmp_path_factory.mktemp("audit") / "model.pt"
    save_kernel_model(model, path)
    return module, load_kernel_model(path)


@pytest.mark.parametrize("address", [3, 3 * 65536 - 7])
def test_full_trace_of_nested_program_through_return_and_trap(program, address):
    module, model = program
    audit = StateAudit(module, model)
    runner = FusedRunner(model)
    session = KernelSession(model, runner=runner)
    eager = KernelSession(model)
    with runner.verified_run(session):
        state = reference.initial_state(module, "main", [address], limits=model.limits)
        actual = session.call("main", [address], max_steps=0)
        audit.check(actual.state, state)
        audit.check(eager.call("main", [address], max_steps=0).state, state)
        for _ in range(50):
            expected = reference.run(module, state, 1, limits=model.limits)
            actual = session.resume(1)
            audit.check_run(actual, expected)
            audit.check_run(eager.resume(1), expected)
            state = expected.final_state
            if state.status != "running":
                break
    store = wasmtime.Store()
    native = wasmtime.Module(store.engine, SOURCE)
    args = wasmtime.Func(store, native.imports[0].type, lambda *_: pytest.fail("unexpected host"))
    exports = wasmtime.Instance(store, native, [args]).exports(store)
    if address == 3:
        assert actual.status == "returned"
        assert actual.return_values == (Value("i64", 2**63 + 8),)
        assert state.memory[3:11] == (2**63 + 1).to_bytes(8, "little")
        assert exports["main"](store, address) == actual.return_values[0].signed
    else:
        assert actual.status == "trap" and actual.error == "memory_out_of_bounds"
        with pytest.raises(wasmtime.Trap) as fault:
            exports["main"](store, address)
        assert fault.value.trap_code == wasmtime.TrapCode.MEMORY_OUT_OF_BOUNDS
    assert bytes(exports["memory"].read(store)) == state.memory


def test_rejects_live_dead_and_inaccessible_slot_corruption(program):
    module, model = program
    audit = StateAudit(module, model)
    state = reference.initial_state(module, "main", [3], limits=model.limits)
    actual = FusedRunner(model)(model, model.initial_state("main", [3]), 7)
    expected = reference.run(module, state, 7, limits=model.limits)
    assert len(expected.final_state.frames) == 3
    audit.check_run(actual, expected)
    for name, index, error in (
        ("control", (0, 0), "control"),
        ("control", (0, 13), "control"),
        ("frames", (0, 1, 1), "frames"),
        ("frames", (0, -1, 0), "frames"),
        ("operands", (0, 0, 64), "operands"),
        ("operands", (0, -1, 0), "operands"),
        ("locals", (0, 0, 0, 63), "locals"),
        ("locals", (0, 2, 1, 0), "locals"),
        ("locals", (0, 2, 5, 0), "locals"),
        ("locals", (0, -1, 0, 0), "locals"),
        ("globals", (0, 0, 53), "globals"),
        ("globals", (0, 1, 63), "globals"),
        ("memory", (0, 0, 0), "memory cell"),
        ("memory", (0, -2, -1), "padding"),
        ("memory", (0, -1, 0), "header"),
        ("memory", (0, -1, 1), "header"),
    ):
        changed = actual.state.clone()
        getattr(changed, name)[index] += 0.125
        with pytest.raises(ValueError, match=error):
            audit.check(changed, expected.final_state)
    changed = actual.state.clone()
    changed.memory = changed.memory.float()
    with pytest.raises(ValueError, match="FP64"):
        audit.check(changed, expected.final_state)
    changed.memory = None
    with pytest.raises(ValueError, match="memory presence"):
        audit.check(changed, expected.final_state)


def test_no_memory_dummy_global_and_output_pulse():
    module = Module(
        (
            Function(
                (),
                (),
                (),
                (Instruction("i32.const", 129), Instruction("out"), Instruction("return")),
            ),
        ),
        exports={"main": 0},
    )
    model = compile_kernel_model(module, limits=Limits(2, 4, 2), circuit_backend="compact")
    audit = StateAudit(module, model)
    actual = FusedRunner(model)(model, model.initial_state("main"), 2)
    expected = reference.run(module, reference.initial_state(module, "main"), 2)
    assert expected.stdout == b"\x81"
    audit.check_run(actual, expected)
    changed = actual.state.clone()
    changed.globals[0, 0, 1] = 1
    with pytest.raises(ValueError, match="globals"):
        audit.check(changed, expected.final_state)


def test_live_host_and_recorded_reference_remain_separate(program):
    module, model = program
    globals_ = [{"index": 0, "value": {"i64": "9007199254740993"}}]
    before = bytearray(module.memory_image)
    before[16] = 2
    after = before.copy()
    after[0], after[4] = 2, 34
    record = {
        "call_id": 0,
        "module": "wasi_snapshot_preview1",
        "name": "args_sizes_get",
        "function_index": 0,
        "arguments": [0, 4],
        "result": 0,
        "request_reads": [],
        "signature": {"parameters": ["i32", "i32"], "results": ["i32"]},
        "pre_globals": globals_,
        "post_globals": globals_,
        "pre_ram_sha256": sha256(before),
        "post_ram_sha256": sha256(after),
        "external_memory_writes": [
            {"address": 0, "length": 4, "hex": "02000000"},
            {"address": 4, "length": 4, "hex": "22000000"},
        ],
    }
    recording = {
        "initialization": {
            "module_start_function": module.start,
            "image_sha256": sha256(module.memory_image),
            "mutable_globals": globals_,
        },
        "entry": {"export": "_start", "function_index": module.exports["_start"], "arguments": []},
        "external_initialization": {
            "stdin_hex": "61",
            "memory_writes": [{"address": 16, "length": 4, "hex": "02000000"}],
        },
        "calls": [record],
    }
    report, state = audit_prefix(module, model, recording, max_steps=30, dense_steps=1, interval=10)
    assert report["guest_transitions"] == 30
    assert len(report["imports"]) == 1
    assert report["guest_steps_checked"] < 30 and state.memory == after
    # Change oracle data and its checksum consistently. A neural path fed from
    # the recording would now agree spuriously instead of reporting divergence.
    after[4] = 35
    record["post_ram_sha256"] = sha256(after)
    record["external_memory_writes"][1]["hex"] = "23000000"
    with pytest.raises(ValueError, match="memory cell"):
        audit_prefix(module, model, recording, max_steps=report["imports"][0]["guest_step"])
