"""Task scheduling is host ABI orchestration; every guest transition stays neural."""

from dataclasses import replace

import pytest
import torch
import wasmtime

from neural_vm import kernel_compiler, kernel_host, kernel_neural, kernel_reference
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelSession, read_host_request, validate_state
from neural_vm.kernel_ir import Instruction, Limits, Value
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_tasks import (
    KernelTasks,
    TaskProtocolError,
    load_task_workspace,
    save_task_workspace,
)

LIMITS = Limits(call_depth=3, operand_values=8, locals_per_frame=4)
SHARED_SOURCE = """(module
 (import "unkernel" "wasm_switch_to"
   (func $switch (param i64 i64 i32 i32) (result i64)))
 (memory 1 1)
 (global $shared (export "shared") (mut i64) (i64.const 7))
 (global $sp (export "sp") (mut i64) (i64.const 100))
 (global $observed (export "observed_sp") (mut i64) (i64.const 0))
 (global $seen (export "seen_memory") (mut i64) (i64.const 0))
 (func (export "main") (result i64) (local $saved_sp i64) (local $last i64)
   global.get $sp local.set $saved_sp
   i64.const 11 i64.const 22 i32.const 1 i32.const 0 call $switch local.set $last
   global.get $sp global.set $observed
   local.get $saved_sp global.set $sp
   i32.const 1 i64.load global.set $seen local.get $last)
 (func (export "ret_from_fork") (param $prev i64) (param $next i64)
   local.get $next i64.const 22 i64.eq
   if
     i64.const 200 global.set $sp
     i64.const 23 global.set $shared
     i32.const 1 i64.const 9007199254740993 i64.store
     local.get $next i64.const 33 i32.const 1 i32.const 0 call $switch drop
   else
     i64.const 300 global.set $sp
     global.get $shared i64.const 1 i64.add global.set $shared
     i32.const 1 i64.const -81985529216486895 i64.store
     local.get $next i64.const 11 i32.const 0 i32.const 0 call $switch drop
   end unreachable))"""
RESTART_SOURCE = """(module
 (import "unkernel" "wasm_switch_to"
   (func $switch (param i64 i64 i32 i32) (result i64)))
 (global $entries (export "entries") (mut i32) (i32.const 0))
 (global $after (export "after_old_stack") (mut i32) (i32.const 0))
 (global $dead (mut i32) (i32.const 0))
 (func (export "main") (param $dead_flag i32) (result i64)
   local.get $dead_flag global.set $dead
   i64.const 11 i64.const 22 i32.const 1 i32.const 0 call $switch drop
   i64.const 11 i64.const 22 i32.const 2 i32.const 0 call $switch drop
   i64.const 99)
 (func (export "ret_from_fork") (param $prev i64) (param $next i64)
   global.get $entries i32.const 1 i32.add global.set $entries
   local.get $next i64.const 11 i32.const 0 global.get $dead call $switch drop
   i32.const 1 global.set $after unreachable))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def build(source, backend="byte"):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    return compile_kernel_model(module, limits=LIMITS, memory_backend=backend)


@pytest.fixture(scope="module", params=["byte", "packed"])
def shared_model(request):
    return build(SHARED_SOURCE, request.param)


def assert_state_equal(a, b):
    assert all(torch.equal(x, y) for x, y in zip(a.tensors(), b.tensors(), strict=True))


def test_real_task_frames_share_live_globals_memory_and_return_later_switcher(shared_model):
    session = KernelSession(shared_model)
    first = session.call("main")
    tasks = KernelTasks(shared_model, state=first.state)
    assert tasks.active_task is None and tasks.parked_tasks == ()
    assert tasks.resume().status == "host_request" and tasks.resume().steps == 0
    with pytest.raises(TaskProtocolError, match="use switch"):
        tasks.resume_host(22)
    second = tasks.switch()
    assert second.status == "host_request" and tasks.active_task == 22
    assert tasks.parked_tasks == (11,)
    assert second.host_request.parameters[0] == Value("i64", 22)
    assert tasks.global_value("shared") == Value("i64", 23)
    assert tasks.global_value("sp") == Value("i64", 200)
    assert int.from_bytes(tasks.memory_bytes()[1:9], "little") == (1 << 53) + 1
    third = tasks.switch()
    assert third.status == "host_request" and tasks.active_task == 33
    assert tasks.parked_tasks == (11, 22)
    assert tasks.global_value("shared") == Value("i64", 24)
    resumed = tasks.switch(max_steps=0)
    assert resumed.status == "step_limit" and tasks.active_task == 11
    assert tasks.parked_tasks == (22, 33)
    # Host switching has not restored the bootstrap task's old global SP.
    assert tasks.global_value("sp") == Value("i64", 300)
    done = tasks.resume()
    assert done.status == "returned" and done.return_values == (Value("i64", 33),)
    assert tasks.global_value("observed_sp") == Value("i64", 300)
    assert tasks.global_value("sp") == Value("i64", 100)  # Guest local restoration.
    assert tasks.global_value("seen_memory") == Value("i64", -81985529216486895)
    assert tasks.global_value("shared") == Value("i64", 24)
    validate_state(shared_model, done.state)
    # Adopting a paused state does not consume or mutate the original session.
    assert session.state is first.state
    assert session.global_value("sp") == Value("i64", 100)
    assert session.memory_bytes() == bytes(65536)


@pytest.mark.parametrize("dead_flag", [0, 3])
def test_fresh_entry_replaces_parked_context_and_dead_stack_never_resumes(dead_flag):
    model = build(RESTART_SOURCE)
    tasks = KernelTasks(model)
    tasks.call("main", [dead_flag])
    tasks.switch()
    assert tasks.global_value("entries") == Value("i32", 1)
    tasks.switch()  # B -> A; A immediately asks for another fresh B.
    assert tasks.active_task == 11
    assert tasks.parked_tasks == (() if dead_flag else (22,))
    tasks.switch()  # isNew=2 follows upstream nonzero-flag behavior.
    assert tasks.active_task == 22 and tasks.parked_tasks == (11,)
    assert tasks.global_value("entries") == Value("i32", 2)
    assert tasks.global_value("after_old_stack") == Value("i32", 0)
    final = tasks.switch()
    assert final.return_values == (Value("i64", 99),)
    assert tasks.parked_tasks == (() if dead_flag else (22,))
    assert tasks.global_value("after_old_stack") == Value("i32", 0)
    tasks.stop("proc_exit(0)")
    assert tasks.parked_tasks == ()
    with pytest.raises(RuntimeError, match="terminated"):
        tasks.resume()
    tasks.reset()
    assert tasks.state is None and tasks.terminated is None
    assert tasks.global_value("entries") == Value("i32", 0)


def request_source(*, ret_body="unreachable", import_name="wasm_switch_to"):
    return f"""(module
      (import "unkernel" "{import_name}"
        (func $switch (param i64 i64 i32 i32) (result i64)))
      (func (export "main") (param i64 i64 i32 i32) (result i64)
        local.get 0 local.get 1 local.get 2 local.get 3 call $switch)
      (func (export "ret_from_fork") (param i64 i64) {ret_body}))"""


@pytest.mark.parametrize(
    "args,active,match",
    [
        ((0, 22, 1, 0), None, "nonzero"),
        ((11, 0, 1, 0), None, "nonzero"),
        ((11, 11, 1, 0), None, "itself"),
        ((11, 22, 0, 0), None, "unknown"),
        ((11, 22, 1, 0), 33, "active task"),
    ],
)
def test_invalid_switches_are_atomic(args, active, match):
    model = build(request_source())
    state = KernelSession(model).call("main", args).state
    tasks = KernelTasks(model, state=state, active_task=active)
    before = tasks.state.clone()
    with pytest.raises(TaskProtocolError, match=match):
        tasks.switch()
    assert_state_equal(tasks.state, before)
    assert tasks.parked_tasks == () and tasks.active_task == active


def test_high_i64_identity_is_not_rounded_and_invalid_budget_is_atomic():
    model = build(request_source())
    prev, next_ = (1 << 53) + 1, (1 << 63) + 3
    tasks = KernelTasks(model)
    tasks.call("main", [prev, next_, 1, 0])
    before = tasks.state.clone()
    with pytest.raises(ValueError, match="max_steps"):
        tasks.switch(max_steps=-1)
    assert_state_equal(before, tasks.state)
    switched = tasks.switch(max_steps=0)
    assert switched.status == "step_limit"
    assert tasks.active_task == next_ and tasks.parked_tasks == (prev,)

    # Fresh arguments are encoded exactly, with no host-computed guest state.
    def decode(row):
        return sum(int(bit) << index for index, bit in enumerate(row[:64]))

    assert decode(switched.state.locals[0, 0, 0]) == prev
    assert decode(switched.state.locals[0, 0, 1]) == next_


def test_context_capacity_and_pending_call_replacement_are_atomic(shared_model):
    tasks = KernelTasks(shared_model, max_parked_tasks=1)
    tasks.call("main")
    tasks.switch()
    before = tasks.state.clone()
    with pytest.raises(TaskProtocolError, match="capacity"):
        tasks.switch()
    assert_state_equal(before, tasks.state)
    assert tasks.active_task == 22 and tasks.parked_tasks == (11,)
    with pytest.raises(RuntimeError, match="parked"):
        tasks.call("main")
    assert_state_equal(before, tasks.state)


def test_wrong_import_and_returning_fresh_task_are_explicit_failures():
    wrong = KernelTasks(build(request_source(import_name="other")))
    wrong.call("main", [11, 22, 1, 0])
    with pytest.raises(TaskProtocolError, match="not unkernel"):
        wrong.switch()
    assert wrong.resume_host(99).return_values == (Value("i64", 99),)
    returning = KernelTasks(build(request_source(ret_body="nop")))
    with pytest.raises(TaskProtocolError, match="no suspended"):
        returning.switch()
    returning.call("main", [11, 22, 1, 0])
    with pytest.raises(RuntimeError, match="returned from ret_from_fork"):
        returning.switch()
    assert returning.terminated == "task returned from ret_from_fork"
    assert returning.parked_tasks == ()


@pytest.mark.parametrize("corruption", ["missing_export", "fresh_signature", "switch_signature"])
def test_invalid_task_entry_or_import_contract_is_atomic(corruption):
    source = request_source()
    if corruption == "missing_export":
        source = source.replace('(export "ret_from_fork")', '(export "other")')
    elif corruption == "fresh_signature":
        source = source.replace(
            '(export "ret_from_fork") (param i64 i64)', '(export "ret_from_fork") (param i32 i64)'
        )
    else:
        source = source.replace("(result i64)", "(result i32)")
    model = build(source)
    tasks = KernelTasks(model)
    tasks.call("main", [11, 22, 1, 0])
    before = tasks.state.clone()
    with pytest.raises(TaskProtocolError):
        tasks.switch()
    assert_state_equal(before, tasks.state)
    assert tasks.active_task is None and tasks.parked_tasks == ()


def test_workspace_snapshot_restores_all_contexts_without_source(
    shared_model, tmp_path, monkeypatch
):
    tasks = KernelTasks(shared_model)
    tasks.call("main")
    tasks.switch()
    tasks.switch()
    assert tasks.parked_tasks == (11, 22) and tasks.active_task == 33
    model_path, workspace_path = tmp_path / "model.pt", tmp_path / "workspace.pt"
    save_kernel_model(shared_model, model_path)
    save_task_workspace(tasks, workspace_path)
    payload = torch.load(workspace_path, weights_only=True)
    assert len(payload["state"]) == 4
    assert all(len(item["tensors"]) == 4 for item in payload["parked"].values())
    assert all(set(item) == {"tensors", "fresh_entry"} for item in payload["parked"].values())

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic construction or oracle used after weights were saved")

    for module, names in (
        (kernel_compiler, ["compile_kernel_wasm"]),
        (kernel_neural, ["compile_kernel_model", "_controller", "emit_word_operation"]),
        (kernel_host, ["_build_return_control"]),
        (kernel_reference, ["step", "run", "resume_host"]),
        (wasmtime, ["wat2wasm", "Module", "Instance"]),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    restored_model = load_kernel_model(model_path)
    restored = load_task_workspace(restored_model, workspace_path)
    assert restored.parked_tasks == (11, 22) and restored.active_task == 33
    assert_state_equal(restored.state, tasks.state)
    expected, actual = tasks.switch(), restored.switch()
    assert actual.return_values == (Value("i64", 33),)
    assert actual.steps == expected.steps
    assert_state_equal(actual.state, expected.state)
    assert restored.parked_tasks == (22, 33)
    assert restored.memory_bytes() == tasks.memory_bytes()
    # Fresh contexts also start correctly from the source-free restored model.
    restored.reset()
    restored.call("main")
    assert restored.switch().status == "host_request"
    assert restored.active_task == 22 and restored.parked_tasks == (11,)


def test_workspace_snapshot_rejects_context_corruption_and_wrong_model(shared_model, tmp_path):
    tasks = KernelTasks(shared_model)
    tasks.call("main")
    tasks.switch()
    path = tmp_path / "workspace.pt"
    save_task_workspace(tasks, path)
    good = torch.load(path, weights_only=True)
    other = build(SHARED_SOURCE.replace("i64.const 7", "i64.const 8"), shared_model.memory_backend)
    with pytest.raises(ValueError, match="different model"):
        load_task_workspace(other, path)
    for corruption in (
        "identity",
        "active",
        "status",
        "shape",
        "fresh",
        "active_fresh",
        "capacity",
    ):
        payload = torch.load(path, weights_only=True)
        if corruption == "identity":
            payload["parked"][12] = payload["parked"].pop(11)
        elif corruption == "active":
            payload["active_task"] = 11
        elif corruption == "status":
            payload["parked"][11]["tensors"][0][0, 3] = 0
        elif corruption == "shape":
            item = payload["parked"][11]
            item["tensors"] = (item["tensors"][0][:, :1], *item["tensors"][1:])
        elif corruption == "fresh":
            payload["parked"][11]["fresh_entry"] = True
        elif corruption == "active_fresh":
            payload["fresh_entry"] = False
        else:
            payload["capacity"] = 0
        bad = tmp_path / "bad.pt"
        torch.save(payload, bad)
        with pytest.raises(ValueError):
            load_task_workspace(shared_model, bad)
    assert torch.equal(good["memory"], tasks.state.memory)


def test_task_workspace_snapshot_does_not_replay_already_emitted_stdout(tmp_path):
    source = """(module
      (import "unkernel" "wasm_switch_to"
        (func $switch (param i64 i64 i32 i32) (result i64)))
      (func (export "main")
        i32.const 65 drop
        i64.const 11 i64.const 22 i32.const 1 i32.const 0 call $switch drop
        i32.const 67 drop)
      (func (export "ret_from_fork") (param i64 i64)
        i32.const 66 drop
        i64.const 22 i64.const 11 i32.const 0 i32.const 1 call $switch drop
        i32.const 68 drop unreachable))"""
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    # The existing experimental IR stdout instruction makes emitted-byte replay
    # visible; all task frames and switch imports are from the real Wasm module.
    functions = []
    for function in module.functions:
        instructions = list(function.instructions)
        for index in range(1, len(instructions)):
            if instructions[index].op == "drop" and instructions[index - 1].op == "i32.const":
                instructions[index] = Instruction("out")
        functions.append(replace(function, instructions=tuple(instructions)))
    model = compile_kernel_model(replace(module, functions=tuple(functions)), limits=LIMITS)
    tasks = KernelTasks(model)
    first = tasks.call("main")
    assert first.stdout == b"A"
    path = tmp_path / "stdout.pt"
    save_task_workspace(tasks, path)
    restored = load_task_workspace(model, path)
    assert restored.resume().stdout == b""
    second = restored.switch()
    assert second.stdout == b"B"
    save_task_workspace(restored, path)
    again = load_task_workspace(model, path)
    final = again.switch()
    assert final.stdout == b"C" and final.status == "returned"
    assert again.parked_tasks == ()  # Dead B cannot reach its D output.
    assert again.resume().stdout == b""


def test_snapshot_before_entry_and_stopped_workspace_are_preserved(shared_model, tmp_path):
    tasks = KernelTasks(shared_model)
    path = tmp_path / "idle.pt"
    save_task_workspace(tasks, path)
    restored = load_task_workspace(shared_model, path)
    assert restored.state is None and restored.parked_tasks == ()
    restored.call("main")
    restored.switch()
    pending = read_host_request(shared_model, restored.state)
    restored.stop("kernel exit")
    save_task_workspace(restored, path)
    stopped = load_task_workspace(shared_model, path)
    assert stopped.terminated == "kernel exit" and stopped.parked_tasks == ()
    assert read_host_request(shared_model, stopped.state) == pending
    with pytest.raises(RuntimeError, match="terminated"):
        stopped.switch()
