"""Pinned import fixtures and the complete host/continuation/neural boundary."""

import copy
import json
from pathlib import Path

import pytest
import torch
import wasmtime

from neural_vm import kernel_compiler, kernel_host, kernel_neural, kernel_reference
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_execution import KernelHostRequest, run_kernel_state
from neural_vm.kernel_ir import Limits, Value
from neural_vm.kernel_neural import compile_kernel_model
from neural_vm.kernel_tasks import KernelTasks
from neural_vm.kernel_unkernel_host import (
    AGAIN,
    BADF,
    INVAL,
    NOENT,
    NOTDIR,
    ROFS,
    SIGNATURES,
    WASI,
    HostMemory,
    UnkernelHost,
    UnkernelRuntime,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def request(name, arguments=(), namespace=WASI, index=0):
    kinds = SIGNATURES[namespace, name][0]
    return KernelHostRequest(
        index,
        namespace,
        name,
        tuple(Value(kind, value) for kind, value in zip(kinds, arguments, strict=True)),
    )


class Harness:
    def __init__(self, host=None, size=1024):
        self.host = UnkernelHost() if host is None else host
        self.memory = bytearray(size)

    def call(self, name, arguments=(), namespace=WASI):
        staged, reply = self.host.plan(
            request(name, arguments, namespace), HostMemory(bytes(self.memory))
        )
        self.host = staged
        for offset, data in reply.writes:
            self.memory[offset : offset + len(data)] = data
        return reply

    def put(self, offset, value, size=4):
        self.memory[offset : offset + size] = value.to_bytes(size, "little")

    def integer(self, offset, size=4):
        return int.from_bytes(self.memory[offset : offset + size], "little")


def test_all_thirteen_recorded_prefix_responses_and_patches_are_reproduced():
    fixture = json.loads(
        (
            Path(__file__).parents[1] / "examples/unkernel/minimal/first-console-replay.json"
        ).read_text()
    )
    harness = Harness(size=2 * 1024 * 1024)
    harness.host.enqueue_input(bytes.fromhex(fixture["external_initialization"]["stdin_hex"]))
    for call in fixture["calls"]:
        # These are observed guest-computed ABI inputs, never neural state injection.
        # This test checks the host adapter in isolation, not kernel execution.
        for read in call["request_reads"]:
            harness.memory[read["address"] : read["address"] + read["length"]] = bytes.fromhex(
                read["hex"]
            )
        args = [
            int(value["i64"]) if isinstance(value, dict) else value for value in call["arguments"]
        ]
        reply = harness.call(call["name"], args, call["module"])
        assert reply.action == "return"
        assert reply.result == Value("i32", call["result"])
        assert reply.writes == tuple(
            (item["address"], bytes.fromhex(item["hex"])) for item in call["external_memory_writes"]
        )
    assert harness.host.take_stdout() == bytes.fromhex(fixture["first_console"]["bytes_hex"])
    assert harness.host.take_stdout() == b""


def test_readonly_preopen_files_have_real_descriptor_positions_and_errors():
    harness = Harness(UnkernelHost(files={"foo": b"xyz", "empty": b""}))
    harness.memory[32:37] = b"./foo"
    args = [3, 0, 32, 5, 0, 0, 0, 0, 64]
    assert harness.call("path_open", args).result == Value("i32", 0)
    assert harness.integer(64) == 4
    assert harness.call("fd_filestat_get", [4, 128]).result == Value("i32", 0)
    assert harness.memory[144] == 4 and harness.integer(152, 8) == 1
    assert harness.integer(160, 8) == 3
    harness.put(0, 256)
    harness.put(4, 5)
    assert harness.call("fd_read", [4, 0, 1, 16]).result == Value("i32", 0)
    assert harness.integer(16) == 3 and harness.memory[256:259] == b"xyz"
    harness.call("fd_read", [4, 0, 1, 16])
    assert harness.integer(16) == 0
    assert harness.call("fd_close", [4]).result == Value("i32", 0)
    assert harness.call("fd_close", [4]).result == Value("i32", BADF)
    assert harness.call("fd_close", [0]).result == Value("i32", BADF)
    for fd, flags, expected in (
        (99, 0, BADF),
        (1, 0, NOTDIR),
        (3, 1, ROFS),
        (3, 8, ROFS),
        (3, 2, NOTDIR),
    ):
        changed = list(args)
        changed[0], changed[4] = fd, flags
        assert harness.call("path_open", changed).result == Value("i32", expected)
    harness.memory[32:37] = b"other"
    assert harness.call("path_open", args).result == Value("i32", NOENT)
    harness.memory[32:37] = b"empty"
    harness.call("path_open", args)
    assert harness.integer(64) == 4  # Empty files exist; the first free fd is reused.
    assert harness.call("fd_prestat_get", [3, 80]).writes == ((80, b"\0\0\0\0\1\0\0\0"),)
    assert harness.call("fd_prestat_get", [4, 80]).result == Value("i32", BADF)
    for fd, kind in ((0, 2), (3, 3)):
        harness.call("fd_filestat_get", [fd, 128])
        assert harness.memory[144] == kind and harness.integer(152, 8) == 1


def test_console_fifo_iovecs_stderr_yield_and_exit_semantics():
    harness = Harness(size=8192)
    harness.put(0, 100)
    harness.put(4, 2)
    harness.put(8, 200)
    harness.put(12, 4)
    harness.put(32, 0xDEADBEEF)
    assert harness.call("fd_read", [0, 0, 2, 32]).result == Value("i32", AGAIN)
    assert harness.integer(32) == 0xDEADBEEF
    harness.host.enqueue_input(b"hello")
    harness.call("fd_read", [0, 0, 2, 32])
    assert harness.integer(32) == 5
    assert harness.memory[100:102] == b"he" and harness.memory[200:203] == b"llo"
    assert harness.host.stdin == b""
    harness.put(12, 3)
    harness.call("fd_write", [1, 0, 2, 36])
    assert harness.host.take_stdout() == b"hello" and harness.integer(36) == 5
    harness.memory[512:5512] = b"x" * 5000
    harness.put(0, 512)
    harness.put(4, 5000)
    harness.call("fd_write", [2, 0, 1, 36])
    assert harness.host.stderr == "x" * 4096
    assert harness.call("fd_write", [0, 0, 1, 36]).result == Value("i32", BADF)
    harness.host.set_console_size(80, 24)
    assert harness.call("wasm_driver_console_size", namespace="unkernel").result == Value(
        "i32", 24 << 16 | 80
    )
    assert harness.call("sched_yield").action == "yield"
    result = harness.call("proc_exit", [253])
    assert result.action == "terminate" and result.result is None
    assert result.detail["kind"] == "panic" and result.detail["reason"] == "panic: " + "x" * 4096


def test_empty_input_is_no_event_and_stderr_uses_upstream_utf16_tail_length():
    harness = Harness(size=16384)
    before = harness.host.payload()
    harness.host.enqueue_input(b"")
    assert harness.host.payload() == before
    text = "😀" * 2048 + "x"
    encoded = text.encode()
    harness.memory[128 : 128 + len(encoded)] = encoded
    harness.put(0, 128)
    harness.put(4, len(encoded))
    harness.call("fd_write", [2, 0, 1, 16])
    assert (
        harness.host.stderr.encode("utf-16-le", errors="surrogatepass")
        == text.encode("utf-16-le")[-8192:]
    )
    restored = UnkernelHost.from_payload(harness.host.payload())
    assert restored.stderr == harness.host.stderr


def subscription(harness, offset, *, tag=0, userdata=99, value=1, timeout=0, absolute=False):
    harness.put(offset, userdata, 8)
    harness.memory[offset + 8] = tag
    harness.put(offset + 16, value)
    harness.put(offset + 24, timeout, 8)
    harness.put(offset + 40, int(absolute), 2)


def test_poll_events_timer_progress_and_real_wait_wake_boundaries():
    harness = Harness()
    subscription(harness, 0, timeout=5000, userdata=0xFEDCBA9876543210)
    subscription(harness, 48, tag=1, value=0, userdata=7)
    result = harness.call("poll_oneoff", [0, 128, 2, 256])
    assert result.action == "return" and harness.host.monotonic_ns == 5000
    assert harness.integer(256) == 1
    assert harness.integer(128, 8) == 0xFEDCBA9876543210
    assert harness.memory[136:160] == bytes(24)
    harness.host.advance_timers = False
    args = [48, 128, 1, 256]
    assert harness.call("poll_oneoff", args).action == "wait"
    harness.host.wake()
    assert harness.call("poll_oneoff", args).action == "return"
    assert harness.integer(256) == 0  # A wake may have no ready subscription.
    assert harness.call("poll_oneoff", args).action == "wait"
    harness.host.enqueue_input(b"abc")
    assert harness.call("poll_oneoff", args).action == "return"
    assert harness.integer(256) == 1 and harness.integer(144, 8) == 3
    assert harness.host.stdin == b"abc"  # Poll observes; fd_read consumes.
    subscription(harness, 48, tag=1, value=99)
    harness.call("poll_oneoff", args)
    assert harness.integer(136, 2) == BADF and harness.memory[138] == 1
    assert harness.call("poll_oneoff", [0, 128, 0, 256]).result == Value("i32", INVAL)
    subscription(harness, 0, timeout=9000, absolute=True)
    assert harness.call("poll_oneoff", [0, 128, 1, 256]).action == "wait"
    harness.host.advance_time(4000)
    assert harness.call("poll_oneoff", [0, 128, 1, 256]).action == "return"
    assert harness.host.monotonic_ns == 9000


def test_diagnostics_snapshot_errors_and_invalid_host_plans_are_atomic():
    harness = Harness(UnkernelHost(diagnostic_text="éAB"))
    result = harness.call("wasm_dump_stacktrace", [32, 4], "unkernel")
    assert result.result is None and result.writes == ((32, b"\xc3\xa9A\0"),)
    assert harness.call("wasm_snapshot_point", [0, 0, 0, 0], "unkernel").result == Value("i32", -16)
    harness.host.request_snapshot()
    harness.memory[64:69] = b"busy\0"
    assert harness.call("wasm_snapshot_point", [-16, 64, 0, 0], "unkernel").result == Value(
        "i32", 0
    )
    assert harness.host.snapshot_status == {"status": "failed", "errno": 16, "blocker": "busy"}
    before = harness.host.payload()
    for name, args, module in (
        ("clock_time_get", [0, 1, 1020], WASI),
        ("random_get", [1020, 8], WASI),
        ("wasm_dump_stacktrace", [32, 0], "unkernel"),
    ):
        with pytest.raises(ValueError):
            harness.host.plan(request(name, args, module), HostMemory(bytes(harness.memory)))
        assert harness.host.payload() == before
    assert harness.call("clock_time_get", [4, 1, 32]).result == Value("i32", INVAL)


@pytest.mark.parametrize("invalid", ["clock", "tag", "flags"])
def test_unsupported_poll_features_are_explicit_inval_without_side_effects(invalid):
    harness = Harness()
    subscription(harness, 0, timeout=1000)
    if invalid == "clock":
        harness.put(16, 4)
    elif invalid == "tag":
        harness.memory[8] = 3
    else:
        harness.put(40, 2, 2)
    before = bytes(harness.memory)
    reply = harness.call("poll_oneoff", [0, 128, 1, 256])
    assert reply.result == Value("i32", INVAL) and reply.writes == ()
    assert bytes(harness.memory) == before
    assert harness.host.monotonic_ns == 0 and harness.host.pending_poll is None


@pytest.mark.parametrize("length,offset", [(1, 1024), (0, 1025), (8, 1020)])
def test_read_validates_complete_iovec_ranges_even_when_empty_or_at_eof(length, offset):
    harness = Harness(UnkernelHost(files={"empty": b""}))
    harness.memory[32:37] = b"empty"
    harness.call("path_open", [3, 0, 32, 5, 0, 0, 0, 0, 64])
    harness.put(0, offset)
    harness.put(4, length)
    for fd, queued in ((0, b""), (0, b"queued"), (4, b"")):
        harness.host.stdin = queued
        before = harness.host.payload()
        with pytest.raises(ValueError, match="outside declared"):
            harness.call("fd_read", [fd, 0, 1, 16])
        assert harness.host.payload() == before
    harness.put(0, 1024)
    harness.put(4, 0)
    assert harness.call("fd_read", [4, 0, 1, 16]).result == Value("i32", 0)


def build(source, backend="byte"):
    module = compile_kernel_wasm(bytes(wasmtime.wat2wasm(source)), allow_function_imports=True)
    return compile_kernel_model(
        module,
        limits=Limits(call_depth=4, operand_values=12, locals_per_frame=4),
        memory_backend=backend,
    )


TASK_IO = """(module
 (import "unkernel" "wasm_switch_to" (func $switch (param i64 i64 i32 i32) (result i64)))
 (import "wasi_snapshot_preview1" "poll_oneoff" (func $poll (param i32 i32 i32 i32) (result i32)))
 (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
 (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
 (memory 1 1)
 (global (export "wasm_host_irqs") i64 (i64.const 64))
 (data (i32.const 0) "\\20\\00\\00\\00\\01\\00\\00\\00")
 (data (i32.const 136) "\\01")
 (func (export "main") (result i32)
   i64.const 11 i64.const 22 i32.const 1 i32.const 0 call $switch drop
   i32.const 32 i32.load8_u)
 (func (export "ret_from_fork") (param $prev i64) (param $next i64)
   i32.const 128 i32.const 192 i32.const 1 i32.const 224 call $poll drop
   i32.const 0 i32.const 0 i32.const 1 i32.const 16 call $read drop
   i32.const 1 i32.const 0 i32.const 1 i32.const 20 call $write drop
   local.get $next local.get $prev i32.const 0 i32.const 1 call $switch drop unreachable))"""


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_queued_input_irq_is_or_applied_at_the_task_switch_boundary(backend):
    source = TASK_IO.replace(
        '(func (export "main")', '(data (i32.const 64) "\\08") (func (export "main")'
    )
    model = build(source, backend)
    runtime = UnkernelRuntime(KernelTasks(model))
    runtime.tasks.call("main")
    runtime.send_input(b"Q")
    assert runtime.tasks.memory_bytes()[64:68] == b"\x08\0\0\0"
    result = runtime.handle(max_steps=0)
    assert result.action == "switch" and runtime.tasks.active_task == 22
    assert runtime.tasks.memory_bytes()[64:68] == b"\x0a\0\0\0"
    assert runtime.host.queued_irqs == 0 and runtime.host.stdin == b"Q"
    with pytest.raises(ValueError, match="exported ABI"):
        UnkernelRuntime(KernelTasks(model), irq_address=68)


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_poll_task_io_workspace_restores_without_source_and_never_replays_output(
    backend, tmp_path, monkeypatch
):
    model = build(TASK_IO, backend)
    runtime = UnkernelRuntime(KernelTasks(model))
    runtime.tasks.call("main")
    assert runtime.handle().execution.host_request.name == "poll_oneoff"
    assert runtime.handle().action == "wait"
    assert runtime.tasks.active_task == 22 and runtime.tasks.parked_tasks == (11,)
    model_path, path = tmp_path / "model.pt", tmp_path / "workspace.pt"
    save_kernel_model(model, model_path)
    runtime.save(path)

    def forbidden(*args, **kwargs):
        raise AssertionError("semantic execution/building attempted after checkpoint")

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
    budgets = []

    def runner(bound_model, state, max_steps):
        budgets.append(max_steps)
        return run_kernel_state(bound_model, state, max_steps)

    restored = UnkernelRuntime.load(restored_model, path, runner=runner)
    assert restored.tasks.runner is runner
    restored.send_input(b"U")
    assert restored.tasks.memory_bytes()[64:68] == bytes(4)
    assert restored.handle().execution.host_request.name == "fd_read"
    assert restored.tasks.memory_bytes()[64:68] == b"\2\0\0\0"
    assert restored.handle().execution.host_request.name == "fd_write"
    assert restored.handle().execution.host_request.name == "wasm_switch_to"
    assert restored.take_stdout() == b"U"
    restored.save(path)
    again = UnkernelRuntime.load(restored_model, path, runner=runner)
    assert again.take_stdout() == b""
    final = again.handle()
    assert final.execution.return_values == (Value("i32", ord("U")),)
    assert again.tasks.parked_tasks == () and again.tasks.active_task == 11
    assert again.tasks.memory_bytes()[32] == ord("U")
    assert budgets and 0 in budgets and 10_000 in budgets


SNAPSHOT_SOURCE = """(module
 (import "unkernel" "wasm_snapshot_point" (func $snapshot (param i32 i64 i64 i64) (result i32)))
 (import "wasi_snapshot_preview1" "sched_yield" (func $yield (result i32)))
 (memory 1 1)
 (global (export "wasm_host_irqs") i64 (i64.const 64))
 (global $marker (export "marker") (mut i32) (i32.const 0))
 (func (export "kw_resume") nop)
 (func (export "main") (result i32)
   i32.const 0 i64.const 0 i64.const 0 i64.const 0 call $snapshot drop
   i32.const 1 global.set $marker call $yield drop
   i32.const 2 global.set $marker i32.const 17))"""


@pytest.fixture(scope="module")
def snapshot_model():
    return build(SNAPSHOT_SOURCE)


def snapshot_runtime(model, **options):
    runtime = UnkernelRuntime(KernelTasks(model))
    runtime.tasks.call("main")
    runtime.request_snapshot(**options)
    return runtime


def test_noncommit_snapshot_captures_consistent_state_then_resumes_neurally(snapshot_model):
    runtime = snapshot_runtime(snapshot_model)
    result = runtime.handle()
    assert result.execution.host_request.name == "sched_yield"
    assert runtime.tasks.global_value("marker") == Value("i32", 1)
    assert runtime.last_snapshot is not None
    copied = UnkernelRuntime.from_payload(snapshot_model, runtime.last_snapshot)
    assert copied.tasks.global_value("marker") == Value("i32", 0)
    assert copied.handle().execution.host_request.name == "sched_yield"
    assert copied.last_snapshot is None  # The notification is not replayed.
    assert copied.handle().action == "yield"
    assert copied.tasks.global_value("marker") == Value("i32", 1)
    assert copied.resume().execution.return_values == (Value("i32", 17),)
    assert copied.tasks.global_value("marker") == Value("i32", 2)


@pytest.mark.parametrize("outcome", ["stop", "failure", "timeout", "hold_continue"])
def test_snapshot_commit_is_an_explicit_external_decision(snapshot_model, outcome):
    runtime = snapshot_runtime(
        snapshot_model, commit=True, hold=outcome == "hold_continue", commit_timeout_ns=100
    )
    assert runtime.handle().action == "hold"
    assert runtime.tasks.global_value("marker") == Value("i32", 0)
    assert runtime.tasks.memory_bytes()[64:68] == (256 + 2048).to_bytes(4, "little")
    if outcome == "stop":
        assert runtime.complete_snapshot(committed=True).action == "terminate"
        assert runtime.tasks.global_value("marker") == Value("i32", 0)
        with pytest.raises(RuntimeError, match="terminated"):
            runtime.resume()
    else:
        if outcome == "failure":
            result = runtime.complete_snapshot(committed=False)
        elif outcome == "timeout":
            runtime.advance_time(100)
            result = runtime.handle()
        else:
            assert runtime.complete_snapshot(committed=True).action == "hold"
            assert runtime.host.snapshot_status["status"] == "committed_and_held"
            result = runtime.complete_snapshot(committed=True, decision="continue")
        assert result.execution.host_request.name == "sched_yield"
        assert runtime.tasks.global_value("marker") == Value("i32", 1)
        assert runtime.host.snapshot_status["status"] == (
            "completed" if outcome == "hold_continue" else "failed"
        )


def test_snapshot_stop_waits_until_the_next_suspension(snapshot_model):
    runtime = snapshot_runtime(snapshot_model, stop=True)
    assert runtime.handle().action == "terminate"
    assert runtime.tasks.global_value("marker") == Value("i32", 1)
    assert runtime.tasks.terminated == "stopped after a snapshot"


def test_snapshot_capture_and_pending_commit_survive_workspace_save(snapshot_model, tmp_path):
    runtime = snapshot_runtime(snapshot_model, commit=True, hold=True)
    runtime.handle()
    runtime.send_input(b"arrived after capture")
    assert runtime.handle().action == "hold"
    path = tmp_path / "held.pt"
    runtime.save(path)
    restored = UnkernelRuntime.load(snapshot_model, path)
    assert restored.host.stdin == b"arrived after capture"
    captured = UnkernelRuntime.from_payload(snapshot_model, restored.last_snapshot)
    assert captured.host.stdin == b""
    assert captured.tasks.global_value("marker") == Value("i32", 0)
    assert restored.complete_snapshot(committed=True).action == "hold"
    before = restored.host.payload()
    with pytest.raises(ValueError, match="already completed"):
        restored.complete_snapshot(committed=False)
    assert restored.host.payload() == before
    assert restored.complete_snapshot(committed=True, decision="stop").action == "terminate"


def test_snapshot_copy_failure_returns_minus_ebusy_without_guest_execution(
    snapshot_model, monkeypatch
):
    runtime = snapshot_runtime(snapshot_model)

    def exhausted(**kwargs):
        raise MemoryError("controlled allocation failure")

    monkeypatch.setattr(runtime, "payload", exhausted)
    failed = runtime.handle()
    assert failed.action == "snapshot_failed" and failed.reply.result == Value("i32", -16)
    assert failed.execution.steps == 0 and runtime.tasks.global_value("marker") == Value("i32", 0)
    assert runtime.host.snapshot_point is None
    assert runtime.host.snapshot_status["status"] == "failed"


def test_proc_exit_never_runs_following_guest_instructions_and_checkpoint_is_terminal(tmp_path):
    model = build("""(module
      (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
      (global $after (export "after") (mut i32) (i32.const 0))
      (func (export "main") i32.const 0 call $exit i32.const 1 global.set $after))""")
    runtime = UnkernelRuntime(KernelTasks(model))
    runtime.tasks.call("main")
    assert runtime.handle().action == "terminate"
    assert runtime.tasks.global_value("after") == Value("i32", 0)
    path = tmp_path / "terminated.pt"
    runtime.save(path)
    restored = UnkernelRuntime.load(model, path)
    assert restored.host.exit_result == {"code": 0, "kind": "halt", "reason": "halt"}
    with pytest.raises(RuntimeError, match="terminated"):
        restored.resume()


def test_complete_host_state_preserves_entropy_files_queues_and_pending_poll():
    harness = Harness(UnkernelHost(files={"foo": b"xyz"}, advance_timers=False))
    harness.memory[32:35] = b"foo"
    harness.call("path_open", [3, 0, 32, 3, 0, 0, 0, 0, 64])
    harness.put(0, 128)
    harness.put(4, 1)
    harness.call("fd_read", [4, 0, 1, 16])
    harness.call("random_get", [256, 8])
    harness.call("clock_time_get", [1, 1, 280])
    subscription(harness, 320, tag=1, value=0)
    assert harness.call("poll_oneoff", [320, 400, 1, 480]).action == "wait"
    harness.host.enqueue_input(b"queued")
    harness.host.stdout = b"undelivered"
    restored = UnkernelHost.from_payload(harness.host.payload())
    assert restored.payload() == harness.host.payload()
    assert restored.take_stdout() == b"undelivered" and restored.take_stdout() == b""
    original, expected = harness.host.plan(
        request("random_get", [512, 16]), HostMemory(bytes(harness.memory))
    )
    copied, actual = restored.plan(
        request("random_get", [512, 16]), HostMemory(bytes(harness.memory))
    )
    assert actual.writes == expected.writes and copied.random_state == original.random_state
    bad = copy.deepcopy(harness.host.payload())
    bad["state"]["fds"][4]["position"] = 100
    with pytest.raises(ValueError, match="position"):
        UnkernelHost.from_payload(bad)
    for field in ("clock", "fd", "tag"):
        bad = copy.deepcopy(harness.host.payload())
        if field == "fd":
            bad["state"]["fds"][0] = {"kind": "dir"}
        elif field == "tag":
            bad["state"]["pending_poll"]["subscriptions"][0]["tag"] = 9
        else:
            bad["state"]["monotonic_ns"] = -1
        with pytest.raises(ValueError):
            UnkernelHost.from_payload(bad)
