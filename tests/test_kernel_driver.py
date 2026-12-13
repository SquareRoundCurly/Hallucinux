"""Small real Wasm guests exercise the source-free live driver and its CLI."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import wasmtime
from test_kernel_unkernel_host import TASK_IO, build

from neural_vm import kernel_compiler, kernel_neural, kernel_reference
from neural_vm.kernel_checkpoint import load_kernel_model, save_kernel_model
from neural_vm.kernel_driver import KernelDriver, trace_boundary
from neural_vm.kernel_execution import run_kernel_state

ECHO = r"""(module
 (import "wasi_snapshot_preview1" "fd_read" (func $read (param i32 i32 i32 i32) (result i32)))
 (import "wasi_snapshot_preview1" "fd_write" (func $write (param i32 i32 i32 i32) (result i32)))
 (import "wasi_snapshot_preview1" "proc_exit" (func $exit (param i32)))
 (memory 1 1)
 (data (i32.const 0) "\20\00\00\00\01\00\00\00")
 (global (export "wasm_host_irqs") i64 (i64.const 64))
 (func $init i32.const 64 i32.const 8 i32.store)
 (start $init)
 (func $echo
   i32.const 0 i32.const 0 i32.const 1 i32.const 16 call $read if unreachable end
   i32.const 1 i32.const 0 i32.const 1 i32.const 20 call $write if unreachable end)
 (func (export "_start")
   i32.const 64 i32.load i32.const 10 i32.ne if unreachable end
   call $echo call $echo i32.const 0 call $exit unreachable))"""


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("backend", ["byte", "packed"])
def test_split_boot_reads_input_after_initializer_and_stops_before_next_step(
    backend, tmp_path, monkeypatch
):
    model = build(ECHO, backend)
    save_kernel_model(model, tmp_path / "model.pt")

    def forbidden(*args, **kwargs):
        raise AssertionError("source construction or reference execution after save")

    for module, name in (
        (kernel_compiler, "compile_kernel_wasm"),
        (kernel_neural, "compile_kernel_model"),
        (kernel_reference, "step"),
        (wasmtime, "Module"),
        (wasmtime, "Instance"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    model = load_kernel_model(tmp_path / "model.pt")
    driver = KernelDriver(model)
    path = tmp_path / "boot.pt"
    assert driver.run(1, stdin=b"X").status == "step_limit"
    assert driver.phase == "initialization"
    assert driver.runtime.host.stdin == b""
    driver.save(path)
    budgets = []

    def runner(model, state, budget):
        budgets.append(budget)
        return run_kernel_state(model, state, budget)

    driver = KernelDriver.load(model, path, runner=runner)
    trace, progress, delivered = [], [], []

    def observe(*event):
        trace.append(trace_boundary(*event))

    result = driver.run(
        1000,
        stdin=b"Y",
        stop_after_console=True,
        chunk_size=3,
        progress=progress.append,
        observer=observe,
        on_stdout=delivered.append,
    )
    assert result.status == "console" and result.stdout == b"X"
    assert delivered == [b"X"] and driver.runtime.host.stdin == b"Y"
    assert result.steps + 1 == driver.guest_transitions and result.host_calls == 2
    assert max(budgets) == 3 and driver.initialization_steps == 4
    assert progress[-1]["event"] == "host" and progress[-1]["name"] == "fd_write"
    assert progress[-1]["guest_status"] == "running"
    assert [event["stage"] for event in trace] == [
        "initialized",
        "entry_ready",
        "before_host",
        "after_host",
        "before_host",
        "after_host",
    ]
    expected = bytearray(65536)
    expected[0], expected[4] = 32, 1
    for event, irq in zip(trace[:2], [8, 10], strict=True):
        expected[64] = irq
        assert event["ram_sha256"] == hashlib.sha256(expected).hexdigest()
    assert trace[2]["name"] == "fd_read" and trace[2]["call_id"] == 0
    assert trace[3]["external_memory_writes"][0] == {"address": 32, "length": 1, "hex": "58"}
    assert trace[-1]["call_id"] == 1 and trace[-1]["stdout_hex"] == "58"
    assert (
        trace[-1]["ram_sha256"] == hashlib.sha256(driver.runtime.tasks.memory_bytes()).hexdigest()
    )
    driver.save(path)
    restored = KernelDriver.load(model, path)
    assert restored.runtime.take_stdout() == b""
    second = restored.run(1000)
    assert second.stdout == b"Y" and second.status == "terminate"
    assert second.host_calls == 3 and restored.host_calls == 5
    assert restored.runtime.host.exit_result["code"] == 0
    assert restored.guest_transitions == driver.guest_transitions + second.steps
    restored.save(path)
    ended = KernelDriver.load(model, path)
    assert ended.run(10).steps == 0 and ended.run(10).stdout == b""
    with pytest.raises(RuntimeError, match="finished"):
        ended.run(1000, stdin=b"more")


def test_full_task_and_poll_resume_counts_only_resolved_calls(tmp_path):
    model = build(TASK_IO.replace('(export "main")', '(export "_start")'), "packed")
    driver = KernelDriver(model)
    wait = driver.run(500)
    assert wait.status == "wait" and wait.host_calls == 1
    assert driver.runtime.tasks.parked_tasks == (11,)
    path = tmp_path / "poll.pt"
    driver.save(path)
    driver = KernelDriver.load(model, path)
    again = driver.run(10)
    assert again.status == "wait" and again.host_calls == again.steps == 0
    one = driver.run(500, stdin=b"Z", stop_after_console=True)
    assert one.status == "console" and one.stdout == b"Z"
    assert driver.host_calls == 4
    driver.save(path)
    driver = KernelDriver.load(model, path)
    final = driver.run(100)
    assert final.status == "returned" and final.stdout == b""
    assert driver.runtime.tasks.parked_tasks == ()
    assert driver.host_calls == 5


def test_console_suffix_can_span_writes_and_resume_without_repeating(tmp_path):
    model = build(ECHO)
    driver = KernelDriver(model)
    for bad in (b"", "XY", False):
        with pytest.raises(ValueError, match="nonempty bytes"):
            driver.run(100, stop_on_suffix=bad)
    with pytest.raises(ValueError, match="single console"):
        driver.run(100, stop_after_console=True, stop_on_suffix=b"X")
    result = driver.run(1000, stdin=b"XY", stop_on_suffix=b"XY", chunk_size=3)
    assert (result.status, result.stdout, result.host_calls) == ("console", b"XY", 4)
    path = tmp_path / "prompt.pt"
    driver.save(path)
    restored = KernelDriver.load(model, path)
    done = restored.run(1000, stop_on_suffix=b"XY")
    assert done.status == "terminate" and done.stdout == b""
    mismatch = KernelDriver(model).run(1000, stdin=b"XY", stop_on_suffix=b"XZ")
    assert mismatch.status == "terminate" and mismatch.stdout == b"XY"


def test_exact_budget_consumes_host_request_without_next_guest_step():
    model = build(ECHO)
    continuous = KernelDriver(model)
    initial = continuous.run(1000, stdin=b"AB", stop_after_console=True)
    split = KernelDriver(model)
    assert split.run(0, stdin=b"AB").steps == 0
    first = split.run(initial.steps)
    assert first.steps == initial.steps and first.status == "step_limit" and first.stdout == b"A"
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            continuous.runtime.tasks.state.tensors(),
            split.runtime.tasks.state.tensors(),
            strict=True,
        )
    )
    assert split.run(1000).stdout == b"B"


def test_invalid_snapshot_phase_model_and_early_trap(tmp_path):
    model = build(ECHO)
    driver = KernelDriver(model)
    for budget in (-1, True):
        with pytest.raises(ValueError):
            driver.run(budget)
    assert driver.run(1000).status == "trap"
    assert driver.summary()["error"] == "unreachable"
    path = tmp_path / "fault.pt"
    driver.save(path)
    assert KernelDriver.load(model, path).run(100).status == "trap"
    other = build(ECHO.replace("i32.const 10", "i32.const 11"))
    with pytest.raises(ValueError, match="different model"):
        KernelDriver.load(other, path)
    payload = torch.load(path, weights_only=True)
    payload["phase"] = "entry_ready"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="counters or phase"):
        KernelDriver.load(model, path)


def test_cli_preserves_newline_and_resume_does_not_repeat_stdout(tmp_path):
    path = tmp_path / "model.pt"
    workspace = tmp_path / "workspace.pt"
    report = tmp_path / "report.json"
    trace = tmp_path / "trace.jsonl"
    save_kernel_model(build(ECHO), path)
    command = [
        sys.executable,
        str(Path(__file__).parents[1] / "scripts/run_neural_unkernel.py"),
        str(path),
        "--max-steps",
        "500",
        "--save",
        str(workspace),
        "--report",
        str(report),
    ]
    first = subprocess.run(
        [*command, "--command", "Q", "--stop-after-console", "--trace", str(trace)],
        capture_output=True,
        check=True,
    )
    assert first.stdout == b"Q"
    assert json.loads(report.read_text())["status"] == "console"
    assert json.loads(trace.read_text().splitlines()[-1])["stdout_hex"] == "51"
    final = subprocess.run([*command, "--resume", str(workspace)], capture_output=True, check=True)
    assert final.stdout == b"\n"
    status = json.loads(report.read_text())
    assert status["status"] == "terminate" and status["host_calls"] == 5
