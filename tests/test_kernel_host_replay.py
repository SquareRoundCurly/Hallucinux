"""Independent Wasmtime host recordings verify replay without guest-state injection."""

import copy
import json

import pytest
import wasmtime

from neural_vm.kernel_host_replay import (
    ReplayMismatch,
    checked_patches,
    code_section_sha256,
    recorded_value,
    replay_reference,
    replay_reference_bytes,
    sha256,
)
from neural_vm.kernel_ir import Limits, Value

SOURCE = """(module
 (import "env" "memory" (memory 16))
 (import "wasi_snapshot_preview1" "fd_write"
   (func $write (param i32 i32 i32 i32) (result i32)))
 (global $g (export "g") (mut i64) (i64.const 0))
 (data (i32.const 64) "ABC")
 (func $init
   i32.const 0 i32.const 90 i32.store8
   i64.const 9007199254740993 global.set $g)
 (start $init)
 (func (export "_start")
   i32.const 8 i32.const 64 i32.store
   i32.const 12 i32.const 3 i32.store
   i32.const 4 i32.load i32.const 2 i32.ne
   if unreachable end
   i32.const 1 i32.const 8 i32.const 1 i32.const 16 call $write drop))"""


@pytest.fixture
def native_recording():
    return make_recording()


def make_recording(*, preamble=False):
    source = SOURCE
    if preamble:
        source = source.replace(
            "(global $g",
            '(import "env" "prepare" (func $prepare (param i32) (result i64)))\n(global $g',
        ).replace(
            "  i32.const 8 i32.const 64",
            """  i32.const 32 call $prepare global.set $g
            i32.const 32 i32.load8_u i32.const 81 i32.ne if unreachable end
            i32.const 8 i32.const 64""",
        )
    binary = bytes(wasmtime.wat2wasm(source))
    store = wasmtime.Store()
    memory = wasmtime.Memory(store, wasmtime.MemoryType(wasmtime.Limits(16, 16)))
    calls = []

    def mutable_globals():
        return [{"index": 0, "value": {"i64": str(exports["g"].value(store))}}]

    def prepare(address):
        before = bytes(memory.read(store))
        memory.write(store, b"Q", address)
        calls.append(
            {
                "call_id": 0,
                "function_index": 1,
                "module": "env",
                "name": "prepare",
                "signature": {"parameters": ["i32"], "results": ["i64"]},
                "arguments": [address],
                "pre_ram_sha256": sha256(before),
                "pre_globals": mutable_globals(),
                "request_reads": [],
                "external_memory_writes": [{"address": address, "length": 1, "hex": "51"}],
                "post_ram_sha256": sha256(bytes(memory.read(store))),
                "post_globals": mutable_globals(),
                "result": {"i64": str(2**53 + 7)},
            }
        )
        return 2**53 + 7

    def write(fd, vectors, count, written):
        before = bytes(memory.read(store))
        assert (fd, vectors, count, written) == (1, 8, 1, 16)
        iovec = before[vectors : vectors + count * 8]
        address = int.from_bytes(iovec[:4], "little")
        length = int.from_bytes(iovec[4:], "little")
        globals_before = mutable_globals()
        payload = length.to_bytes(4, "little")
        memory.write(store, payload, written)
        calls.append(
            {
                "call_id": len(calls),
                "function_index": 0,
                "module": "wasi_snapshot_preview1",
                "name": "fd_write",
                "signature": {"parameters": ["i32"] * 4, "results": ["i32"]},
                "arguments": [fd, vectors, count, written],
                "pre_ram_sha256": sha256(before),
                "pre_globals": globals_before,
                "request_reads": [
                    {"address": vectors, "length": len(iovec), "hex": iovec.hex()},
                    {
                        "address": address,
                        "length": length,
                        "hex": before[address : address + length].hex(),
                    },
                ],
                "external_memory_writes": [{"address": written, "length": 4, "hex": payload.hex()}],
                "post_ram_sha256": sha256(bytes(memory.read(store))),
                "post_globals": mutable_globals(),
                "result": 0,
            }
        )
        return 0

    callback = wasmtime.Func(
        store,
        wasmtime.FuncType([wasmtime.ValType.i32()] * 4, [wasmtime.ValType.i32()]),
        write,
    )
    imports = [memory, callback]
    if preamble:
        imports.append(
            wasmtime.Func(
                store,
                wasmtime.FuncType([wasmtime.ValType.i32()], [wasmtime.ValType.i64()]),
                prepare,
            )
        )
    exports = wasmtime.Instance(store, wasmtime.Module(store.engine, binary), imports).exports(
        store
    )
    initial = bytes(memory.read(store))
    initial_globals = mutable_globals()
    memory.write(store, b"\x02\0\0\0", 4)
    exports["_start"](store)
    return binary, {
        "schema": "neural-vm.host-replay.v1",
        "kernel_sha256": sha256(binary),
        "instrumentation": {"code_section_sha256": code_section_sha256(binary)},
        "memory_mib": 1,
        "initialization": {
            "module_start_function": 1 + int(preamble),
            "module_start_already_executed_in_image": True,
            "image": "a-missing-image-that-must-never-be-opened.bin",
            "image_sha256": sha256(initial),
            "mutable_globals": initial_globals,
        },
        "external_initialization": {
            "memory_writes": [{"address": 4, "length": 4, "hex": "02000000"}]
        },
        "entry": {"export": "_start", "function_index": 2 + int(preamble), "arguments": []},
        "calls": calls,
        "first_console": {"call_id": int(preamble), "bytes_hex": b"ABC".hex()},
    }


def test_reference_replays_only_external_patches_and_exact_native_boundaries(native_recording):
    binary, recording = native_recording
    original = copy.deepcopy(recording)
    progress = []
    report = replay_reference_bytes(binary, recording, progress=progress.append)
    assert recording == original
    assert report["status"] == "first_console_verified"
    assert report["stdout_hex"] == b"ABC".hex() and report["stderr_hex"] == ""
    assert report["oracle_ram_images_loaded"] is False
    assert report["initialization"]["module_start_executed"]
    assert report["initialization"]["guest_transitions"] > 0
    assert report["initialization"]["mutable_globals"][0]["bits"] == str(2**53 + 1)
    counts = report["counts"]
    assert counts["opcodes"]["host.call"] == counts["host_response_transitions"] == 1
    assert counts["max_call_depth"] == 2 and counts["max_locals_per_frame"] == 4
    assert counts["total_transitions"] == counts["guest_transitions"] + 1
    assert counts["guest_transitions"] == sum(counts["opcodes"].values())
    boundary = report["boundaries"][0]
    assert boundary["pre"]["status"] == "host_request"
    assert boundary["post"]["status"] == "running"
    assert boundary["post"]["external_writes"][0]["before_sha256"] == sha256(bytes(4))
    assert boundary["pre"]["ram_sha256"] == recording["calls"][0]["pre_ram_sha256"]
    assert boundary["post"]["ram_sha256"] == recording["calls"][0]["post_ram_sha256"]
    assert boundary["pre"]["frames"][-1]["function_index"] == 0
    assert progress[-1]["event"] == "host_boundary_verified"


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("kernel_sha256",), "0" * 64, "kernel SHA-256"),
        (("instrumentation", "code_section_sha256"), "0" * 64, "code-section pin"),
        (("initialization", "image_sha256"), "0" * 64, "module start RAM hash"),
        (("initialization", "module_start_function"), 2, "start function"),
        (("calls", 0, "arguments", 0), 2, "ABI argument bits"),
        (("calls", 0, "signature", "results"), ["i64"], "signature mismatch"),
        (("calls", 0, "request_reads", 1, "hex"), "000000", "requested input bytes"),
        (("calls", 0, "pre_ram_sha256"), "0" * 64, "pre-response RAM hash"),
        (("calls", 0, "post_ram_sha256"), "0" * 64, "post-response RAM hash"),
        (("calls", 0, "pre_globals", 0, "value"), {"i64": "0"}, "global 0 differs"),
        (("calls", 0, "post_globals"), [], "mutable-global coverage"),
        (("calls", 0, "external_memory_writes", 0, "length"), 5, "patch length mismatch"),
        (("first_console", "bytes_hex"), "00", "actual console bytes"),
    ],
)
def test_replay_rejects_mismatched_independent_evidence(native_recording, path, value, message):
    binary, recording = native_recording
    parent = recording
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    with pytest.raises(ReplayMismatch, match=message):
        replay_reference_bytes(binary, recording)


def test_external_input_is_required_and_guest_budget_failures_keep_partial_counts(native_recording):
    binary, recording = native_recording
    with pytest.raises(ReplayMismatch, match="transition budget") as failed:
        replay_reference_bytes(binary, recording, max_steps=2)
    assert failed.value.report["counts"]["guest_transitions"] == 2
    recording["external_initialization"]["memory_writes"] = []
    with pytest.raises(ReplayMismatch, match="got trap/unreachable"):
        replay_reference_bytes(binary, recording)


def test_insufficient_resource_capacity_is_reported_as_resource_limit(native_recording):
    binary, recording = native_recording
    with pytest.raises(ReplayMismatch, match="resource_limit/call_depth"):
        replay_reference_bytes(binary, recording, limits=Limits(call_depth=1))


def test_path_replay_binds_source_manifest_without_opening_initial_ram(native_recording, tmp_path):
    binary, recording = native_recording
    kernel, trace, manifest = (
        tmp_path / name for name in ("x.wasm", "trace.json", "manifest.json")
    )
    kernel.write_bytes(binary)
    trace.write_text(json.dumps(recording))
    manifest.write_text(
        json.dumps(
            {
                "artifacts": {"x.wasm": {"sha256": sha256(binary)}},
                "unkernel_source": "source-pin",
                "linux_base": "linux-pin",
                "llvm_base": "compiler-pin",
                "configuration": {"cpus": 1},
            }
        )
    )
    report = replay_reference(kernel, trace, manifest_path=manifest)
    assert report["source_manifest"]["unkernel_source"] == "source-pin"
    assert report["source_manifest"]["sha256"] == sha256(manifest.read_bytes())
    assert report["recording_sha256"] == sha256(trace.read_bytes())


@pytest.mark.parametrize("encoded", [True, 1.0, "1", {"i64": 1}, {"i32": "1"}])
def test_typed_recorded_values_reject_implicit_host_casts(encoded):
    with pytest.raises(ReplayMismatch):
        recorded_value("i64", encoded)


def test_typed_bits_and_external_patch_bounds_are_exact():
    assert recorded_value("i64", {"i64": "18446744073709551615"}) == Value("i64", -1)
    assert recorded_value("f64", {"f64": "9221120237041090561"}).bits == 0x7FF8000000000001
    with pytest.raises(ReplayMismatch, match="out of bounds"):
        checked_patches(bytes(3), [{"address": 3, "length": 1, "hex": "00"}], "test")


def test_source_free_neural_replay_matches_all_native_boundary_checks(
    native_recording, tmp_path, monkeypatch
):
    import torch

    from neural_vm import kernel_compiler, kernel_host_replay, kernel_neural, kernel_reference
    from neural_vm.kernel_checkpoint import load_kernel_model
    from neural_vm.kernel_execution import load_kernel_session

    torch.set_num_threads(1)
    binary, recording = native_recording
    checkpoint = tmp_path / "model.pt"
    trace = tmp_path / "recording.json"
    trace.write_text(json.dumps(recording))
    provenance = kernel_host_replay.compile_replay_model(
        binary,
        recording,
        checkpoint,
        limits=Limits(4, 8, 4),
        memory_schedule="conditional",
        memory_backend="packed",
        table_storage="packed",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("source/compiler/reference executor used during neural replay")

    monkeypatch.setattr(kernel_compiler, "compile_kernel_wasm", forbidden)
    monkeypatch.setattr(kernel_reference, "initial_state", forbidden)
    monkeypatch.setattr(kernel_reference, "step", forbidden)
    monkeypatch.setattr(kernel_reference, "resume_host", forbidden)
    monkeypatch.setattr(kernel_neural, "compile_kernel_model", forbidden)
    snapshot = tmp_path / "suspended.pt"
    progress = []
    report = kernel_host_replay.replay_neural(
        checkpoint,
        trace,
        max_steps=100,
        snapshot_path=snapshot,
        progress=progress.append,
        progress_interval=3,
    )
    assert report["status"] == "first_console_verified"
    assert report["first_console"]["utf8"] == "ABC"
    assert report["model_sha256"] == provenance["model_sha256"]
    assert not report["source_wasm_opened"]
    assert not report["oracle_ram_images_loaded"]
    assert not report["reference_execution_used"]
    assert report["counts"]["host_response_transitions"] == 1
    chunks = [event for event in progress if event["event"] == "neural_guest_progress"]
    assert len(chunks) > 1 and all(0 < event["chunk_transitions"] <= 3 for event in chunks)
    assert all(event["entry_transitions_per_second"] > 0 for event in chunks)
    assert report["entry_seconds"] > 0
    assert report["boundaries"][0]["pre"]["ram_sha256"] == recording["calls"][0]["pre_ram_sha256"]
    restored = load_kernel_model(checkpoint)
    session = load_kernel_session(restored, snapshot)
    assert session.resume(max_steps=10).status == "returned"
    partial = kernel_host_replay.replay_neural(checkpoint, trace, max_steps=2)
    assert partial["status"] == "step_limit" and partial["phase"] == "module_start"
    assert partial["counts"]["guest_transitions"] == 2
    partial = kernel_host_replay.replay_neural(checkpoint, trace, max_steps=9)
    assert partial["status"] == "step_limit" and partial["phase"] == "entry"


def test_neural_replay_resumes_initializer_entry_and_exact_host_response(tmp_path, monkeypatch):
    import torch

    from neural_vm.kernel_checkpoint import load_kernel_model
    from neural_vm.kernel_execution import KernelSession, load_kernel_session, run_kernel_state
    from neural_vm.kernel_host_replay import compile_replay_model, replay_neural

    torch.set_num_threads(1)
    binary, recording = make_recording(preamble=True)
    trace, model_path = tmp_path / "trace.json", tmp_path / "model.pt"
    trace.write_text(json.dumps(recording))
    compile_replay_model(
        binary, recording, model_path, limits=Limits(4, 8, 4), memory_backend="packed"
    )
    final_path = tmp_path / "continuous.pt"
    full = replay_neural(model_path, trace, max_steps=100, snapshot_path=final_path)
    assert full["status"] == "first_console_verified"
    initial_count = full["initialization"]["guest_transitions"]
    first = full["boundaries"][0]["guest_transitions_total"]
    total = full["counts"]["guest_transitions"]

    def forbid(*args, **kwargs):
        raise AssertionError("a prior call or initialization was replayed")

    observed_steps = []

    def runner(model, state, max_steps):
        result = run_kernel_state(model, state, max_steps)
        observed_steps.append(result.steps)
        return result

    # End mid-initializer, just before entry, after the exact host response,
    # and within the subsequent guest code. The last run consumes only the tail.
    responses = []
    original = KernelSession.resume_host

    def track(session, response, **kwargs):
        responses.append(response)
        return original(session, response, **kwargs)

    monkeypatch.setattr(KernelSession, "resume_host", track)
    previous = {}
    start = 0
    for end in (2, initial_count, first, first + 2, total):
        snapshot = tmp_path / f"step-{end}.pt"
        path = tmp_path / f"report-{end}.json"
        observed_steps.clear()
        report = replay_neural(
            model_path,
            trace,
            runner=runner,
            progress_interval=3,
            max_steps=end - start,
            snapshot_path=snapshot,
            **previous,
        )
        assert sum(observed_steps) == end - start
        assert report["counts"]["guest_transitions"] == end
        assert report["boundaries"] == full["boundaries"][: len(responses)]
        assert report["counts"]["host_response_transitions"] == len(responses)
        if end == first:
            assert report["next_call_id"] == 1
            assert report["final_state"]["operands"] == [{"kind": "i64", "bits": str(2**53 + 7)}]
        if end < total:
            assert report["status"] == "step_limit"
            assert report["cursor_sha256"] and report["snapshot_sha256"]
        path.write_text(json.dumps(report))
        previous = {"resume_report_path": path, "resume_snapshot_path": snapshot}
        start = end
        monkeypatch.setattr(KernelSession, "initialize", forbid)
        if end >= initial_count:
            monkeypatch.setattr(KernelSession, "call", forbid)
            monkeypatch.setattr(KernelSession, "apply_external_inputs", forbid)
    assert responses == [Value("i64", 2**53 + 7), Value("i32", 0)]
    assert report["stdout_hex"] == b"ABC".hex() and report["stderr_hex"] == ""
    assert report["status"] == "first_console_verified"
    assert report["counts"] == full["counts"]
    assert report["final_state"] == full["final_state"]
    restored = load_kernel_model(model_path)
    continuous = load_kernel_session(restored, final_path)
    resumed = load_kernel_session(restored, snapshot)
    for left, right in zip(continuous.state.tensors(), resumed.state.tensors(), strict=True):
        assert torch.equal(left, right)
    with pytest.raises(ReplayMismatch, match="budget-suspended"):
        replay_neural(model_path, trace, **previous)


def test_neural_replay_rejects_mismatched_cursors_before_execution(tmp_path):
    import torch

    from neural_vm.kernel_host_replay import compile_replay_model, replay_neural

    torch.set_num_threads(1)
    binary, recording = make_recording(preamble=True)
    model_path, trace = tmp_path / "model.pt", tmp_path / "trace.json"
    trace.write_text(json.dumps(recording))
    compile_replay_model(
        binary, recording, model_path, limits=Limits(4, 8, 4), memory_backend="packed"
    )
    snapshot, cursor = tmp_path / "resume.pt", tmp_path / "report.json"
    report = replay_neural(model_path, trace, max_steps=12, snapshot_path=snapshot)
    assert report["next_call_id"] == 1

    def forbid(*args):
        raise AssertionError("runner was called before cursor validation")

    def resume(**kwargs):
        return replay_neural(
            model_path,
            trace,
            runner=forbid,
            resume_report_path=cursor,
            resume_snapshot_path=snapshot,
            **kwargs,
        )

    with pytest.raises(ReplayMismatch, match="both a report and a snapshot"):
        replay_neural(model_path, trace, runner=forbid, resume_report_path=cursor)
    for field, value in (
        ("next_call_id", 0),
        ("phase", "module_start"),
        ("boundaries", []),
        ("final_state", {}),
        ("counts", {}),
    ):
        cursor.write_text(json.dumps({**report, field: value}))
        with pytest.raises(ReplayMismatch, match="cursor differs"):
            resume()
    unsigned = dict(report)
    del unsigned["cursor_sha256"]
    cursor.write_text(json.dumps(unsigned))
    with pytest.raises(ReplayMismatch, match="unlinked replay"):
        resume()
    cursor.write_text(json.dumps(report))
    with pytest.raises(ReplayMismatch, match="distinct snapshot"):
        resume(snapshot_path=snapshot)
    trace.write_text(json.dumps({**recording, "entry": {}}))
    with pytest.raises(ReplayMismatch, match="recording differs"):
        resume()
    trace.write_text(json.dumps(recording))
    # A different valid raw state from the very same model must not be accepted.
    replay_neural(model_path, trace, max_steps=13, snapshot_path=snapshot)
    with pytest.raises(ReplayMismatch, match="snapshot differs"):
        resume()
