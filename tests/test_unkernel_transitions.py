"""Verify the development-only Wasm counter with tiny independent executions."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import wasmtime

from neural_vm.kernel_compiler import compile_kernel_wasm
from neural_vm.kernel_reference import ReferenceSession

SPEC = importlib.util.spec_from_file_location(
    "profile_unkernel_transitions",
    Path(__file__).resolve().parents[1] / "scripts/profile_unkernel_transitions.py",
)
profile = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profile)


@pytest.mark.parametrize(
    "body",
    [
        "local.get 0 if (result i32) i32.const 11 else i32.const 12 end",
        "local.get 0 if i32.const 33 return end i32.const 22",
        "i32.const 10 local.get 0 br_if 0 drop i32.const 11",
        "block (result i32) i32.const 5 local.get 0 br_table 0 1 end i32.const 1 i32.add",
        """block loop local.get 0 i32.eqz br_if 1
           local.get 0 i32.const 1 i32.sub local.set 0 br 0 end end global.get 0""",
        "local.get 0 call $inc i32.const 0 call_indirect (type $unary)",
        "nop " * 127 + "global.get 0",  # positive multi-byte signed LEB128
    ],
)
def test_instrumented_wasmtime_matches_original_ir(body):
    source = f"""(module
        (type $unary (func (param i32) (result i32)))
        (global (mut i32) (i32.const 0))
        (func $initialize i32.const 42 global.set 0)
        (start $initialize)
        (func $inc (type $unary) local.get 0 i32.const 1 i32.add)
        (table 1 funcref) (elem (i32.const 0) $inc)
        (func (export "main") (type $unary) {body}))"""
    binary = bytes(wasmtime.wat2wasm(source))
    module = compile_kernel_wasm(binary)
    counted, _, retained, pcs = profile.instrument(binary)
    assert retained == sum(len(f.instructions) for f in module.functions)
    assert pcs == {"main": 1 + sum(len(f.instructions) + 1 for f in module.functions[:2])}
    store = wasmtime.Store()
    instance = wasmtime.Instance(store, wasmtime.Module(store.engine, counted), [])
    exports = instance.exports(store)
    counter = exports[profile.COUNTER]
    reference = ReferenceSession(module)
    total = reference.initialize().steps
    assert counter.value(store) == total
    for arg in (0, 1, 7):
        run = reference.call(parameters=[arg])
        assert run.status == "returned"
        assert exports["main"](store, arg) == run.return_values[0].signed
        total += run.steps
        assert counter.value(store) == total


def test_counter_visible_before_direct_and_indirect_imports():
    source = """(module
        (type $none (func))
        (import "test" "observe" (func $observe (type $none)))
        (global i32 (i32.const 0))
        (table 1 funcref) (elem (i32.const 0) $observe)
        (func (export "main")
          nop call $observe nop i32.const 0 call_indirect (type $none)))"""
    counted, _, retained, pcs = profile.instrument(bytes(wasmtime.wat2wasm(source)))
    assert retained == 7 and pcs["main"] == 3
    store = wasmtime.Store()
    seen = []

    def observe(caller):
        seen.append(caller.get(profile.COUNTER).value(caller))

    callback = wasmtime.Func(store, wasmtime.FuncType([], []), observe, access_caller=True)
    instance = wasmtime.Instance(store, wasmtime.Module(store.engine, counted), [callback])
    instance.exports(store)["main"](store)
    assert seen == [2, 5]
    assert instance.exports(store)[profile.COUNTER].value(store) == 6


def test_suspend_resume_discard_and_exit_pay_only_executed_stub_steps():
    # Task A switches to fresh B. B switches back to A, then B is dropped.
    # A's original switch returns only after B's switch request.
    observations = [
        ("external_input", None, 13),
        ("call", 0, 30),
        ("suspend", 0, 30),
        ("export_entry", None, 30),
        ("call", 1, 45),
        ("suspend", 1, 45),
        ("return", 0, 45),
        ("call", 2, 60),
        ("return", 2, 60),
        ("reject", 1, 60),
        ("call", 3, 80),
        ("suspend", 3, 80),
    ]
    events = [
        dict(sequence=i, kind=kind, call_id=ident, module="u", name="host", function_index=1)
        for i, (kind, ident, _) in enumerate(observations)
    ]
    counters = [n for _, _, n in observations]
    calls = profile.boundaries(events, counters)
    assert [row["host_stub_transitions"] for row in calls] == [1, 2, 4, 6]
    assert [row["guest_transitions_total"] for row in calls] == [31, 47, 64, 86]
    assert [row["guest_transitions_since_previous"] for row in calls] == [18, 16, 17, 22]
    states = [dict(globals=[i, 0], ram_sha256=f"{i:064x}") for i in range(len(events))]
    profile.attach_states(events, calls, states)
    assert calls[0]["post"] == states[2]
    assert calls[1]["post"] == states[5]
    events[2]["call_id"] = 1
    with pytest.raises(ValueError, match="unpaired"):
        profile.attach_states(events, calls, states)
    counters[-1] = 0
    with pytest.raises(ValueError, match="order or counter"):
        profile.boundaries(events, counters)


def test_oracle_source_pin_and_existing_outputs_are_protected(monkeypatch, tmp_path):
    source = profile.TRACE.read_bytes()
    pin = json.loads(profile.PIN.read_bytes())
    temporary_script = profile.profiling_script(source, pin["trace_script_sha256"])
    assert "counted.wasm" in temporary_script and profile.COUNTER in temporary_script
    with pytest.raises(ValueError, match="differs from the pinned oracle"):
        profile.profiling_script(source + b"\n", pin["trace_script_sha256"])
    output = tmp_path / "events.jsonl"
    output.write_bytes(b"keep")
    monkeypatch.setattr(sys, "argv", ["profile", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        profile.main()
    assert error.value.code == 2 and output.read_bytes() == b"keep"


def test_reference_prefix_rejects_different_count():
    fields = dict(kernel_sha256="kernel", code_section_sha256="code", retained_ir_instructions=17)
    row = dict(
        call_id=0,
        module="wasi",
        name="fd_write",
        function_index=6,
        guest_transitions_total=32,
        guest_transitions_since_previous=30,
    )
    report = dict(
        **fields,
        initialization_steps=2,
        boundaries=[row],
        milestones={"first_console": {"call_id": 0}},
    )
    reference = dict(
        **fields,
        status="first_console_verified",
        initialization={"guest_transitions": 2},
        boundaries=[row.copy()],
    )
    assert profile.verify_reference(report, reference) == 1
    reference["boundaries"][0]["guest_transitions_total"] += 1
    with pytest.raises(ValueError, match="reference call 0"):
        profile.verify_reference(report, reference)


def test_output_milestones_ignore_echoes_and_span_multiple_writes():
    chunks = [
        b"VFS: Finished mounting rootfs on nullfs\r\nRun /init as init process\r\n",
        b"NEURAL_LINUX_INIT\r\nneural-linux# uname -a\r\nLinux neural-linux 7.3\r\n",
        b"neural-linux# echo WORKSPACE_PERSIST_OK > /root/work/state\r\n",
        b"neural-linux# cat /root/work/state\r\nWORKSPACE_",
        b"PERSIST_OK\r\n42\r\nCHILD_EXEC_OK\r\nreboot: Power down\r\n",
    ]
    events = [dict(arguments=[1], reads=[{}, {"hex": chunk.hex()}]) for chunk in chunks]
    names = ["wasm_switch_to"] + ["fd_write"] * len(chunks) + ["proc_exit"]
    calls = [
        dict(name=name, sequence=i, call_id=i, guest_transitions_total=10 * i)
        for i, name in enumerate(names)
    ]
    seen = profile.milestones([{}, *events, {}], calls, b"".join(chunks))
    assert seen["first_prompt"]["call_id"] == 2
    assert seen["workspace_read"]["call_id"] == 5
    chunks[3] = b"\r\n"
    events[3]["reads"][1]["hex"] = chunks[3].hex()
    with pytest.raises(ValueError, match="expected milestones"):
        profile.milestones([{}, *events, {}], calls, b"".join(chunks))
