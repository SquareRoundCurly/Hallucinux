"""Cross-check live driver events against an independent Wasmtime recording."""

import copy
import json

import pytest
import test_kernel_host_replay as replay_fixture
import torch

from neural_vm.kernel_checkpoint import load_kernel_model
from neural_vm.kernel_driver import KernelDriver, trace_boundary
from neural_vm.kernel_driver_trace import compare_events, verify_trace
from neural_vm.kernel_host_replay import compile_replay_model, replay_reference
from neural_vm.kernel_ir import Limits


@pytest.fixture(scope="module")
def live_trace(tmp_path_factory):
    root = tmp_path_factory.mktemp("trace")
    with pytest.MonkeyPatch.context() as patch:
        source = replay_fixture.SOURCE.replace(
            "(data", '(global (export "wasm_host_irqs") i64 (i64.const 4))\n (data'
        )
        patch.setattr(replay_fixture, "SOURCE", source)
        binary, recording = replay_fixture.make_recording()
    (root / "kernel.wasm").write_bytes(binary)
    (root / "recording.json").write_text(json.dumps(recording))
    reference = replay_reference(root / "kernel.wasm", root / "recording.json")
    (root / "reference.json").write_text(json.dumps(reference))
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    events = []
    try:
        provenance = compile_replay_model(
            binary,
            recording,
            root / "model.pt",
            limits=Limits(4, 8, 4),
            memory_backend="packed",
        )
        model = load_kernel_model(root / "model.pt")
        (root / "kernel.wasm").unlink()
        driver = KernelDriver(model)
        result = driver.run(
            100,
            stdin=b"hello",
            stop_after_console=True,
            observer=lambda *event: events.append(trace_boundary(*event)),
        )
        assert result.status == "console" and result.stdout == b"ABC"
    finally:
        torch.set_num_threads(previous)
    (root / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events))
    return root, events, recording, reference, provenance


def test_independent_trace_verifies_complete_prefix_without_source(live_trace, tmp_path):
    root, *_ = live_trace
    paths = [
        root / name
        for name in ("trace.jsonl", "recording.json", "reference.json", "model.pt.provenance.json")
    ]
    report = verify_trace(*paths)
    assert report["status"] == "first_console_verified"
    assert report["memory_hashes_checked"] == 4 and report["host_calls"] == 1
    assert report["stdout_hex"] == b"ABC".hex()
    alternate = tmp_path / "other.json"
    alternate.write_text(paths[1].read_text() + "\n")
    with pytest.raises(ValueError, match="recording identity"):
        verify_trace(paths[0], alternate, *paths[2:])


@pytest.mark.parametrize(
    ("index", "key", "changed"),
    [
        (0, "model_sha256", "0" * 64),
        (0, "initialization_steps", 0),
        (1, "ram_sha256", "0" * 64),
        (2, "signature", {}),
        (2, "arguments", []),
        (2, "ram_sha256", "0" * 64),
        (2, "name", "fd_read"),
        (3, "guest_transitions", 0),
        (3, "mutable_globals", []),
        (3, "result", None),
        (3, "external_memory_writes", []),
        (3, "stdout_hex", "00"),
        (3, "host_calls", True),
        (3, "ram_sha256", "0" * 64),
    ],
)
def test_modified_live_observation_fails_comparison(live_trace, index, key, changed):
    _, events, *sources = live_trace
    broken = copy.deepcopy(events)
    broken[index][key] = changed
    with pytest.raises(ValueError, match="differs"):
        compare_events(broken, *sources)


def test_missing_host_response_or_duplicate_console_cannot_pass(live_trace):
    _, events, *sources = live_trace
    for shorter_or_longer in (events[:-1], [*events, events[-1]]):
        with pytest.raises(ValueError, match="event count"):
            compare_events(shorter_or_longer, *sources)
