"""Session CLI persists state across processes and preserves explicit failure state."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from neural_vm.__main__ import main
from neural_vm.wasm_compiler import compile_wasm
from neural_vm.wasm_neural import compile_model, save_model

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "wasm"


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    folder = tmp_path_factory.mktemp("session-cli-models")
    paths = {}
    for name in ("workspace", "session_accumulator", "memory_bounds"):
        path = folder / f"{name}.pt"
        save_model(compile_model(compile_wasm((EXAMPLES / f"{name}.wasm").read_bytes())), path)
        paths[name] = path
    return paths


def invoke(monkeypatch, capsys, command, checkpoint, snapshot, *arguments):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neural-vm",
            command,
            "--checkpoint",
            str(checkpoint),
            "--session",
            str(snapshot),
            *map(str, arguments),
        ],
    )
    code = main()
    return code, json.loads(capsys.readouterr().out)


def test_accumulator_calls_reset_and_step_limit(checkpoints, tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "accumulator.session"
    model = checkpoints["session_accumulator"]
    for delta, expected in ((5, 5), (7, 12), (3, 15)):
        code, report = invoke(monkeypatch, capsys, "session-call", model, snapshot, "--args", delta)
        assert code == 0
        assert report["return_value"] == expected
        assert report["snapshot_bytes"] == snapshot.stat().st_size
    code, report = invoke(
        monkeypatch,
        capsys,
        "session-call",
        model,
        snapshot,
        "--args",
        999,
        "--max-steps",
        0,
    )
    assert code == 1 and report["status"] == "step_limit"
    code, report = invoke(monkeypatch, capsys, "session-call", model, snapshot, "--args", 0)
    assert code == 0 and report["return_value"] == 15
    code, report = invoke(monkeypatch, capsys, "session-reset", model, snapshot)
    assert code == 0 and report["action"] == "reset"
    code, report = invoke(monkeypatch, capsys, "session-call", model, snapshot, "--args", 1)
    assert code == 0 and report["return_value"] == 1


def test_guest_commands_and_reports(checkpoints, tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "workspace.session"
    model = checkpoints["workspace"]
    code, report = invoke(
        monkeypatch, capsys, "session-call", model, snapshot, "--command", "write hello"
    )
    assert code == 0 and report["return_value"] == 5
    command = tmp_path / "command.bin"
    command.write_bytes(b"append \x00\xff\n")
    code, report = invoke(
        monkeypatch, capsys, "session-call", model, snapshot, "--command-file", command
    )
    assert code == 0 and report["return_value"] == 8
    memory = tmp_path / "memory.bin"
    report_path = tmp_path / "report.json"
    code, report = invoke(
        monkeypatch,
        capsys,
        "session-call",
        model,
        snapshot,
        "--command",
        "read",
        "--memory-output",
        memory,
        "--report",
        report_path,
    )
    assert code == 0 and bytes(report["stdout_bytes"]) == b"hello\x00\xff\n"
    assert memory.read_bytes()[4096:4104] == b"hello\x00\xff\n"
    assert json.loads(report_path.read_text()) == report
    assert "memory_hex" not in report


def test_cli_trap_saves_completed_writes(checkpoints, tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "trapped.session"
    memory = tmp_path / "trapped.bin"
    code, report = invoke(
        monkeypatch,
        capsys,
        "session-call",
        checkpoints["memory_bounds"],
        snapshot,
        "--args",
        65532,
        0x12345678,
        "--memory-output",
        memory,
    )
    assert code == 1 and report["status"] == "trap"
    assert memory.read_bytes()[-4:] == bytes.fromhex("78563412")
    assert report["stdout_bytes"] == [65]
    code, report = invoke(
        monkeypatch,
        capsys,
        "session-call",
        checkpoints["memory_bounds"],
        snapshot,
        "--args",
        0,
        0,
        "--max-steps",
        0,
        "--memory-output",
        memory,
    )
    assert code == 1 and report["status"] == "step_limit"
    assert memory.read_bytes()[-4:] == bytes.fromhex("78563412")


def test_bad_request_does_not_replace_snapshot(checkpoints, tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "untouched.session"
    model = checkpoints["workspace"]
    invoke(monkeypatch, capsys, "session-call", model, snapshot, "--command", "write saved")
    before = snapshot.read_bytes()
    code, report = invoke(
        monkeypatch, capsys, "session-call", model, snapshot, "--command", "x" * 1025
    )
    assert code == 1 and report["status"] == "failed"
    assert snapshot.read_bytes() == before
    code, report = invoke(
        monkeypatch,
        capsys,
        "session-call",
        model,
        snapshot,
        "--command",
        "read",
        "--report",
        snapshot,
    )
    assert code == 1 and "paths must be different" in report["error"]
    assert snapshot.read_bytes() == before


def test_model_cannot_be_overwritten_by_session(checkpoints, monkeypatch, capsys):
    path = checkpoints["workspace"]
    before = path.read_bytes()
    code, report = invoke(monkeypatch, capsys, "session-reset", path, path)
    assert code == 1 and "paths must be different" in report["error"]
    assert path.read_bytes() == before


def test_separate_process_saved_model_and_session_without_source(tmp_path):
    source = tmp_path / "source.wasm"
    source.write_bytes((EXAMPLES / "workspace.wasm").read_bytes())
    checkpoint = tmp_path / "workspace.pt"
    snapshot = tmp_path / "workspace.session"
    save_model(compile_model(compile_wasm(source.read_bytes())), checkpoint)
    source.unlink()
    base = [
        sys.executable,
        "-m",
        "neural_vm",
        "session-call",
        "--checkpoint",
        str(checkpoint),
        "--session",
        str(snapshot),
    ]
    written = subprocess.run(
        [*base, "--command", "write persisted"], capture_output=True, check=True
    )
    assert json.loads(written.stdout)["return_value"] == 9
    read = subprocess.run([*base, "--command", "read", "--stdout"], capture_output=True, check=True)
    assert read.stdout == b"persisted"
