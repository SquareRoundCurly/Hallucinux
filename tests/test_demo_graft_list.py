"""The demo must keep autonomous, restored and forced calls separate."""

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from neural_vm.graft import GraftedLinux, Session
from neural_vm.graft_language import CALL
from neural_vm.graft_workspace import PROMPT, WorkspaceResult


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("demo_graft_list")


class Workspace:
    def __init__(self, engine):
        self._engine = engine
        self.valid = True

    def _check(self):
        if not self.valid:
            raise RuntimeError("discarded workspace")

    def discard(self):
        self.valid = False

    def save(self, path):
        self._check()
        path.write_bytes(b"fixture snapshot")


class Guest:
    turn = GraftedLinux.turn
    invoke = GraftedLinux.invoke

    def __init__(self, demo):
        self.engine = SimpleNamespace(execute=self.execute)
        self.language = SimpleNamespace(
            generate=self.generate,
            decision=lambda chat: ("workspace", False),
            base_digest=lambda: "base",
        )
        self.sessions = []
        self.commands = []
        self.frames = [
            CALL + "echo milk bread eggs > /tmp/shopping",
            "Saved.",
            "The capital of Hungary is Budapest.",
            CALL + "echo butter >> /tmp/shopping",
            "Saved.",
            CALL + "cat /tmp/shopping",
            demo.CONTENTS,
            CALL + "cat /tmp/shopping",
            demo.CONTENTS,
        ]
        self.read = demo.CONTENTS
        self.forced = demo.CONTENTS

    def check_vm(self):
        return "frozen"

    def open(self, path):
        if path:
            assert path.read_bytes() == b"fixture snapshot"
        session = Session(Workspace(self.engine))
        self.sessions.append(session)
        return session

    def generate(self, history):
        self.language.decision(history)
        frame = self.frames.pop(0)
        if isinstance(frame, BaseException):
            raise frame
        return frame

    def execute(self, workspace, command, **kwargs):
        self.commands.append((len(self.sessions), command))
        if command == "cat /tmp/shopping":
            text = self.forced if len(self.sessions) == 3 else self.read
        else:
            text = ""
        payload = (text.replace("\n", "\r\n") + "\r\n").encode() if text else b""
        stdout = command.encode() + b"\r\n" + payload + PROMPT
        return WorkspaceResult(stdout, text, "console", 115, 0.02, 2)


def test_cli_keeps_hashes_routes_raw_frames_and_separate_restores(demo, tmp_path, monkeypatch):
    model = Guest(demo)
    bundle, ready, out = tmp_path / "toy.nvm", tmp_path / "ready.pt", tmp_path / "out"
    with ZipFile(bundle, "x") as archive:
        archive.writestr("manifest.json", json.dumps(dict(adapter_sha256="adapter")))
    ready.write_bytes(b"clean")
    monkeypatch.setattr(demo.GraftedLinux, "load", lambda *args, **kwargs: model)
    monkeypatch.setattr(demo.torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(
        sys, "argv", ["run", "--bundle", str(bundle), "--ready", str(ready), "--out", str(out)]
    )
    assert demo.main() == 0
    report = json.loads((out / "demo.json").read_text())
    assert report["complete"] and report["passed"] and report["passed_turns"] == 5
    assert report["snapshot_sha256"] == demo.digest(out / "shopping.pt")
    assert report["ready_unchanged"] and report["snapshot_unchanged"]
    assert report["adapter_sha256"] == "adapter"
    assert report["vm_after"] == "frozen"
    assert [i for i, _ in model.commands] == [1, 1, 1, 2, 3]
    assert len(model.sessions) == 3 and not model.sessions[-1].chat
    first, detour, _, _, restored = report["turns"]
    assert first["generated"][0]["text"] == CALL + first["calls"][0]["command"]
    assert detour["passed"] and not detour["exact"] and not detour["calls"]
    assert detour["answer"] == "The capital of Hungary is Budapest."
    assert first["routes"][0]["expert"] == "workspace"
    assert restored["prior_messages"] == 0 and restored["answer"] == demo.CONTENTS
    assert restored["calls"][0]["stdout_hex"] and restored["calls"][0]["valid_console"]
    assert report["verification"]["forced"] and report["verification"]["passed"]
    assert report["verification"]["prior_messages"] == 0
    with pytest.raises(FileExistsError):
        demo.main()


def test_correct_text_without_a_blind_read_cannot_pass(demo, tmp_path):
    model = Guest(demo)
    model.frames.pop(-2)
    report = {}
    demo.demonstrate(model, tmp_path, report, 2)
    assert report["verification"]["passed"]
    assert report["passed_turns"] == 4 and not report["autonomous_passed"]
    assert not report["turns"][-1]["calls"]


def test_wrong_forced_read_stays_separate_from_generated_answers(demo, tmp_path):
    model = Guest(demo)
    model.forced = "different"
    report = {}
    demo.demonstrate(model, tmp_path, report, 2)
    assert report["autonomous_passed"]
    assert not report["verification"]["passed"]
    assert report["verification"]["calls"][0]["text"] == "different"
    assert report["turns"][-1]["answer"] == demo.CONTENTS


def test_aborted_answer_preserves_bytes_and_never_repairs_the_workspace(demo, tmp_path):
    model = Guest(demo)
    model.frames[4] = ValueError("unterminated generation")
    report = {}
    demo.demonstrate(model, tmp_path, report, 2)
    append = report["turns"][2]
    assert append["calls"][0]["stdout_hex"]
    assert append["generated"][-1]["error"] == append["error"] == "unterminated generation"
    assert not report["autonomous_passed"] and "skipped" in report["verification"]
    assert len(model.commands) == 2 and len(model.sessions) == 1
    assert not (tmp_path / "shopping.pt").exists()
