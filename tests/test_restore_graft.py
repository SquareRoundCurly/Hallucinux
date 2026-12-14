"""Verify adapter archival and restoration with tiny frozen inputs."""

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import torch

from neural_vm import graft
from neural_vm import graft_bundle as bundle
from neural_vm import graft_python_pins as micro
from neural_vm.graft import VM, check_identity
from neural_vm.graft_language import digest
from neural_vm.graft_router import ROUTES


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("archive_graft_computation"), importlib.import_module(
        "restore_graft"
    )


@pytest.fixture
def package(monkeypatch, tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    model = base / "model.safetensors"
    model.write_bytes(b"frozen Qwen")
    kernel = tmp_path / "compact.pt"
    kernel.write_bytes(b"frozen Linux")
    monkeypatch.setattr(bundle.qwen, "FILES", {model.name: digest(model)})
    monkeypatch.setattr(bundle.qwen, "SIZES", {model.name: model.stat().st_size})
    monkeypatch.setattr(bundle, "KERNEL_SHA256", digest(kernel))
    monkeypatch.setattr(bundle, "KERNEL_SIZE", kernel.stat().st_size)
    weights = dict(
        format=bundle.qwen.ROUTED,
        kernel=VM,
        revision=bundle.qwen.REVISION,
        rank=1,
        layers=1,
        mode="gated",
        routes=ROUTES,
        router={"gate": torch.ones(1)},
        weights={"layer": torch.ones(1)},
    )
    source = tmp_path / "package"
    source.mkdir()
    (source / "private.pt").write_bytes(b"session")
    path = source / "linux-0.5b.nvm"
    bundle.write_bundle(path, base, kernel, weights)
    with ZipFile(path) as archive:
        (source / "adapter.pt").write_bytes(archive.read("adapter.pt"))
        manifest = json.loads(archive.read("manifest.json"))
    record = dict(
        mode="gated",
        vm=VM,
        inputs={"workspace": "0" * 64, "gate": "1" * 64},
        base_cpu="2" * 64,
        bundle_bytes=path.stat().st_size,
        bundle_sha256=digest(path),
        **manifest,
    )
    (source / "bundle.json").write_text(json.dumps(record))
    return source, base, kernel


@pytest.fixture
def python_guest(scripts, package, monkeypatch, tmp_path):
    source, _, _ = package
    script = importlib.import_module("package_graft_python")
    parent = source / "adapter.pt"
    monkeypatch.setattr(script, "PARENT", parent)
    monkeypatch.setattr(script, "PARENT_SHA256", digest(parent))
    monkeypatch.setattr(
        script, "load_decoder", Mock(return_value=Mock(base_digest=lambda: "b" * 64))
    )
    kernel = tmp_path / "micro.pt"
    kernel.write_bytes(b"frozen Linux + MicroPython")
    monkeypatch.setattr(micro, "KERNEL_SHA256", digest(kernel))
    monkeypatch.setattr(micro, "KERNEL_SIZE", kernel.stat().st_size)
    monkeypatch.setattr(micro, "VM", "a" * 64)
    return script, kernel


def test_python_bundle_rebinds_only_the_guest_and_restores_exactly(python_guest, package, tmp_path):
    script, kernel = python_guest
    source, base, legacy_kernel = package
    out = tmp_path / "goal014"
    record = script.package(out, base, kernel)
    path = out / "linux-0.5b.nvm"
    assert record["inputs"] == {"parent": digest(source / "adapter.pt")}
    assert record["vm"] == micro.VM
    assert record["kernel_sha256"] == digest(kernel)
    parent = torch.load(source / "adapter.pt", weights_only=True)
    with bundle.open_bundle(path) as (_, frozen, adapter):
        assert frozen.read_bytes() == kernel.read_bytes()
        assert adapter == dict(parent, kernel=micro.VM)
        check_identity(adapter, vm=micro.VM)
        with pytest.raises(ValueError, match="identity"):
            check_identity(adapter)
    with pytest.raises(ValueError, match="unsupported Linux identity"):
        bundle.kernel_spec(micro.VM, use_qwen=False)
    restored = tmp_path / "restored.nvm"
    with pytest.raises(ValueError, match="truncated compact.pt"):
        bundle.restore_bundle(restored, base, legacy_kernel, out)
    assert not restored.exists()
    bundle.restore_bundle(restored, base, kernel, out)
    assert restored.read_bytes() == path.read_bytes()
    with pytest.raises(FileExistsError):
        script.package(out, base, kernel)


def test_python_bundle_rejects_mismatched_adapter_even_with_correct_digest(
    python_guest, package, tmp_path
):
    _, kernel = python_guest
    source, base, _ = package
    adapter = source / "adapter.pt"
    path = tmp_path / "mismatched.nvm"
    # Simulate a mis-packaged Goal 013 adapter with the new guest.
    with ZipFile(path, "w") as archive:
        archive.write(base / "model.safetensors", "base/model.safetensors")
        archive.write(kernel, "compact.pt")
        archive.write(adapter, "adapter.pt")
        archive.writestr(
            "manifest.json", bundle._manifest(digest(adapter), use_qwen=True, vm=micro.VM)
        )
    with pytest.raises(ValueError, match="adapter does not match bundle kernel"):
        with bundle.open_bundle(path):
            pytest.fail("accepted mismatched adapter")


@pytest.mark.parametrize("with_python", [True, False])
def test_loader_selects_the_matching_shell_and_checks_the_frozen_kernel(
    python_guest, package, tmp_path, monkeypatch, with_python
):
    source, base, _ = package
    script, kernel = python_guest
    if with_python:
        source = tmp_path / "goal014"
        script.package(source, base, kernel)
    expected = micro if with_python else bundle
    engine = Mock()
    monkeypatch.setattr(graft, "load_kernel_model", Mock(return_value=torch.nn.Identity()))
    monkeypatch.setattr(graft, "model_fingerprint", Mock(return_value=expected.VM))
    monkeypatch.setattr(graft, "WorkspaceEngine", engine)
    monkeypatch.setattr(graft, "Language", Mock(return_value=torch.nn.Identity()))
    monkeypatch.setattr(graft, "restore_language", lambda language, adapter: language)
    model = graft.GraftedLinux.load(source / "linux-0.5b.nvm")
    engine.assert_called_once_with(model.kernel, expected.READY)
    assert model.check_vm() == expected.VM
    graft.model_fingerprint.return_value = VM if with_python else micro.VM
    with pytest.raises(ValueError, match="frozen Linux identity"):
        model.check_vm()


def test_rebind_trained_qwen_and_gate_checks_source_digests(python_guest, tmp_path):
    script, _ = python_guest
    workspace, gate = tmp_path / "workspace", tmp_path / "gate"
    workspace.mkdir()
    gate.mkdir()
    w, g = workspace / "adapter.pt", gate / "router.pt"
    revision = bundle.qwen.REVISION
    head = dict(format=bundle.qwen.FORMAT, revision=revision, kernel=VM, rank=2, layers=3)
    torch.save(dict(**head, weights={"layer": torch.tensor([2])}), w)
    torch.save(dict(routes=ROUTES, weights={"gate": torch.tensor([3])}), g)
    (workspace / "training.json").write_text(
        json.dumps(
            dict(
                **head,
                base_before="x",
                base_after="x",
                vm_before=VM,
                vm_after=VM,
                adapter_sha256=digest(w),
            )
        )
    )
    (gate / "training.json").write_text(
        json.dumps(dict(revision=revision, routes=ROUTES, sha256=digest(g)))
    )
    adapter, inputs = script.rebind(workspace, gate)
    assert inputs == dict(parent=digest(script.PARENT), workspace=digest(w), gate=digest(g))
    assert adapter["rank"] == 2 and adapter["layers"] == 3
    assert adapter["weights"]["layer"].item() == 2
    assert adapter["router"]["gate"].item() == 3
    g.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint identity mismatch"):
        script.rebind(workspace, gate)
    script.PARENT.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Goal 013 adapter digest mismatch"):
        script.rebind()


def test_archive_and_restore_goal013_without_publishing_a_guest_session(
    scripts, package, tmp_path, monkeypatch
):
    archive, restore = scripts
    source, base, kernel = package
    root = tmp_path / "models"
    selected = root / "goal-013/selected"
    assert archive.SELECTED == restore.CHECKPOINTS / "goal-013/selected"
    monkeypatch.setattr(archive, "SELECTED", selected)
    monkeypatch.setattr(restore, "CHECKPOINTS", root)
    options = ["--base", str(base), "--kernel", str(kernel)]
    monkeypatch.setattr(sys, "argv", ["archive", str(source), *options])
    archive.main()
    assert {file.name for file in selected.iterdir()} == {"adapter.pt", "bundle.json"}
    assert (selected / "adapter.pt").read_bytes() == (source / "adapter.pt").read_bytes()
    report = json.loads((selected / "bundle.json").read_bytes())
    with ZipFile(source / "linux-0.5b.nvm") as original:
        assert report.pop("manifest_date_time") == list(original.getinfo("manifest.json").date_time)
    assert report == json.loads((source / "bundle.json").read_bytes())
    with pytest.raises(FileExistsError):
        archive.archive(source, selected, base, kernel)
    restored = tmp_path / "restored.nvm"
    monkeypatch.setattr(sys, "argv", ["restore", "--goal013", "--output", str(restored), *options])
    restore.main()
    assert restored.read_bytes() == (source / "linux-0.5b.nvm").read_bytes()


@pytest.mark.parametrize("change", ["record", "adapter", "bundle"])
def test_inconsistent_package_never_published(scripts, package, tmp_path, change):
    archive, _ = scripts
    source, base, kernel = package
    selected = tmp_path / "selected"
    report = source / "bundle.json"
    data = json.loads(report.read_bytes())
    if change == "record":
        data["model"] = "different backbone"
    elif change == "adapter":
        (source / "adapter.pt").write_bytes(b"changed")
    else:
        # A noncanonical ZIP can match its own report, yet fail to rebuild.
        path = source / "linux-0.5b.nvm"
        with ZipFile(path, "a") as model:
            model.comment = b"changed"
        data.update(bundle_sha256=digest(path), bundle_bytes=path.stat().st_size)
    report.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatch"):
        archive.archive(source, selected, base, kernel)
    assert not selected.exists()


@pytest.mark.parametrize(
    "arg, goal, candidate",
    [
        ("expert4", "011", "expert4"),
        ("expert5", "011", "expert5"),
        ("gated3", "012", "gated3"),
        ("--goal013", "013", "selected"),
        ("--goal014", "014", "selected"),
    ],
)
def test_restore_defaults(scripts, monkeypatch, arg, goal, candidate):
    _, restore = scripts
    result = Mock(return_value="digest")
    monkeypatch.setattr(restore, "restore_bundle", result)
    monkeypatch.setattr(sys, "argv", ["restore", arg])
    restore.main()
    qwen = goal != "011"
    result.assert_called_once_with(
        Path(f"artifacts/goal{goal}/restored")
        / candidate
        / ("linux-0.5b.nvm" if qwen else "linux-135m.nvm"),
        Path("artifacts/goal012/base" if qwen else "artifacts/graft/base"),
        Path(f"artifacts/{'goal014' if goal == '014' else 'unkernel'}/full-model/compact.pt"),
        restore.CHECKPOINTS / f"goal-{goal}" / candidate,
    )
