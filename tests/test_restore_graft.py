"""Verify adapter archival and restoration with tiny frozen inputs."""

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
import torch

from neural_vm import graft_bundle as bundle
from neural_vm.graft import VM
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
        Path("artifacts/unkernel/full-model/compact.pt"),
        restore.CHECKPOINTS / f"goal-{goal}" / candidate,
    )
