"""Verify integrity and portability using tiny frozen inputs."""

import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import pytest
import torch

from neural_vm import graft_bundle as bundle


@pytest.fixture
def model(tmp_path, monkeypatch):
    base = tmp_path / "source"
    base.mkdir()
    files = {"tokenizer.json": b"demo", "model.safetensors": b"weights"}
    for name, value in files.items():
        (base / name).write_bytes(value)
    monkeypatch.setattr(
        bundle, "FILES", {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    )
    monkeypatch.setattr(bundle, "SIZES", {k: len(v) for k, v in files.items()})
    kernel = tmp_path / "compact.pt"
    kernel.write_bytes(b"frozen")
    monkeypatch.setattr(bundle, "KERNEL_SHA256", hashlib.sha256(b"frozen").hexdigest())
    monkeypatch.setattr(bundle, "KERNEL_SIZE", 6)
    (base / "workspace.pt").write_bytes(b"private session")
    return (
        tmp_path / "export/model.nvm",
        base,
        kernel,
        {"version": 1, "state": {"w": torch.tensor([2.5, 3.5])}},
    )


def test_portable_without_source_files(model):
    bundle.write_bundle(*model)
    path, source, original, adapter = model
    with ZipFile(path) as archive:
        assert all(i.compress_type == ZIP_STORED for i in archive.infolist())
        assert "base/workspace.pt" not in archive.namelist()
    source.rename(source.with_name("unavailable"))
    original.unlink()
    with bundle.open_bundle(path) as (base, kernel, loaded):
        assert kernel.read_bytes() == b"frozen"
        assert (base / "model.safetensors").read_bytes() == b"weights"
        assert sorted(f.name for f in base.iterdir()) == sorted(bundle.FILES)
        assert loaded["version"] == 1
        torch.testing.assert_close(loaded["state"]["w"], adapter["state"]["w"])
    assert not kernel.parent.exists()
    assert not base.exists()


def test_bad_input_preserves_original_and_prior_bundle(model):
    path, source, kernel, adapter = model
    with pytest.raises(ValueError, match="replace"):
        bundle.write_bundle(kernel, source, kernel, adapter)
    bundle.write_bundle(*model)
    previous = path.read_bytes()
    kernel.write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.write_bundle(*model)
    assert path.read_bytes() == previous
    assert list(path.parent.iterdir()) == [path]


def edit(path, change, *, compression=ZIP_STORED):
    with ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    change(files)
    with ZipFile(path, "w", compression=compression) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


@pytest.mark.parametrize(
    "filename", ["manifest.json", "adapter.pt", "base/tokenizer.json", "compact.pt"]
)
def test_corrupt_content_rejected_before_torch_load(model, monkeypatch, filename):
    bundle.write_bundle(*model)

    def corrupt(files):
        files[filename] = files[filename][::-1]

    def forbidden(*args, **kwargs):
        pytest.fail("loaded unverified adapter")

    edit(model[0], corrupt)
    monkeypatch.setattr(torch, "load", forbidden)
    with pytest.raises(ValueError, match="mismatch"):
        with bundle.open_bundle(model[0]):
            pytest.fail("corruption accepted")


@pytest.mark.parametrize("kind", ["oversized", "unexpected", "compressed", "missing", "inner"])
def test_archive_restrictions(model, monkeypatch, kind):
    bundle.write_bundle(*model)

    def modify(files):
        if kind == "unexpected":
            files["../workspace.pt"] = b"private"
        elif kind == "missing":
            del files["base/tokenizer.json"]
        elif kind == "inner":
            inner = io.BytesIO()
            with ZipFile(inner, "w", compression=ZIP_DEFLATED) as archive:
                archive.writestr("payload", b"a" * 10_000)
            files["adapter.pt"] = inner.getvalue()
            files["manifest.json"] = bundle._manifest(hashlib.sha256(inner.getvalue()).hexdigest())
        elif kind == "oversized":
            monkeypatch.setattr(bundle, "MAX_ADAPTER", 128)

    edit(model[0], modify, compression=ZIP_DEFLATED if kind == "compressed" else ZIP_STORED)
    with pytest.raises(ValueError):
        with bundle.open_bundle(model[0]):
            pytest.fail("malformed archive accepted")


def test_weights_only_cpu_load(model, monkeypatch):
    bundle.write_bundle(*model)
    loader = torch.load
    calls = []

    def record(path, **kwargs):
        calls.append((Path(path).name, kwargs))
        return loader(path, **kwargs)

    monkeypatch.setattr(torch, "load", record)
    with bundle.open_bundle(model[0]) as (_, _, state):
        assert state["state"]["w"].device.type == "cpu"
    assert calls == [("adapter.pt", {"weights_only": True, "map_location": "cpu"})]
