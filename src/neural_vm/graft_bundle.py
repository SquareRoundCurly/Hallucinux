"""Portable frozen Linux + SmolLM2 + learned adapter. Sessions stay separate.

Use trusted local artifacts. Integrity checks detect accidental modifications.
The adapter checksum inside the bundle cannot authenticate its author.
"""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import torch

from neural_vm.graft_pins import FILES, MODEL_ID, REVISION, SIZES

KERNEL_SHA256 = "3a805c1f7354304d59ac81779cffda3452af760944f7fbcbd03a93e09819a93d"
KERNEL_SIZE = 215_311_153
MAX_ADAPTER = 256 * 1024**2
FORMAT = "neural-vm.linux-graft.v1"


def _parts(base_dir, kernel_path):
    for name, digest in FILES.items():
        yield f"base/{name}", Path(base_dir) / name, SIZES[name], digest
    yield "compact.pt", Path(kernel_path), KERNEL_SIZE, KERNEL_SHA256


def _manifest(adapter_sha):
    data = {
        "format": FORMAT,
        "model": MODEL_ID,
        "revision": REVISION,
        "base_sha256": FILES,
        "kernel_sha256": KERNEL_SHA256,
        "adapter_sha256": adapter_sha,
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _copy(source, dest, name, size, expected=None):
    digest = hashlib.sha256()
    remaining = size
    while block := source.read(min(1024**2, remaining + 1)):
        remaining -= len(block)
        if remaining < 0:
            raise ValueError(f"{name} exceeds size limit")
        dest.write(block)
        digest.update(block)
    if remaining:
        raise ValueError(f"truncated {name}")
    actual = digest.hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return actual


def _stored_only(archive):
    for entry in archive.infolist():
        if (
            entry.compress_type != ZIP_STORED
            or entry.compress_size != entry.file_size
            or entry.flag_bits & 1
            or entry.orig_filename != entry.filename
        ):
            raise ValueError("expected uncompressed, unencrypted entries")


def _check_adapter(path):
    if not 0 < path.stat().st_size <= MAX_ADAPTER:
        raise ValueError("invalid adapter size")
    # torch.save produces an inner ZIP. Bound this archive as well, before
    # invoking the weights-only loader. Never extract paths from either ZIP.
    with ZipFile(path) as archive:
        _stored_only(archive)
        entries = archive.infolist()
        if len(entries) > 4096 or sum(e.file_size for e in entries) > MAX_ADAPTER:
            raise ValueError("oversized adapter payload")


def _assemble(staged, parts, saved, *, manifest_date_time=None):
    _check_adapter(saved)
    with ZipFile(staged, "x", compression=ZIP_STORED) as archive:
        for name, source, size, digest in parts:
            with source.open("rb") as src, archive.open(name, "w") as dst:
                _copy(src, dst, name, size, digest)
        with saved.open("rb") as src, archive.open("adapter.pt", "w") as dst:
            sha = _copy(src, dst, "adapter.pt", saved.stat().st_size)
        # Only writestr uses the wall clock. Preserve this ZIP entry's original
        # timestamp when restoring a published bundle byte for byte.
        manifest = "manifest.json"
        if manifest_date_time is not None:
            manifest = ZipInfo(manifest, tuple(manifest_date_time))
        archive.writestr(manifest, _manifest(sha))


def write_bundle(path, base_dir, kernel_path, adapter):
    """Atomically publish a single model file after validating all frozen inputs."""
    if type(adapter) is not dict:
        raise TypeError("expected an adapter dictionary")
    path = Path(path)
    parts = list(_parts(base_dir, kernel_path))
    if any(path.resolve() == source.resolve() for _, source, _, _ in parts):
        raise ValueError("bundle cannot replace a model input")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        saved = Path(temp) / "adapter.pt"
        torch.save(adapter, saved)
        staged = Path(temp) / "model.nvm"
        _assemble(staged, parts, saved)
        staged.replace(path)


def restore_bundle(path, base_dir, kernel_path, checkpoint):
    """Rebuild a recorded bundle without deserializing weights or replacing files."""
    path, checkpoint = Path(path), Path(checkpoint)
    if path.exists():
        raise FileExistsError(path)
    record = json.loads((checkpoint / "bundle.json").read_bytes())
    saved = checkpoint / "adapter.pt"
    with saved.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["adapter_sha256"]:
            raise ValueError("adapter SHA-256 mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "model.nvm"
        _assemble(
            staged,
            _parts(base_dir, kernel_path),
            saved,
            manifest_date_time=record["manifest_date_time"],
        )
        with staged.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != record["bundle_sha256"]:
            raise ValueError("bundle SHA-256 mismatch")
        path.hardlink_to(staged)
    return sha


def _unpack(path, base, kernel, adapter):
    parts = list(_parts(base, kernel))
    limits = {name: size for name, _, size, _ in parts}
    limits.update({"manifest.json": 4096, "adapter.pt": MAX_ADAPTER})
    if Path(path).stat().st_size > sum(limits.values()) + 65536:
        raise ValueError("oversized bundle")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(limits):
            raise ValueError("unexpected, duplicated or missing bundle files")
        _stored_only(archive)
        for name, limit in limits.items():
            if not 0 < archive.getinfo(name).file_size <= limit:
                raise ValueError(f"invalid size for {name}")
        base.mkdir()
        for name, target, size, digest in parts:
            with archive.open(name) as src, target.open("xb") as dst:
                _copy(src, dst, name, size, digest)
        with archive.open("adapter.pt") as src, adapter.open("xb") as dst:
            sha = _copy(src, dst, "adapter.pt", archive.getinfo("adapter.pt").file_size)
        if archive.read("manifest.json") != _manifest(sha):
            raise ValueError("bundle manifest or adapter digest mismatch")
        _check_adapter(adapter)


@contextmanager
def open_bundle(path):
    """Yield (base_dir, kernel_path, adapter) valid inside this context."""
    with TemporaryDirectory(prefix="neural-vm-graft-") as temp:
        base = Path(temp) / "base"
        kernel = Path(temp) / "compact.pt"
        adapter = Path(temp) / "adapter.pt"
        try:
            _unpack(path, base, kernel, adapter)
        except BadZipFile as exc:
            raise ValueError("corrupt model bundle") from exc
        payload = torch.load(adapter, map_location="cpu", weights_only=True)
        if type(payload) is not dict:
            raise ValueError("expected an adapter dictionary")
        yield base, kernel, payload
