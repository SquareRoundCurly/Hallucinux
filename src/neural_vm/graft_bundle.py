"""Portable frozen Linux + language model + learned adapter. Sessions stay separate.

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

from neural_vm import graft_python_pins as micro
from neural_vm import graft_qwen_pins as qwen
from neural_vm.graft_pins import FILES, MODEL_ID, REVISION, SIZES

KERNEL_SHA256 = "3a805c1f7354304d59ac81779cffda3452af760944f7fbcbd03a93e09819a93d"
KERNEL_SIZE = 215_311_153
VM = "78b96a029f81f6eb64a85ad4d91ca5f0aeae1223e698b1e8d18d1c60c86e0f5b"
READY = Path("artifacts/unkernel/driver/ready.pt")
MAX_ADAPTER = 256 * 1024**2
FORMAT = "neural-vm.linux-graft.v1"


def kernel_spec(vm, *, use_qwen):
    """Resolve a model fingerprint to its exact, pinned kernel file and clean shell."""
    if vm == VM:
        return KERNEL_SIZE, KERNEL_SHA256, READY
    if use_qwen and vm == micro.VM:
        return micro.KERNEL_SIZE, micro.KERNEL_SHA256, micro.READY
    raise ValueError("unsupported Linux identity for this backbone")


def _parts(base_dir, kernel_path, *, use_qwen=False, vm=VM):
    files, sizes = (qwen.FILES, qwen.SIZES) if use_qwen else (FILES, SIZES)
    for name, digest in files.items():
        yield f"base/{name}", Path(base_dir) / name, sizes[name], digest
    size, sha, _ = kernel_spec(vm, use_qwen=use_qwen)
    yield "compact.pt", Path(kernel_path), size, sha


def _manifest(adapter_sha, *, use_qwen=False, vm=VM):
    _, sha, _ = kernel_spec(vm, use_qwen=use_qwen)
    data = {
        "format": FORMAT,
        "model": qwen.MODEL_ID if use_qwen else MODEL_ID,
        "revision": qwen.REVISION if use_qwen else REVISION,
        "base_sha256": qwen.FILES if use_qwen else FILES,
        "kernel_sha256": sha,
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


def _assemble(staged, parts, saved, *, manifest_date_time=None, use_qwen=False, vm=VM):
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
        archive.writestr(manifest, _manifest(sha, use_qwen=use_qwen, vm=vm))


def write_bundle(path, base_dir, kernel_path, adapter):
    """Atomically publish a single model file after validating all frozen inputs."""
    if type(adapter) is not dict:
        raise TypeError("expected an adapter dictionary")
    path = Path(path)
    use_qwen = adapter.get("format") in qwen.FORMATS
    vm = adapter.get("kernel", VM)
    parts = list(_parts(base_dir, kernel_path, use_qwen=use_qwen, vm=vm))
    if any(path.resolve() == source.resolve() for _, source, _, _ in parts):
        raise ValueError("bundle cannot replace a model input")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        saved = Path(temp) / "adapter.pt"
        torch.save(adapter, saved)
        staged = Path(temp) / "model.nvm"
        _assemble(staged, parts, saved, use_qwen=use_qwen, vm=vm)
        staged.replace(path)


def restore_bundle(path, base_dir, kernel_path, checkpoint):
    """Rebuild a recorded bundle without deserializing weights or replacing files."""
    path, checkpoint = Path(path), Path(checkpoint)
    if path.exists():
        raise FileExistsError(path)
    record = json.loads((checkpoint / "bundle.json").read_bytes())
    use_qwen = record.get("model") == qwen.MODEL_ID
    vm = record.get("vm", VM)
    _, kernel_sha, _ = kernel_spec(vm, use_qwen=use_qwen)
    if record.get("kernel_sha256", KERNEL_SHA256) != kernel_sha:
        raise ValueError("kernel identity mismatch")
    saved = checkpoint / "adapter.pt"
    with saved.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != record["adapter_sha256"]:
            raise ValueError("adapter SHA-256 mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "model.nvm"
        _assemble(
            staged,
            _parts(base_dir, kernel_path, use_qwen=use_qwen, vm=vm),
            saved,
            manifest_date_time=record["manifest_date_time"],
            use_qwen=use_qwen,
            vm=vm,
        )
        with staged.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if sha != record["bundle_sha256"]:
            raise ValueError("bundle SHA-256 mismatch")
        path.hardlink_to(staged)
    return sha


def _unpack(path, base, kernel, adapter):
    max_base = max(sum(SIZES.values()), sum(qwen.SIZES.values()))
    max_kernel = max(KERNEL_SIZE, micro.KERNEL_SIZE)
    file_size = Path(path).stat().st_size
    if file_size > max_base + max_kernel + MAX_ADAPTER + 4096 + 65536:
        raise ValueError("oversized bundle")
    with ZipFile(path) as archive:
        _stored_only(archive)
        if "manifest.json" not in archive.namelist() or not (
            0 < archive.getinfo("manifest.json").file_size <= 4096
        ):
            raise ValueError("missing or oversized manifest")
        manifest = archive.read("manifest.json")
        try:
            identity = json.loads(manifest)
        except (ValueError, RecursionError) as exc:
            raise ValueError("bundle manifest mismatch") from exc
        if not isinstance(identity, dict):
            raise ValueError("bundle manifest mismatch")
        use_qwen = identity.get("model") == qwen.MODEL_ID
        if identity.get("kernel_sha256") == KERNEL_SHA256:
            vm = VM
        elif identity.get("kernel_sha256") == micro.KERNEL_SHA256:
            vm = micro.VM
        else:
            raise ValueError("bundle kernel digest mismatch")
        parts = list(_parts(base, kernel, use_qwen=use_qwen, vm=vm))
        limits = {name: size for name, _, size, _ in parts}
        limits.update({"manifest.json": 4096, "adapter.pt": MAX_ADAPTER})
        if file_size > sum(limits.values()) + 65536:
            raise ValueError("oversized bundle for this kernel and backbone")
        if sorted(archive.namelist()) != sorted(limits):
            raise ValueError("unexpected, duplicated or missing bundle files")
        for name, limit in limits.items():
            if not 0 < archive.getinfo(name).file_size <= limit:
                raise ValueError(f"invalid size for {name}")
        base.mkdir()
        for name, target, size, digest in parts:
            with archive.open(name) as src, target.open("xb") as dst:
                _copy(src, dst, name, size, digest)
        with archive.open("adapter.pt") as src, adapter.open("xb") as dst:
            sha = _copy(src, dst, "adapter.pt", archive.getinfo("adapter.pt").file_size)
        if manifest != _manifest(sha, use_qwen=use_qwen, vm=vm):
            raise ValueError("bundle manifest or adapter digest mismatch")
        _check_adapter(adapter)
        return use_qwen, vm


@contextmanager
def open_bundle(path):
    """Yield (base_dir, kernel_path, adapter) valid inside this context."""
    with TemporaryDirectory(prefix="neural-vm-graft-") as temp:
        base = Path(temp) / "base"
        kernel = Path(temp) / "compact.pt"
        adapter = Path(temp) / "adapter.pt"
        try:
            use_qwen, vm = _unpack(path, base, kernel, adapter)
        except BadZipFile as exc:
            raise ValueError("corrupt model bundle") from exc
        payload = torch.load(adapter, map_location="cpu", weights_only=True)
        if type(payload) is not dict:
            raise ValueError("expected an adapter dictionary")
        if (payload.get("format") in qwen.FORMATS) != use_qwen:
            raise ValueError("adapter does not match bundle backbone")
        if payload.get("kernel", VM) != vm:
            raise ValueError("adapter does not match bundle kernel")
        yield base, kernel, payload
