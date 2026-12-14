"""Exercise the optional MicroPython initramfs locally, without a kernel toolchain."""

import hashlib
import importlib
import json
import stat
import tarfile
from pathlib import Path

import pytest

ARM64 = b"\x7fELF\x02\x01" + bytes(10) + b"\x02\x00\xb7\x00" + b"guest code"


@pytest.fixture
def recipe(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("build_minimal_unkernel")
    monkeypatch.setattr(module, "ORIGINAL_BUILD", tmp_path / "original")
    busybox = tmp_path / "busybox.static"
    busybox.write_bytes(b"busybox stub")
    apk = tmp_path / module.BUSYBOX_FILE
    with tarfile.open(apk, "w:gz") as archive:
        archive.add(busybox, arcname="bin/busybox.static")
    monkeypatch.setattr(module.Build, "fetch", lambda *args: apk)
    return module


@pytest.fixture
def binary(tmp_path):
    executable = tmp_path / "release/bin/micropython"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(ARM64)
    (tmp_path / "release/LICENSES").write_bytes(b"guest notices")
    return executable


def read_initramfs(build):
    """Read the actual newc file carried into the kernel, independently of contents.json."""
    build.initramfs()
    archive = (build.output / "kernel/neural-initramfs.cpio").read_bytes()
    assert archive == (build.output / "initramfs/base.cpio").read_bytes()
    offset = 0
    entries = {}
    while True:
        header = archive[offset : offset + 110]
        assert header.startswith(b"070701")
        mode = int(header[14:22], 16)
        size = int(header[54:62], 16)
        namesize = int(header[94:102], 16)
        offset += 110
        name = archive[offset : offset + namesize - 1].decode()
        offset = (offset + namesize + 3) & ~3
        if name == "TRAILER!!!":
            return entries
        assert name not in entries
        entries[name] = (mode, archive[offset : offset + size])
        offset = (offset + size + 3) & ~3


def test_optional_interpreter_and_relative_alias(recipe, tmp_path, binary):
    default = read_initramfs(recipe.Build(recipe.ORIGINAL_BUILD))
    guest = read_initramfs(recipe.Build(tmp_path / "guest", micropython=binary))
    extras = {
        "bin/micropython": (stat.S_IFREG | 0o755, ARM64),
        "bin/python": (stat.S_IFLNK | 0o777, b"micropython"),
        "etc/micropython.LICENSES": (stat.S_IFREG | 0o644, b"guest notices"),
    }
    assert default.keys().isdisjoint(extras)
    assert default["bin/sh"] == (stat.S_IFLNK | 0o777, b"busybox")
    assert guest == default | extras


def test_reject_original_build_even_via_symlink(recipe, tmp_path, binary):
    recipe.ORIGINAL_BUILD.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(recipe.ORIGINAL_BUILD, target_is_directory=True)
    with pytest.raises(ValueError, match="separate --build-root"):
        recipe.Build(alias, micropython=binary)
    assert not list(recipe.ORIGINAL_BUILD.iterdir())


@pytest.mark.parametrize("data", [b"not ELF", ARM64[:18] + b"\x3e\x00"])
def test_reject_invalid_or_host_executable(recipe, binary, data):
    binary.write_bytes(data)
    with pytest.raises(ValueError, match="AArch64"):
        recipe.python_entries(binary)


def test_manifest_checks_python_inputs(recipe, tmp_path, binary, monkeypatch):
    guest = recipe.Build(tmp_path / "guest", micropython=binary, jobs=3)
    guest.initramfs()
    config = guest.linux / "arch/wasm/configs/kw_defconfig"
    config.parent.mkdir(parents=True)
    config.write_bytes((recipe.INPUTS / "kw_defconfig").read_bytes())
    for path in (
        guest.output / "kernel/vmlinux32.wasm",
        guest.output / "kernel/.config",
        guest.output / "kwemu/lib/libkwemu.a",
        guest.tools / "usr/lib/llvm-21/bin/clang",
        guest.source / "vendor/toolchain/bin/wasm-ld",
        guest.source / "vendor/toolchain/binaryen/bin/wasm-opt",
        Path(guest.env["ZIG"]),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(guest, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(recipe.subprocess, "check_output", lambda *args, **kwargs: "stub")
    guest.kernel()
    guest.manifest()
    report = json.loads((guest.output / "manifest.json").read_bytes())
    assert report["configuration"]["build_jobs"] == 3
    assert report["micropython"] == {
        "executable": "/bin/micropython",
        "alias": "/bin/python",
        "binary_sha256": hashlib.sha256(ARM64).hexdigest(),
    }
    with pytest.raises(ValueError, match="supply the --micropython binary"):
        recipe.Build(guest.path).manifest()
    binary.write_bytes(ARM64 + b"changed")
    with pytest.raises(ValueError, match="bin/micropython changed"):
        guest.manifest()
    binary.write_bytes(ARM64)
    (binary.parent.parent / "LICENSES").write_bytes(b"changed")
    with pytest.raises(ValueError, match="LICENSES changed"):
        guest.manifest()


def test_reproducible_python_linker_inputs(recipe, tmp_path, binary, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "user.name")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "name")
    monkeypatch.setenv("WASM_OPT", "/host/wasm-opt")
    guest = recipe.Build(tmp_path / "new", micropython=binary)
    calls = []
    monkeypatch.setattr(guest, "run", lambda args, **kw: calls.append(args))
    guest.linker()
    assert [args[1] for args in calls] == ["binaryen", "toolchain"]
    assert guest.env["GIT_COMMITTER_DATE"] == "1797093980 +0100"
    assert guest.env["GIT_CONFIG_COUNT"] == "2"
    assert guest.env["GIT_CONFIG_KEY_0"] == "user.name"
    assert guest.env["GIT_CONFIG_KEY_1"] == "core.abbrev"
    assert guest.env["GIT_CONFIG_VALUE_1"] == "9"
    assert "WASM_OPT" not in guest.env
    assert recipe.Build(recipe.ORIGINAL_BUILD).env["WASM_OPT"] == "/host/wasm-opt"
