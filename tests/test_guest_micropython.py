"""Check the reproducible MicroPython recipe without downloading or invoking a compiler."""

import hashlib
import importlib
import json
import tarfile
from pathlib import Path

import pytest


@pytest.fixture
def recipe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("build_guest_micropython")


def test_reject_unverified_or_missing_source(recipe, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        recipe.source(tmp_path, offline=True)

    def wrong_archive(url, path):
        path.write_bytes(b"unexpected response")

    monkeypatch.setattr(recipe.urllib.request, "urlretrieve", wrong_archive)
    with pytest.raises(ValueError, match="download digest"):
        recipe.source(tmp_path, offline=False)
    assert not list(tmp_path.iterdir())
    (tmp_path / f"micropython-v{recipe.VERSION}.tar.gz").write_bytes(b"wrong bytes")
    with pytest.raises(ValueError, match="archive digest"):
        recipe.source(tmp_path, offline=True)


def test_build_pinned_guest_with_isolated_headers(recipe, tmp_path, monkeypatch):
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    name = f"micropython-{recipe.VERSION}"
    root = tmp_path / "source"
    port = root / "ports/unix"
    write(root / "LICENSE", b"interpreter")
    write(port / "main.c", b"long heap_size = 1024 * 1024 * (sizeof(mp_uint_t) / 4);")
    write(port / "variants/minimal/mpconfigvariant.mk", b"no third party libraries")
    write(port / "variants/minimal/mpconfigvariant.h", b"MICROPY_CONFIG_ROM_LEVEL_MINIMUM\n")
    archive = tmp_path / f"micropython-v{recipe.VERSION}.tar.gz"
    with tarfile.open(archive, "w:gz", pax_headers={"comment": recipe.REVISION}) as tar:
        tar.add(root, arcname=name)
    monkeypatch.setattr(recipe, "ARCHIVE_SHA256", recipe.sha(archive))
    monkeypatch.setattr(recipe, "BINARY_SHA256", hashlib.sha256(b"image").hexdigest())
    monkeypatch.setattr(
        recipe, "LICENSES_SHA256", hashlib.sha256(b"interpreterlibcruntime").hexdigest()
    )
    tools = tmp_path / "tools"
    zig = tools / "zig-x86_64-linux-0.16.0"
    write(zig / "zig", b"")
    write(zig / "LICENSE", b"runtime")
    write(zig / "lib/libc/musl/COPYRIGHT", b"libc")
    write(tools / "usr/lib/llvm-21/bin/clang", b"")

    def compile_guest(args, *, cwd, env, **kwargs):
        assert cwd != port
        assert env["MICROPY_GIT_TAG"] == f"v{recipe.VERSION}"
        assert env["MICROPY_GIT_HASH"] == recipe.REVISION
        assert int(env["SOURCE_DATE_EPOCH"]) == int(root.stat().st_mtime)
        assert f"CC={zig}/zig cc -target aarch64-linux-musl" in args
        assert "LDFLAGS_EXTRA=-static -s" in args
        assert "long heap_size = 128 * 1024;" in (cwd / "main.c").read_text()
        header = (cwd / "variants/hallucinux/mpconfigvariant.h").read_text()
        assert "MICROPY_CONFIG_ROM_LEVEL_CORE_FEATURES" in header
        assert "MICROPY_LONGINT_IMPL_MPZ" in header
        assert "MICROPY_FLOAT_IMPL_DOUBLE" in header
        write(cwd / "build-hallucinux/micropython", b"image")

    monkeypatch.setattr(recipe.subprocess, "run", compile_guest)
    report = recipe.build(tmp_path, tools, offline=True)
    release = tmp_path / "release"
    assert report == json.loads((release / "manifest.json").read_bytes())
    assert (release / "LICENSES").read_bytes() == b"interpreterlibcruntime"
    binary = release / "bin/micropython"
    assert binary.read_bytes() == b"image"
    assert recipe.build(tmp_path, tools, offline=True) == report
    binary.write_bytes(b"other")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        recipe.build(tmp_path, tools, offline=True)
    assert binary.read_bytes() == b"other"
    monkeypatch.setattr(recipe, "BINARY_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="unexpected MicroPython build"):
        recipe.build(tmp_path, tools, offline=True)
