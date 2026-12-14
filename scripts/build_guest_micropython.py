"""Cross-compile the Goal 014 MicroPython executable for Linux's ARM64 userspace.

Use the local Zig and Clang from build_minimal_unkernel.py. No host install or
host Python interpreter is used to execute a guest program.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
DEFAULT_ROOT = ARTIFACTS / "goal014/micropython"
TOOLCHAIN = ARTIFACTS / "unkernel/minimal-build/toolchain"
VERSION = "1.26.1"
REVISION = "647c8b96cae7e202c7a020395b7cfe65e5b8ce04"
URL = f"https://codeload.github.com/micropython/micropython/tar.gz/refs/tags/v{VERSION}"
ARCHIVE_SHA256 = "10600e844f02a8b448cf176df71031d2eb3d731097a809a963ce9c35cef3d613"
BINARY_SHA256 = "7b8b8ce129a2ffe2051304c9505688132f15c01af5c7f88573e0aceed7af7474"
LICENSES_SHA256 = "bab7d3ec41c3225b0b13b24160e22c2e5251cb3f3e647406c0b0f924b7adc205"
HEAP_KIB = 128
TARGET = "aarch64-linux-musl"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source(root, *, offline):
    archive = root / f"micropython-v{VERSION}.tar.gz"
    if not archive.exists():
        if offline:
            raise FileNotFoundError(archive)
        with TemporaryDirectory(dir=root) as tmp:
            download = Path(tmp) / archive.name
            urllib.request.urlretrieve(URL, download)
            if sha(download) != ARCHIVE_SHA256:
                raise ValueError("unexpected MicroPython download digest")
            download.rename(archive)
    if sha(archive) != ARCHIVE_SHA256:
        raise ValueError("unexpected MicroPython archive digest")
    return archive


def configure(port):
    """Keep the minimal Unix port's optional dependencies disabled."""
    base = port / "variants/minimal"
    variant = port / "variants/hallucinux"
    variant.mkdir()
    shutil.copyfile(base / "mpconfigvariant.mk", variant / "mpconfigvariant.mk")
    header = (base / "mpconfigvariant.h").read_text()
    default = "MICROPY_CONFIG_ROM_LEVEL_MINIMUM"
    main = (port / "main.c").read_text()
    heap = "long heap_size = 1024 * 1024 * (sizeof(mp_uint_t) / 4);"
    if header.count(default) != 1 or main.count(heap) != 1:
        raise ValueError("unexpected Unix port configuration")
    header = header.replace(default, "MICROPY_CONFIG_ROM_LEVEL_CORE_FEATURES")
    (variant / "mpconfigvariant.h").write_text(
        header
        + "#define MICROPY_LONGINT_IMPL (MICROPY_LONGINT_IMPL_MPZ)\n"
        + "#define MICROPY_FLOAT_IMPL (MICROPY_FLOAT_IMPL_DOUBLE)\n"
        + "#define MICROPY_PY_MATH_FACTORIAL (1)\n"
    )
    # The upstream 64-bit Unix heap defaults to 2 MiB. Keep -X heapsize available.
    (port / "main.c").write_text(main.replace(heap, f"long heap_size = {HEAP_KIB} * 1024;"))


def make_command(toolchain, jobs):
    zig = toolchain / "zig-x86_64-linux-0.16.0"
    clang = toolchain / "usr/lib/llvm-21/bin/clang"
    # makeqstrdefs preprocesses multiple sources at once. Use Clang for this
    # pass with the same target headers as zig cc, not the host libc headers.
    headers = [
        zig / "lib/include",
        *(
            zig / "lib/libc/include" / name
            for name in (TARGET, "generic-musl", "aarch64-linux-any", "any-linux-any")
        ),
    ]
    cpp = f"{clang} -E -target {TARGET} -nostdinc" + "".join(f" -isystem {p}" for p in headers)
    return [
        "make",
        f"-j{jobs}",
        "VARIANT=hallucinux",
        f"CC={zig}/zig cc -target {TARGET}",
        f"CPP={cpp}",
        "LDFLAGS_EXTRA=-static -s",
        "CFLAGS_EXTRA=-Wno-error=double-promotion",
        "LDFLAGS_ARCH=-Wl,--gc-sections",
        "STRIP=",
        "SIZE=size",
    ]


def build(root, toolchain, *, jobs=4, offline=False):
    if jobs <= 0:
        raise ValueError("jobs must be positive")
    root, toolchain = root.resolve(), toolchain.resolve()
    zig = toolchain / "zig-x86_64-linux-0.16.0"
    if not (zig / "zig").is_file() or not (toolchain / "usr/lib/llvm-21/bin/clang").is_file():
        raise FileNotFoundError("first provision the Goal 008 toolchain")
    root.mkdir(exist_ok=True, parents=True)
    archive = source(root, offline=offline)
    with TemporaryDirectory(dir=root) as tmp:
        with tarfile.open(archive) as tar:
            first = tar.next()
            if tar.pax_headers.get("comment") != REVISION or not first:
                raise ValueError("unexpected MicroPython source revision")
            epoch = int(first.mtime)
            tar.extractall(tmp, filter="data")
        tree = Path(tmp) / f"micropython-{VERSION}"
        port = tree / "ports/unix"
        configure(port)
        # Prevent version detection from picking up the enclosing repository.
        env = dict(
            os.environ,
            MICROPY_GIT_TAG=f"v{VERSION}",
            MICROPY_GIT_HASH=REVISION,
            SOURCE_DATE_EPOCH=str(epoch),
            ZIG_GLOBAL_CACHE_DIR=str(root / "cache"),
            ZIG_LOCAL_CACHE_DIR=str(root / "tmp"),
        )
        with (root / "cross-compile.log").open("wb") as stream:
            subprocess.run(
                make_command(toolchain, jobs),
                cwd=port,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        binary = port / "build-hallucinux/micropython"
        notices = Path(tmp) / "LICENSES"
        licenses = (tree / "LICENSE", zig / "lib/libc/musl/COPYRIGHT", zig / "LICENSE")
        notices.write_bytes(b"".join(p.read_bytes() for p in licenses))
        if sha(binary) != BINARY_SHA256 or sha(notices) != LICENSES_SHA256:
            raise ValueError(f"unexpected MicroPython build: {sha(binary)}, {sha(notices)}")
        release = root / "release"
        (release / "bin").mkdir(parents=True, exist_ok=True)
        for src, dst in [(binary, release / "bin/micropython"), (notices, release / "LICENSES")]:
            if dst.exists():
                if sha(src) != sha(dst):
                    raise FileExistsError(f"refusing to overwrite {dst}")
            else:
                shutil.copy(src, dst)
        report = dict(
            version=VERSION,
            url=URL,
            revision=REVISION,
            archive_sha256=ARCHIVE_SHA256,
            source_date_epoch=epoch,
            target=TARGET,
            variant="hallucinux",
            heap_kib=HEAP_KIB,
            binary_sha256=BINARY_SHA256,
            binary_bytes=binary.stat().st_size,
            licenses_sha256=LICENSES_SHA256,
            recipe_sha256=sha(Path(__file__)),
        )
        (release / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--toolchain", type=Path, default=TOOLCHAIN)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="use only the pinned cached archive")
    print(json.dumps(build(**vars(parser.parse_args()))))
