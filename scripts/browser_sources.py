"""Publish the checksum-pinned source downloads linked by web/sources.html (Python 3.11+)."""

import argparse
import hashlib
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
UNKERNEL = "8c60aa603a3e57e385b2abc7217702faf9a6cf81"
ALPINE = "b52cea3aa8201f39769a614bd1a3d422eafc8a1c"
ZIG = "zig-x86_64-linux-0.16.0"
LINUX = "linux-7.3.8.tar.xz"
BUSYBOX = "busybox-1.37.0.tar.bz2"
MICROPYTHON = "micropython-v1.26.1.tar.gz"

# Only these upstream archives may enter the cache. Publish aports' BusyBox
# directory and Zig's notices separately to avoid republishing unrelated packages.
DOWNLOADS = {
    LINUX: (
        "https://cdn.kernel.org/pub/linux/kernel/v7.x/" + LINUX,
        "92e118f37ec9971bb20f91144cc5907fac4af7899f60109681ce2462e0e22eec",
    ),
    "unkernel.tar.gz": (
        "https://codeload.github.com/pithings/unkernel/tar.gz/" + UNKERNEL,
        "007b34370ac4c6376f071da8b91fd16b6307edaed3bf1ee2a5078e5fb0653d24",
    ),
    BUSYBOX: (
        "https://busybox.net/downloads/" + BUSYBOX,
        "3311dff32e746499f4df0d5df04d7eb396382d7e108bb9250e7b519b837043a4",
    ),
    "alpine.tar.gz": (
        "https://codeload.github.com/alpinelinux/aports/tar.gz/" + ALPINE,
        "70b2d8f2bd6d88139c0b9e870a59f6d42b3f2dcbdfcb918f98eb87ac11decd73",
    ),
    MICROPYTHON: (
        "https://codeload.github.com/micropython/micropython/tar.gz/refs/tags/v1.26.1",
        "10600e844f02a8b448cf176df71031d2eb3d731097a809a963ce9c35cef3d613",
    ),
    ZIG + ".tar.xz": (
        f"https://ziglang.org/download/0.16.0/{ZIG}.tar.xz",
        "70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00",
    ),
}

# Explicitly select the guest changes. Never archive a working tree or build directory.
OVERLAY = (
    (
        "scripts/build_minimal_unkernel.py",
        "4a62e6363397e438776ba35b916ccf635f99bf6fe1a3c85f14004f0ac38444ac",
    ),
    (
        "scripts/build_guest_micropython.py",
        "ed5905cc171fce327c6f9aaa93b8ff32402f246586095b11d61450c7736f05e8",
    ),
    (
        "scripts/fetch_unkernel.py",
        "b23ad6a06d5f4b40c44d9a1e0b60c748013a52b74c130ab359eee586300515fd",
    ),
    (
        "docs/experiments/007-unkernel-manifest.json",
        "caf74cacc0df39671400b955b7678c4fb20e1509ff53f422f0f1e0580e8e8507",
    ),
    (
        "docs/experiments/014-recipe.md",
        "d703a6883dc34ad6c1c009505acbadacc03d04f5135cae99fa033bf830db7234",
    ),
    (
        "examples/unkernel/minimal/kw_defconfig",
        "679e8d6afefd588759d2285f7aa30abf0edddffac2edc72fb93436e91e2b7f78",
    ),
    (
        "examples/unkernel/minimal/init",
        "4bc8fbec7d19906aa35630630b52d00afc9ad3a98795005bf5590812d3fc50f9",
    ),
    (
        "examples/unkernel/minimal/inittab",
        "bec1eefcccdc48aad1c307dc944ddc43743008deb0d13b179606acc0a7d0ef53",
    ),
    (
        "examples/unkernel/minimal/profile",
        "e8cf213e62c942aba9f9ff45e4eb122f24bc1decde0ca4bd43dbff462d870525",
    ),
    (
        "examples/unkernel/minimal/ubuntu-packages.json",
        "6e127cff317a069baa1d132c490a835aaa93b23fad9987eb5a10f78a9e074bed",
    ),
)

NOTICES = {
    LINUX: (
        "linux-7.3.8",
        ["COPYING", "LICENSES/preferred/GPL-2.0", "LICENSES/exceptions/Linux-syscall-note"],
    ),
    "unkernel.tar.gz": (
        "unkernel-" + UNKERNEL,
        ["LICENSE", "LICENSE-MIT", "THIRD-PARTY.md"],
    ),
    BUSYBOX: ("busybox-1.37.0", ["AUTHORS", "LICENSE"]),
    MICROPYTHON: ("micropython-1.26.1", ["LICENSE"]),
    ZIG + ".tar.xz": (
        ZIG,
        [
            "LICENSE",
            "lib/libc/musl/COPYRIGHT",
            "lib/libc/wasi/LICENSE",
            "lib/libc/wasi/LICENSE-APACHE",
            "lib/libc/wasi/LICENSE-APACHE-LLVM",
            "lib/libc/wasi/LICENSE-MIT",
            "lib/libc/wasi/fts/musl-fts/COPYING",
            "lib/libc/wasi/libc-bottom-half/cloudlibc/LICENSE",
            "lib/libc/wasi/libc-top-half/musl/COPYRIGHT",
            "lib/libcxx/LICENSE.TXT",
            "lib/libcxxabi/LICENSE.TXT",
            "lib/libunwind/LICENSE.TXT",
        ],
    ),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if path.is_symlink() or not path.is_file() or digest(path) != expected:
        raise ValueError(f"unverified source input {path.name}")


def fetch(cache, name, url, expected):
    path = cache / name
    if not path.exists():
        print(f"Downloading {name}", flush=True)
        with TemporaryDirectory(dir=cache) as tmp:
            part = Path(tmp) / name
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=120) as src, part.open("wb") as dst:
                        shutil.copyfileobj(src, dst, 1024**2)
                    verify(part, expected)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            part.replace(path)
    verify(path, expected)
    print(f"Verified {name}", flush=True)


def notices(cache, path):
    with path.open("wb") as dst:
        dst.write(
            b"Hallucinux guest and browser toolchain notices\n\n"
            b"unkernel and kwemu copyright (C) 2026 Pooya Parsa <pooya@pi0.io>.\n"
            b"Upstream THIRD-PARTY.md covers additional unkernel features outside this guest.\n"
        )
        for name, (root, entries) in NOTICES.items():
            wanted = {f"{root}/{entry}" for entry in entries}
            with tarfile.open(cache / name, "r|*") as archive:
                for member in archive:
                    if member.name not in wanted or not member.isfile():
                        continue
                    dst.write(f"\n\n---- {member.name} ----\n\n".encode())
                    with archive.extractfile(member) as src:
                        shutil.copyfileobj(src, dst)
                    wanted.remove(member.name)
                    if not wanted:
                        break
            if wanted:
                raise ValueError(f"missing notices in {name}: {sorted(wanted)}")


def write_file(archive, name, data, mode=0o644):
    # ZipInfo's fixed timestamp keeps run time and host metadata out of the archive.
    entry = ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = (0o100000 | mode) << 16
    archive.writestr(entry, data, compress_type=ZIP_DEFLATED)


def recipes(cache, output):
    with ZipFile(output / "hallucinux-guest.zip", "w") as archive:
        for name, sha in OVERLAY:
            verify(ROOT / name, sha)
            write_file(archive, name, (ROOT / name).read_bytes())
    prefix = f"aports-{ALPINE}/main/busybox/"
    with ZipFile(output / "alpine-busybox-1.37.0-r32.zip", "w") as archive:
        with tarfile.open(cache / "alpine.tar.gz", "r|gz") as source:
            for member in source:
                if not member.name.startswith(prefix):
                    continue
                name = member.name[len(prefix) :]
                if not member.isfile() or not name or "/" in name or name in (".", ".."):
                    raise ValueError("unexpected Alpine BusyBox source path")
                with source.extractfile(member) as src:
                    write_file(archive, "main/busybox/" + name, src.read(), member.mode & 0o777)
        if len(archive.namelist()) != 81:
            raise ValueError("incomplete Alpine BusyBox recipe")


def publish(output, cache):
    target = output / "sources"
    if target.exists():
        raise FileExistsError(f"expected a fresh sources directory at {target}")
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in DOWNLOADS.items():
        fetch(cache, name, url, sha)
    with TemporaryDirectory(dir=output) as temp:
        staged = Path(temp) / "sources"
        staged.mkdir()
        for name in (LINUX, "unkernel.tar.gz", BUSYBOX, MICROPYTHON):
            shutil.copyfile(cache / name, staged / name)
        recipes(cache, staged)
        notices(cache, staged / "NOTICES.txt")
        (staged / "SHA256SUMS.txt").write_text(
            "".join(f"{digest(path)}  {path.name}\n" for path in sorted(staged.iterdir()))
        )
        staged.rename(target)
    print(f"Source downloads ready in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Pages staging directory")
    parser.add_argument("--cache", type=Path, help="reuse verified upstream downloads")
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        publish(args.output, args.cache or Path(temporary))
