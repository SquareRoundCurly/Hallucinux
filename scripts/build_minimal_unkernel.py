"""Build the pinned console-only unkernel target locally; no system installation.

Ubuntu 26.04 x86_64 host helper. Downloads are checksum/commit pinned. Build
outputs, local tools and source checkouts live beneath artifacts/ by default.
The conventional boot check is independent evidence, never a neural runtime.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "examples/unkernel/minimal"
UNKERNEL = "8c60aa603a3e57e385b2abc7217702faf9a6cf81"
LINUX = "5c986616994475d0e5f56f22dfddd2fadcd2c07b"
ZIG_FILE = "zig-x86_64-linux-0.16.0.tar.xz"
ZIG_SHA = "70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00"
BUSYBOX_FILE = "busybox-static-1.37.0-r32.apk"
BUSYBOX_SHA = "677be92640c267bb276d96701dbda9c771fcfea7a08a8b7b43d3b2c67e520834"
ORIGINAL_BUILD = ROOT / "artifacts/unkernel/minimal-build"
# The linker embeds its patched Git revision in the kernel banner. Match the
# patch commits of the original toolchain when provisioning a new build tree.
LLVM_PATCH_DATE = "1797093980 +0100"
LIB_STEP = (
    '    b.step("neural-kernel-lib", "Build only the kernel CPU library")'
    ".dependOn(&b.addInstallArtifact(lib_wasm, .{}).step);\n"
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def python_entries(binary):
    """Install a single ARM64 executable and an alias usable even outside the shell."""
    data = binary.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01" or data[16:20] != b"\x02\x00\xb7\x00":
        raise ValueError("expected an AArch64 Linux executable")
    return [
        ("bin/micropython", stat.S_IFREG | 0o755, data, 0, 0),
        ("bin/python", stat.S_IFLNK | 0o777, b"micropython", 0, 0),
        (
            "etc/micropython.LICENSES",
            stat.S_IFREG | 0o644,
            (binary.parent.parent / "LICENSES").read_bytes(),
            0,
            0,
        ),
    ]


class Build:
    def __init__(self, path, *, micropython=None, jobs=2):
        self.path = path.resolve()
        if micropython is not None and self.path == ORIGINAL_BUILD.resolve():
            raise ValueError("use a separate --build-root for the MicroPython guest")
        self.micropython = micropython
        self.source = self.path / "unkernel"
        self.linux = self.source / "vendor/src/linux-wasm-kernel"
        self.tools = self.path / "toolchain"
        self.downloads = self.path / "downloads"
        self.output = self.path / "output"
        self.env = os.environ.copy()
        if self.micropython:
            # Upstream hashes a binary Git diff (including abbreviated blob IDs)
            # into the Linux build number. Limit the override to build subprocesses.
            index = int(self.env.get("GIT_CONFIG_COUNT", "0"))
            self.env["GIT_CONFIG_COUNT"] = str(index + 1)
            self.env[f"GIT_CONFIG_KEY_{index}"] = "core.abbrev"
            self.env[f"GIT_CONFIG_VALUE_{index}"] = "9"
            self.env.pop("WASM_OPT", None)
        self.env.update(
            PATH=f"{self.tools}/usr/lib/llvm-21/bin:{self.tools}/usr/bin:{self.env['PATH']}",
            BISON_PKGDATADIR=str(self.tools / "usr/share/bison"),
            M4=str(self.tools / "usr/bin/m4"),
            ZIG=str(self.tools / "zig-x86_64-linux-0.16.0/zig"),
            ZIG_GLOBAL_CACHE_DIR=str(self.path / "zig-cache"),
            JOBS=str(jobs),
            BINARYEN_CORES="2",
            KW_SMP="0",
            KWEMU_JIT="0",
            KW_RELEASE="1",
            KSRC=str(self.linux),
            KOUT=str(self.output / "kernel"),
            KW_BASE_OUT=str(self.output / "initramfs"),
        )
        for directory in (self.path, self.downloads, self.output):
            directory.mkdir(parents=True, exist_ok=True)

    def run(self, args, *, cwd=None, log=None):
        args = [str(x) for x in args]
        started = time.monotonic()
        description = " ".join(args)
        print("Running:", description[:1000], "..." if len(description) > 1000 else "", flush=True)
        if log:
            with (self.path / log).open("wb") as stream:
                result = subprocess.run(
                    args, cwd=cwd, env=self.env, stdout=stream, stderr=subprocess.STDOUT
                )
            with (self.path / "steps.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "command": args,
                            "cwd": str(cwd),
                            "wall_seconds": time.monotonic() - started,
                            "exit_code": result.returncode,
                            "log": log,
                        }
                    )
                    + "\n"
                )
            if result.returncode:
                print("\n".join((self.path / log).read_text(errors="replace").splitlines()[-30:]))
            result.check_returncode()
        else:
            subprocess.run(args, cwd=cwd, env=self.env, check=True)

    def fetch(self, url, filename, expected):
        path = self.downloads / filename
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".download")
            urllib.request.urlretrieve(url, temporary)
            if sha(temporary) != expected:
                raise ValueError(f"download checksum mismatch: {url}")
            temporary.replace(path)
        if sha(path) != expected:
            raise ValueError(f"cached checksum mismatch: {path}")
        return path

    def provision(self):
        for row in json.loads((INPUTS / "ubuntu-packages.json").read_text()):
            path = self.fetch(
                "https://archive.ubuntu.com/ubuntu/" + row["repository_path"],
                row["file"],
                row["sha256"],
            )
            self.run(["dpkg-deb", "--extract", path, self.tools])
        path = self.fetch("https://ziglang.org/download/0.16.0/" + ZIG_FILE, ZIG_FILE, ZIG_SHA)
        if not Path(self.env["ZIG"]).exists():
            with tarfile.open(path) as archive:
                archive.extractall(self.tools, filter="data")
        self.run(
            [
                "clang",
                "--target=wasm64-unknown-unknown",
                "-c",
                "-x",
                "c",
                "/dev/null",
                "-o",
                "/dev/null",
            ]
        )

        if not (ROOT / "artifacts/unkernel/package/dist/cli.mjs").exists():
            self.run(
                [sys.executable, ROOT / "scripts/fetch_unkernel.py"], log="baseline-sdk-fetch.log"
            )

    def checkout(self, directory, url, commit):
        if not (directory / ".git").exists():
            directory.mkdir(parents=True, exist_ok=True)
            self.run(["git", "init", "-q", directory])
            self.run(["git", "-C", directory, "remote", "add", "origin", url])
        exists = (
            subprocess.run(
                ["git", "-C", str(directory), "cat-file", "-e", commit],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
        if not exists:
            self.run(["git", "-C", directory, "fetch", "--depth", "1", "origin", commit])
        head = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--verify", "HEAD"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if head.returncode:
            self.run(["git", "-C", directory, "checkout", "--detach", commit])
        self.run(["git", "-C", directory, "merge-base", "--is-ancestor", commit, "HEAD"])

    def prepare(self):
        self.checkout(self.source, "https://github.com/pithings/unkernel.git", UNKERNEL)
        self.checkout(
            self.linux, "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git", LINUX
        )
        branch = subprocess.run(
            ["git", "-C", str(self.linux), "rev-parse", "--verify", "kw-arm64-user"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if branch.returncode:
            patches = self.source / "kernel/patches/linux"
            series = (patches / "series").read_text().splitlines()
            self.run(
                [
                    "git",
                    "-C",
                    self.linux,
                    "-c",
                    "user.name=neural-vm-build",
                    "-c",
                    "user.email=build@localhost",
                    "am",
                    *[patches / name for name in series if name],
                ],
                log="linux-patches.log",
            )
            self.run(["git", "-C", self.linux, "branch", "kw-arm64-user"])
        shutil.copyfile(INPUTS / "kw_defconfig", self.linux / "arch/wasm/configs/kw_defconfig")
        zig = self.source / "build.zig"
        text = zig.read_text()
        if LIB_STEP not in text:
            anchor = "    b.installArtifact(lib_wasm); // zig-out/lib/libkwemu.a\n"
            if text.count(anchor) != 1:
                raise ValueError("unexpected upstream Zig build layout")
            zig.write_text(text.replace(anchor, anchor + LIB_STEP))

    def linker(self):
        if self.micropython:
            self.env["GIT_COMMITTER_DATE"] = LLVM_PATCH_DATE
            # Preinstall the pinned release before upstream probes the host PATH.
            self.run(["./kernel/build.sh", "binaryen"], cwd=self.source, log="binaryen.log")
        self.run(["./kernel/build.sh", "toolchain"], cwd=self.source, log="toolchain-build.log")

    def kwemu(self):
        self.run(
            [
                self.env["ZIG"],
                "build",
                "neural-kernel-lib",
                "-Dkwemu-jit=false",
                "-j2",
                "--prefix",
                self.output / "kwemu",
            ],
            cwd=self.source,
            log="kwemu-build.log",
        )

    def kernel(self):
        self.env["KWEMU"] = str(self.output / "kwemu/lib/libkwemu.a")
        # Upstream's build ID includes untracked source files. Include the
        # built-in root image's identity even though its cpio lives in KOUT.
        (self.linux / "neural_initramfs.sha256").write_text(
            sha(self.output / "kernel/neural-initramfs.cpio") + "\n"
        )
        self.run(["./kernel/build.sh", "kernel"], cwd=self.source, log="kernel-build.log")
        built = {
            str(path.relative_to(self.path)): sha(path)
            for path in (
                self.output / "kernel/vmlinux32.wasm",
                self.output / "kernel/.config",
                self.output / "kernel/neural-initramfs.cpio",
                self.output / "kwemu/lib/libkwemu.a",
                self.linux / "arch/wasm/configs/kw_defconfig",
            )
        }
        (self.output / "successful-build.json").write_text(json.dumps(built, indent=2) + "\n")

    def initramfs(self):
        apk = self.fetch(
            "https://dl-cdn.alpinelinux.org/alpine/v3.24/main/aarch64/" + BUSYBOX_FILE,
            BUSYBOX_FILE,
            BUSYBOX_SHA,
        )
        with tarfile.open(apk, "r:gz", ignore_zeros=True) as archive:
            members = [x for x in archive if x.name.endswith("bin/busybox.static")]
            if len(members) != 1:
                raise ValueError("expected exactly one pinned static BusyBox")
            busybox = archive.extractfile(members[0]).read()
        entries = []
        for name in (".", "bin", "dev", "etc", "proc", "sys", "tmp", "run", "root"):
            entries.append((name, stat.S_IFDIR | (0o1777 if name == "tmp" else 0o755), b"", 0, 0))
        entries.extend(
            [
                ("bin/busybox", stat.S_IFREG | 0o755, busybox, 0, 0),
                ("bin/sh", stat.S_IFLNK | 0o777, b"busybox", 0, 0),
                ("dev/console", stat.S_IFCHR | 0o600, b"", 5, 1),
                ("dev/null", stat.S_IFCHR | 0o666, b"", 1, 3),
            ]
        )
        if self.micropython:
            entries.extend(python_entries(self.micropython))
        for source, target, mode in (
            ("init", "init", 0o755),
            ("inittab", "etc/inittab", 0o644),
            ("profile", "etc/profile", 0o644),
        ):
            entries.append((target, stat.S_IFREG | mode, (INPUTS / source).read_bytes(), 0, 0))
        archive = bytearray()
        for ino, (name, mode, data, major, minor) in enumerate(
            entries + [("TRAILER!!!", 0, b"", 0, 0)], 1
        ):
            name_bytes = name.encode() + b"\0"
            fields = (
                ino,
                mode,
                0,
                0,
                2 if stat.S_ISDIR(mode) else 1,
                0,
                len(data),
                0,
                0,
                major,
                minor,
                len(name_bytes),
                0,
            )
            archive.extend(b"070701" + "".join(f"{field:08x}" for field in fields).encode())
            archive.extend(name_bytes)
            archive.extend(b"\0" * (-len(archive) % 4))
            archive.extend(data)
            archive.extend(b"\0" * (-len(archive) % 4))
        archive.extend(b"\0" * (-len(archive) % 512))
        target = self.output / "initramfs"
        target.mkdir(exist_ok=True)
        (target / "base.cpio").write_bytes(archive)
        kernel_output = self.output / "kernel"
        kernel_output.mkdir(exist_ok=True)
        (kernel_output / "neural-initramfs.cpio").write_bytes(archive)
        (target / "contents.json").write_text(
            json.dumps(
                [
                    {
                        "path": name,
                        "mode": oct(mode),
                        "bytes": len(data),
                        "rdev": [major, minor],
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                    for name, mode, data, major, minor in entries
                ],
                indent=2,
            )
            + "\n"
        )
        print("Initramfs SHA256:", sha(target / "base.cpio"), flush=True)

    def manifest(self):
        files = [
            self.output / "kernel/vmlinux32.wasm",
            self.output / "kernel/.config",
            self.output / "initramfs/base.cpio",
            self.output / "kwemu/lib/libkwemu.a",
        ]
        if not all(path.exists() for path in files):
            raise ValueError("kernel, expanded config, initramfs and kwemu must exist")
        built = json.loads((self.output / "successful-build.json").read_text())
        if any(sha(self.path / name) != checksum for name, checksum in built.items()):
            raise ValueError("build inputs or outputs changed since successful kernel build")
        if sha(files[2]) != sha(self.output / "kernel/neural-initramfs.cpio"):
            raise ValueError("initramfs does not match the one used by the kernel build")
        if (INPUTS / "kw_defconfig").read_bytes() != (
            self.linux / "arch/wasm/configs/kw_defconfig"
        ).read_bytes():
            raise ValueError("configuration template changed since source preparation")
        cpio = {
            row["path"]: row
            for row in json.loads((self.output / "initramfs/contents.json").read_text())
        }
        for source, target in (
            ("init", "init"),
            ("inittab", "etc/inittab"),
            ("profile", "etc/profile"),
        ):
            if sha(INPUTS / source) != cpio[target]["sha256"]:
                raise ValueError("initramfs templates changed since image generation")
        tool_paths = {
            "clang": self.tools / "usr/lib/llvm-21/bin/clang",
            "wasm-ld": self.source / "vendor/toolchain/bin/wasm-ld",
            "wasm-opt": self.source / "vendor/toolchain/binaryen/bin/wasm-opt",
            "zig": Path(self.env["ZIG"]),
        }
        report = {
            "unkernel_source": UNKERNEL,
            "linux_base": LINUX,
            "llvm_base": "ca7933e47d3a3451d81e72ac174dcb5aa28b59d1",
            "zig": {"version": "0.16.0", "archive_sha256": ZIG_SHA},
            "busybox": {"file": BUSYBOX_FILE, "archive_sha256": BUSYBOX_SHA},
            "configuration": {
                "cpus": 1,
                "jit_compiled": False,
                "build_jobs": int(self.env["JOBS"]),
                "initramfs": "built into Wasm data; no external initrd",
            },
            "artifacts": {
                str(path.relative_to(self.path)): {
                    "sha256": sha(path),
                    "bytes": path.stat().st_size,
                }
                for path in files
            },
            "inputs": {
                str((INPUTS / name).relative_to(ROOT)): sha(INPUTS / name)
                for name in ("kw_defconfig", "init", "inittab", "profile", "ubuntu-packages.json")
            },
            "recipe_sha256": sha(Path(__file__)),
            "tools": {
                name: {
                    "sha256": sha(path),
                    "version": subprocess.check_output(
                        [str(path), "version" if name == "zig" else "--version"],
                        env=self.env,
                        text=True,
                    ).splitlines()[0],
                }
                for name, path in tool_paths.items()
            },
            "verification": "Source build only; conventional boot and neural execution separate",
        }
        if self.micropython:
            for name, mode, data, _, _ in python_entries(self.micropython):
                record = cpio.get(name, {})
                if record.get("sha256") != hashlib.sha256(data).hexdigest() or record.get(
                    "mode"
                ) != oct(mode):
                    raise ValueError(f"{name} changed since image generation")
            report["micropython"] = dict(
                binary_sha256=sha(self.micropython),
                executable="/bin/micropython",
                alias="/bin/python",
            )
        elif "bin/micropython" in cpio:
            raise ValueError("supply the --micropython binary used to build this image")
        (self.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")

    def audit(self):
        kernel = self.output / "kernel/vmlinux32.wasm"
        self.run(
            [
                sys.executable,
                ROOT / "scripts/audit_wasm.py",
                kernel,
                "--report",
                self.output / "audit.json",
                "--validate",
            ],
            log="audit.log",
        )
        self.run(
            [
                sys.executable,
                ROOT / "scripts/analyze_unkernel_reachability.py",
                kernel,
                "--report",
                self.output / "reachability.json",
            ],
            log="reachability.log",
        )

    def baseline(self, memory_mib=48):
        kernel = self.output / "kernel/vmlinux32.wasm"
        initramfs = self.output / "initramfs/base.cpio"
        commands = [
            "uname -a",
            "mkdir -p /root/work",
            "echo WORKSPACE_PERSIST_OK > /root/work/state",
            "cat /root/work/state",
            "expr 19 + 23",
            '/bin/sh -c "echo CHILD_EXEC_OK"',
            "poweroff -f",
        ]
        if self.micropython:
            commands[-1:-1] = [
                "readlink /bin/python",
                "micropython -c 'print(sum(range(1,100+1)))'",
                "python -c 'print(sum(i*i for i in range(1,100+1)))'",
                "echo 'print(91*73)' > /tmp/test.py",
                "python /tmp/test.py",
            ]
        args = [
            "node",
            str(ROOT / "artifacts/unkernel/package/dist/cli.mjs"),
            "--kernel",
            str(kernel),
            "--initrd",
            "none",
            "--append",
            "console=hvc0 rdinit=/init",
            "--distro",
            "none",
            "--mem",
            str(memory_mib),
            "--cpus",
            "1",
            "--no-net",
            "--no-jit",
            "--no-vsock",
            "--timeout",
            "15",
            "--input",
            "\\n".join(commands) + "\\n",
        ]
        started = time.monotonic()
        result = subprocess.run(
            args, stdin=subprocess.DEVNULL, capture_output=True, env=self.env, timeout=30
        )
        elapsed = time.monotonic() - started
        text = result.stdout.decode(errors="replace")
        lines = text.splitlines()
        passed = result.returncode == 0 and all(
            marker in lines
            for marker in ("NEURAL_LINUX_INIT", "WORKSPACE_PERSIST_OK", "42", "CHILD_EXEC_OK")
        )
        passed = passed and any(line.startswith("Linux neural-linux ") for line in lines)
        passed = passed and "reboot: Power down" in text
        if self.micropython:
            passed = passed and all(x in lines for x in ("micropython", "5050", "338350", "6643"))
        (self.output / "baseline.stdout.log").write_bytes(result.stdout)
        (self.output / "baseline.stderr.log").write_bytes(result.stderr)
        report = {
            "status": "passed" if passed else "failed",
            "execution": "conventional Node/V8; no neural kernel execution",
            "kernel_sha256": sha(kernel),
            "initramfs_sha256": sha(initramfs),
            "memory_mib": memory_mib,
            "cpus": 1,
            "jit": False,
            "network": False,
            "vsock": False,
            "host_mounts": [],
            "exit_code": result.returncode,
            "process_wall_seconds": elapsed,
            "command": args,
            "checks": [
                "real Linux identity",
                "init",
                "persistent root file",
                "integer arithmetic",
                "child shell exec",
                "poweroff",
            ],
        }
        if self.micropython:
            report["checks"].extend(["python symlink", "micropython -c", "python -c", "script"])
        (self.output / "baseline.json").write_text(json.dumps(report, indent=2) + "\n")
        if not passed:
            raise RuntimeError("conventional baseline failed; inspect output/baseline.*.log")
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=(
            "tools",
            "prepare",
            "linker",
            "kwemu",
            "kernel",
            "initramfs",
            "manifest",
            "audit",
            "baseline",
            "all",
        ),
    )
    parser.add_argument("--build-root", type=Path, default=ORIGINAL_BUILD)
    parser.add_argument(
        "--micropython",
        type=Path,
        help="guest release with bin/micropython and LICENSES, pass the executable path",
    )
    parser.add_argument("--jobs", type=int, default=2, help="parallel kernel compilation jobs")
    parser.add_argument("--memory-mib", type=int, default=48, help="Conventional boot RAM only")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    build = Build(args.build_root, micropython=args.micropython, jobs=args.jobs)
    steps = (
        "tools",
        "prepare",
        "linker",
        "kwemu",
        "initramfs",
        "kernel",
        "manifest",
        "audit",
        "baseline",
    )
    for step in steps if args.step == "all" else (args.step,):
        if step == "baseline":
            if args.memory_mib < 1:
                parser.error("--memory-mib must be positive")
            build.baseline(args.memory_mib)
        else:
            getattr(build, "provision" if step == "tools" else step)()


if __name__ == "__main__":
    main()
