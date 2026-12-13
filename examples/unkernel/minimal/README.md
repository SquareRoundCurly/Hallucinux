# Minimal unkernel source target

These are inputs to `scripts/build_minimal_unkernel.py`, not a claim of neural
kernel execution. The target is the pinned real Linux/ARM64-emulator port with
one CPU, no JIT, and a BusyBox console workspace. The generated deterministic
cpio is compiled into the Wasm data through `CONFIG_INITRAMFS_SOURCE`.

From the project root on the measured Ubuntu 26.04 x86_64 host:

```sh
.venv/bin/python scripts/build_minimal_unkernel.py all
```

The helper downloads pinned inputs, extracts build tools locally, prepares source,
builds the patched linker and no-JIT CPU library with two jobs, builds Linux,
records artifacts, audits/validates the module, and runs an independent
conventional console test with `--initrd none`. It does not install system
packages. All large files and logs go under `artifacts/unkernel/minimal-build/`.
Individual stages can resume work: `tools`, `prepare`, `linker`, `kwemu`,
`initramfs`, `kernel`, `manifest`, `audit`, `baseline`.

The local Ubuntu package set is pinned in `ubuntu-packages.json`. The host must
already have compatible Ubuntu runtime libraries, GCC/C++ headers, Git, Make,
CMake, Ninja, Node with JSPI, Python and the project's development environment.
In particular, the downloaded Clang/LLVM tools use the host's LLVM21 shared
libraries. This is a reproducible recipe for that host profile, not a hermetic
cross-platform toolchain. Package archives are verified before extraction.

The only unkernel build-graph change adds a `neural-kernel-lib` Zig step, allowing
the no-JIT kernel library to build without the optional test/native/JIT harnesses.
The kernel's hand-written defconfig is replaced by this directory's config.
The root-image digest is recorded in the source tree so upstream's kernel build
ID changes when the built-in root image changes.
The helper retains these changes in its ignored source worktrees; it does not
modify the upstream repository or publish anything.

`init`, `inittab` and `profile` supply a console shell without the upstream base
image's network/vsock services. BusyBox itself comes from the checksum-pinned
Alpine static aarch64 package, not from host execution or a substitute shell.
The cpio includes deterministic root-owned metadata, `/dev/console`, `/dev/null`
and the `/bin/sh` symlink; no root permission is needed to generate device-node
records. The neural target is `output/kernel/vmlinux32.wasm`, not the optional
SDK bundle that may be generated alongside it.

See [the target experiment](../../../docs/experiments/008-minimal-kernel-target.md)
for the measured status, constraints and evidence.

The verified 3,721,341-byte target and its complete opcode/import inventory are
identified in [verified-target.json](verified-target.json). Conventional console
workspace checks passed at 48, 24 and 16 MiB RAM. Re-run a selected conventional
profile with `baseline --memory-mib 16`; these checks do not execute neural weights.

After the build, `node scripts/trace_unkernel_host.mjs` verifies the pinned host
source files in `host-source-files.json` and runs the same conventional workspace
with deterministic external clock, entropy and console input. It records all
host calls plus a 13-call replay through the first actual Linux console bytes.
`host-trace-summary.json` and `first-console-replay.json` retain compact evidence;
large RAM images and the complete journal remain ignored build artifacts.
See [the host ABI contract](../../../docs/experiments/008-host-abi.md) for exact
import semantics, task continuation behavior, replay phases and untested paths.
