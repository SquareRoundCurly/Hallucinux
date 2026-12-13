# Goal 008: minimal real Linux target

Status: **minimal source build, independent Wasm validation and conventional
BusyBox boot passed; neural kernel boot not yet performed** (2026-12-12). This document does
not replace the completion criteria in Goal 008. A small isolated kernel routine,
the Wasm initialization function, or a weights archive alone does not meet them.

The final experiment remains a small LLM containing this persistent neural Linux
VM and trained to invoke it as its Bash workspace. The Linux computation must run
through our frozen tensor circuits; invoking a conventional kernel or ARM64
emulator from the host is not an implementation of that objective.

## Verified artifact

The neural compilation target is
`artifacts/unkernel/minimal-build/output/kernel/vmlinux32.wasm`, SHA-256
`feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca`.
It is a complete linked kernel, with the BusyBox root image in ordinary Wasm
data. There is no `unkernel.initrd` custom section or external initrd dependency.
The [verified target record](../../examples/unkernel/minimal/verified-target.json)
preserves source/tool/input digests, the import signatures, complete opcode
inventory and measured checks; detailed local reports live under the build's
`output/` directory.

| Metric | Published UP module | Minimal built module |
| --- | ---: | ---: |
| Module bytes | 11,081,691 | 3,721,341 |
| Defined functions | 15,849 | 4,864 |
| Function imports | 83 | 17 |
| Static instructions | 3,812,108 | 860,213 |
| Distinct opcodes | 131 | 131 |
| Table entries | 8,829 | 2,241 |
| Data segments / bytes | 36 / 1,594,345 | 32 / 1,898,039 |

This is 77.4% fewer static instructions, while retaining the same number of
distinct opcodes. Module byte sizes include different root-image packaging:
the published module carries a compressed initrd in a custom section; the
minimal module carries its uncompressed cpio inside data segments. It has six
i64 globals (two mutable), unshared memory32 with a 179-page import minimum and
65,536-page maximum, and a fixed funcref table. The largest function has 33,783
instructions; the largest locals-plus-parameters count is 69. These are static
requirements, not a neural boot execution budget.

Wasmtime independently validated the module. Node 24.21.0 booted it with
`--initrd none`, one CPU, no JIT/network/vsock/host mounts, then passed all of:
real Linux identity, `/init` output, persistent file write/read, integer arithmetic
(`42`), child shell execution and poweroff. The tests passed at **48, 24 and
16 MiB guest RAM**. The first 48 MiB run took 0.121 seconds of host wall time;
its kernel printed `/init` at 0.016471 seconds and poweroff at 0.054198 seconds.
These are conventional single-run measurements, not neural execution or stable
performance benchmarks. Sixteen MiB is the lowest tested allocation, not an
absolute minimum or a guarantee for larger workloads.

```text
Linux neural-linux 7.3.8+ #98edca902070 Tue Dec  8 09:12:39 UTC 2026 aarch64 Linux
NEURAL_LINUX_INIT
WORKSPACE_PERSIST_OK
42
CHILD_EXEC_OK
```

The reduced module still needs floating point. Its complete retained FP-related
set is `f32.const`, `f32.demote_f64`, `f32.div`, `f32.gt`, `f32.lt`,
`f32.reinterpret_i32`, `f32.sqrt`, `f32.store`, `f64.add`, `f64.const`, `f64.div`,
`f64.eq`, `f64.gt`, `f64.lt`, `f64.mul`, `f64.promote_f32`,
`f64.reinterpret_i64`, `f64.sqrt`, `f64.store`, `f64.sub`,
`i32.reinterpret_f32` and `i64.reinterpret_f64`.

The [host ABI experiment](008-host-abi.md) now records all 17 exact import
signatures and their pinned semantics, with a reproducible conventional trace
through shell commands and shutdown. Its compact 13-call first-console replay
contains typed arguments/results, external byte patches, and full pre/post RAM
hashes. This supplies independent entry-test evidence; it does not demonstrate
neural entry or boot.

Its conservative `_start` closure contains 4,747 functions and 747,559 static
instructions. Start plus all function exports retains 4,860 functions and
859,773 instructions; including every exported-table target retains **all**
4,864 functions and 860,213 instructions. The full model must cover that complete
module; reachability is not permission to omit floating point or cold paths.

## Target contract

Build the real unkernel Linux port with its ARM64 user-mode emulator, one CPU,
unshared memory32, and JIT **compiled out**. Retain ELF execution, fork/exec,
signals, virtual memory, scheduling, console input/output, and a writable
initramfs root containing the pinned static ARM64 BusyBox. The first userspace
target is an interactive `/bin/sh` on `hvc0`; two commands must observe the same
filesystem and process state. No distribution image, external disk, host mount,
network, vsock command service, graphics, audio, USB, Bluetooth, or camera is
needed. Host transport is console stdin/stdout, not the SDK's `vm.exec()` service.

The unit compiled into weights is **the entire resulting Wasm module**, including
all retained functions, tables, globals, data, initialization, and semantics.
The immutable initramfs is compiled into Linux through `INITRAMFS_SOURCE`, so its
bytes are ordinary Wasm data and become part of the weight initializer. The
artifact also carries the ABI/configuration identity. Mutable guest RAM,
Wasm operand/control/call stacks, and suspended task contexts are runtime state,
not immutable weights. Saving a running workspace must preserve that state.

The 16 MiB profile is available for initial neural entry/boot tests, reducing RAM
state to one third of the original 48 MiB baseline. The module's 179-page import
minimum is only an instantiation bound; it does not demonstrate a usable Linux
workspace at that size. Memory growth/workload headroom and neural throughput
must be measured separately.

## Pinned inputs and source build

| Input | Exact identity |
| --- | --- |
| unkernel source | `8c60aa603a3e57e385b2abc7217702faf9a6cf81` |
| Linux base | `5c986616994475d0e5f56f22dfddd2fadcd2c07b` (v7.3.8) plus that checkout's ordered `kernel/patches/linux/series` |
| Patched linker source | LLVM `llvmorg-22.1.8`, commit `ca7933e47d3a3451d81e72ac174dcb5aa28b59d1`, plus that checkout's `kernel/patches/llvm` |
| Binaryen | 133; x86_64 release SHA-256 `2dc9c7813f5375db93d96ead4b78222fcc3e2677bbb832297af4797782a37489` |
| Zig | 0.16.0, x86_64 archive SHA-256 `70e49664a74374b48b51e6f3fdfbf437f6395d42509050588bd49abe52ba3d00` |
| BusyBox | Alpine 3.24 aarch64 `busybox-static-1.37.0-r32.apk`, SHA-256 `677be92640c267bb276d96701dbda9c771fcfea7a08a8b7b43d3b2c67e520834` |

The build manifest records the expanded `.config`, executable and input digests,
cpio contents, and resulting module. The local Ubuntu package set is separately
pinned; the measured compiler is Clang 21.1.8 with compatible host LLVM21 shared
libraries. This is a pinned recipe for the measured host profile, not a hermetic
cross-platform toolchain.

The [pinned build script](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/kernel/build.sh)
uses Clang and LLVM utilities from the host, builds **lld only**, and patches its
Wasm GNU linker-script support and weak-signature/memory handling. A stock
`wasm-ld` is not a substitute. Its documented toolchain is Clang >=21 (22 tested),
patched lld 22.1.8, Zig 0.16, and Binaryen 133. The lld CMake build selects Release,
WebAssembly, assertions, and disables LLVM tests/examples/benchmarks. The final
lowering uses `wasm-opt -g --memory64-lowering --table64-lowering -O2`;
**i64 values and signatures remain i64**.

The reproducible helper and actual inputs are now in
[`scripts/build_minimal_unkernel.py`](../../scripts/build_minimal_unkernel.py) and
[`examples/unkernel/minimal/`](../../examples/unkernel/minimal/README.md).
It provisions tools under the ignored build directory, applies the pinned Linux
patches, replaces its defconfig, adds a Zig library-only build step, and records
the artifacts. The underlying kernel build environment is:

```sh
KW_SMP=0 KWEMU_JIT=0 KW_RELEASE=1 JOBS=2 \
  KSRC=/absolute/path/to/patched-linux \
  KOUT=/absolute/path/to/minimal-output \
  KW_BASE_OUT=/absolute/path/to/minimal-initramfs \
  ./kernel/build.sh kernel
```

The helper supplies its separately built, verified no-JIT library via `KWEMU`.
It also puts the cpio digest in `neural_initramfs.sha256` in the kernel source
tree, so upstream's build ID includes the built-in root image. Prepare `KSRC` at the Linux
base, apply the pinned patch series in its listed order, and create its
`kw-arm64-user` branch before invoking it. Use a separate source worktree and
replace `arch/wasm/configs/kw_defconfig` with the minimal variant described below;
retain that diff in the manifest. The build re-runs `kw_defconfig` when stale and
checks its explicit choices, so editing only the generated `.config` is neither
durable nor sufficient. A carefully recorded extra configuration fragment in the
build's `frags` array is an alternative, requiring a recorded build-script diff.

Do not set `KWEMU=none`: it links a stub that cannot execute user programs.
Do not provide a prebuilt `KWEMU` library without independently verifying its
flags: that override bypasses `KWEMU_JIT=0`. Runtime `--no-jit` does not remove
the JIT emitter, signatures, or imports. `KW_SMP=0` avoids the SMP bundle;
the UP Kconfig must also have `CONFIG_SMP` unset. Run explicit `kernel` and
initramfs steps, not upstream `all`, which also builds disks and distributions.

The default base initramfs starts network preparation and a vsock terminal
service from its [inittab](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/guest/base/initramfs/etc/inittab).
For this target, package only the pinned BusyBox, applet symlinks, required empty
mount directories, and a small `/init` that mounts devtmpfs, proc, sysfs and tmpfs,
then executes BusyBox init. Use `hvc0::respawn:-/bin/sh` in `/etc/inittab` and no
vsock/network startup action. Store this text and deterministic cpio metadata in
the build manifest. This is a real Linux userspace, not a Wasm replacement shell.
The [BusyBox input pin](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/guest/base/pins.sh)
is independent of any distribution image. An uncompressed cpio avoids adding an
initramfs compression requirement. Start with `console=hvc0 rdinit=/init`.

## Verified configuration

Use the [pinned `kw_defconfig`](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/kernel/patches/linux/wasm-add-kw_defconfig.patch)
as the baseline and remove unnecessary feature groups. The checked-in minimal
defconfig expanded to 166 enabled symbols, retained every explicit choice, and
passed the conventional boot checks above. The full expanded config's digest is
in the target record. Obsolete child `=y` entries are removed with their parents.

| Keep enabled | Reason |
| --- | --- |
| `MMU`, `64BIT`, `WASM` and the port's mandatory selects | Real ARM64 ELF userspace and page tables; this port does not support its earlier NOMMU/Wasm-userspace mode |
| `BLK_DEV_INITRD`, `BINFMT_ELF`, `BINFMT_SCRIPT` | Initial root, BusyBox binary, `/init` script |
| `DEVTMPFS`, `DEVTMPFS_MOUNT`, `TTY`, `HVC_WASM` | `/dev` and console shell |
| `PROC_FS`, `SYSFS`, `TMPFS`, `PRINTK` | Kernel visibility, basic writable workspace and boot evidence |
| `KW_PARK`, mandatory task/timer/IRQ infrastructure | Retain upstream task parking initially; do not casually remove restartable task lifecycle behavior |

The following groups are disabled directly or through their parent options:

```text
SMP MODULES KALLSYMS BPF_SYSCALL IO_URING
CGROUPS NAMESPACES CHECKPOINT_RESTORE PSI TASKSTATS TASK_XACCT TASK_IO_ACCOUNTING
SYSVIPC POSIX_MQUEUE KCMP USERFAULTFD COREDUMP
SWAP ZSMALLOC ZRAM ZSWAP
SECCOMP SECURITY BINFMT_MISC
NET NETDEVICES NETFILTER BRIDGE VSOCKETS KWVSOCK BT BT_KWBT KWNET
BLOCK BLK_DEV_LOOP BLK_DEV_KWBLK IOMMU_SUPPORT
INPUT INPUT_KWINPUT SERIAL_KWSERIAL
FB FB_KWFB DRM DRM_VIRTIO_GPU DRM_VIRTIO_GPU_KMS
KWSHM UDMABUF SOUND SND SND_KWSND
MEDIA_SUPPORT VIDEO_KWCAM USB_SUPPORT USB USB_KWUSB_HCD
VIRTIO_MENU KWVIRTIO
EXT4_FS FS_VERITY FANOTIFY AUTOFS_FS OVERLAY_FS FUSE_FS
EROFS_FS SQUASHFS MSDOS_FS VFAT_FS EXFAT_FS ISO9660_FS
NETWORK_FILESYSTEMS NET_9P 9P_FS
```

`UNIX98_PTYS` remains enabled. Further configuration changes require a new
artifact digest, audit and boot evidence. All optional device and JIT imports
vanished, but ARM64 floating-point emulation remains. Preserve every retained
operation or change and revalidate the source target explicitly; never skip an
unsupported opcode.

## Host boundary

The actual reduced module imports four `unkernel` functions, 13 WASI functions
and `env.memory`. All signatures are recorded in the verified target JSON.
`wasm_cpu_count`, `wasm_init_flag`, SMP, device and JIT hooks are absent.

| Interface | Allowed host responsibility |
| --- | --- |
| `env.memory` | Allocate the declared guest state; initialization/data writes must be reflected in the model's memory state |
| WASI `args_sizes_get`, `args_get` | Supply immutable kernel command line |
| WASI `fd_prestat_get`, `path_open`, `fd_filestat_get`, `fd_read`, `fd_close` | Retained optional external-initrd file ABI; the selected profile exposes no external initrd. `fd_read` transports console stdin. The built-in root is unpacked by Linux itself. |
| WASI `fd_write`, `poll_oneoff`, `sched_yield`, `proc_exit` | Console output, input/timer waiting, cooperative suspension and recorded termination |
| WASI `clock_time_get`, `random_get` | External time/entropy inputs; record or inject deterministically for comparisons |
| `wasm_driver_console_size` | Console dimensions |
| `wasm_switch_to` | Suspend/resume **neural** frames/stacks for tasks; initialize new task entry through neural `ret_from_fork` |
| `wasm_snapshot_point`, `wasm_dump_stacktrace` | Model-bound persistence and diagnostics, retaining explicit ABI behavior |

The [pinned kernel interface](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/.agents/kernel.md)
and [parking protocol](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/.agents/kernel/parking.md)
explain why saving just raw RAM is insufficient for arbitrary suspended execution:
the conventional runtime holds continuations on Wasm stacks. Our runtime must
store those continuations as its own machine state, or snapshot only at a proven
parking boundary. The neural VM does not delegate task execution, syscalls, ARM64
instructions, Wasm interpretation, or Linux filesystem computation to the host.
Unused device imports cannot silently become successful no-ops; remove them in
the source build or give them an explicit absent-device ABI that is tested.

## Measured reachability of the published module

Analysis input is the unchanged Goal 007 UP artifact, SHA-256
`00c447f7a6ff672b773d002b7e917982f436cf188a5a858f680d78798e084b69`,
11,081,691 bytes. Reproduce with:

```sh
.venv/bin/python scripts/analyze_unkernel_reachability.py \
  artifacts/unkernel/unkernel-up.wasm \
  --report artifacts/unkernel/entry-reachability.json
```

The script consumes actual instruction immediates, includes every direct call,
and expands every indirect call to all initialized table targets with the same
structural parameter/result types. The artifact has 8,828 element entries and
8,441 unique function targets. It contains no table mutation or reference-call
instructions. The analysis assumes the host does not change the table or call
unlisted functions. It fails closed for imported/mutated tables or reference
calls; it does not rewrite a binary or predict dynamically executed instruction
counts.

| Roots | Defined functions retained | Function imports reached | Static instructions retained |
| --- | ---: | ---: | ---: |
| Wasm start `__wasm_init_memory` (#83) | 1 | 0 | 13 |
| `_start` (#148), indirect targets included | 15,661 | 82 | 3,504,375 |
| `kw_resume` (#146) | 15,628 | 76 | 3,485,353 |
| `ret_from_fork` (#147) | 15,793 | 77 | 3,787,489 |
| Start plus all four function exports | 15,834 | 83 | 3,810,449 |
| Above plus every publicly exported table target | **15,849 (all)** | **83 (all)** | **3,812,108 (all)** |

Ignoring indirect calls falsely suggests `_start` needs just 1,975 functions and
535,619 instructions. That is not a sound kernel reduction. Even under the
narrower export-root contract, conservative pruning removes only 15 defined
functions and 1,659 static instructions. Preserving the public table removes
nothing. Removing device/JIT behavior requires source configuration or a separate
proven specialization; binary call-graph pruning is not a practical substitute.

The authentic first initialization test is function #83, which clears bytes
`[1687552,1691648)` and `[1691648,11454964)`, then performs a zero-length fill at
`11454964`. This requires correct bulk-memory bounds/zero-length semantics and
memory above 64 KiB, but no host import. Compare raw final memory against an
independent engine, including surrounding sentinels. An initialization pass is
**not Linux entry or boot**. The next actual entry test is `_start`, followed by
the first genuine console event; its dynamic prefix can be a useful checkpoint,
but its conservative static closure is already nearly the entire kernel.

In this published binary, `_start` begins with 34 straight-line instructions
before its first call (`init_cgroup_root`, instruction index 34). They initialize
the i64 globals, read `memory.size`, and write boot state using i64 loads/stores,
conversions and shifts. That prefix is a useful exact state-comparison checkpoint
once global and i64 memory semantics exist. The first top-level `_printk` call
appears at static instruction index 281, but earlier conditional warning paths
can call it too, and buffered printk is not proof of a host console event. Run
until a real `fd_write` event to establish the first console milestone; do not
infer it from static call ordering.

## Local resources and remaining uncertainty

At the initial audit on 2026-12-12, this filesystem had about 938 GiB available and
61 GiB RAM (48 GiB then available). The local
unkernel artifacts occupied about 50 MiB. `make`, CMake, Ninja, GCC, Python and
Node were present; Clang, `wasm-ld`, Zig, Bison and Flex were not found on PATH.
Since then, checksum-pinned Ubuntu Clang 21.1.8/LLVM tools, m4, Bison and Flex
(25.6 MB package download) were extracted locally; they use the host's compatible
LLVM21 shared libraries. Zig 0.16.0 and Binaryen 133 were downloaded and verified.
No system package installation was performed. The Linux and LLVM source pins
were obtained and their upstream patch sets applied. The linker build completed
in about 28 minutes including its source fetch, with two Ninja jobs. The complete
local build area occupies about 5.4 GiB; the resulting linker is 81,864,488 bytes.

The no-JIT kernel CPU library built in 31.12 seconds at two jobs, producing a
238 KiB archive. Its Wasm object contains 161 functions, 110,103 instructions and
no JIT imports. It retains f32/f64 square root and division, f64 arithmetic,
comparisons, constants, reinterpretation, promotion/demotion and stores; removing
JIT does not eliminate floating-point semantics. The final minimal config has
166 enabled symbols and zero explicit-choice mismatches. Linux object compilation
after the final reduction took 65.99 seconds, and final link/lowering/bundling
took 3.98 seconds. These stages reused earlier configuration/build products;
they are not a clean end-to-end kernel benchmark. An incremental rebuild with
Binaryen limited to two cores reproduced the exact module digest.

The 1,119,232-byte deterministic cpio has SHA-256
`def98001f9b644f6f57c9c39fae7b0108a1580930118db2361e22cbbb263b393`.
Rebuilding it produced the same digest, and its metadata was independently read
with `cpio`. The custom kernel then passed all workspace checks at 48, 24 and
16 MiB with `--initrd none`, demonstrating that Linux unpacks its built-in image.
The host did not supply the root image or run its shell commands on Linux's behalf.

Peak build/runtime RSS, an absolute minimum RAM bound, larger-workload headroom
and neural boot runtime remain unmeasured. The next evidence is complete frozen
weight compilation/coverage and actual neural entry/console execution, followed
by the same persistent BusyBox command tests. A separately verified 13-instruction
initialization probe does not establish those milestones.
