# Goal 008: minimal Linux host ABI and replay

Status (2026-12-12): **pinned host contract inspected; deterministic conventional
boot/console/workspace trace passed**. This is an independent execution oracle,
not neural Linux execution. The target is the complete minimal module described
in [the source-build experiment](008-minimal-kernel-target.md), SHA-256
`feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca`.
The final objective remains a persistent neural Linux workspace grafted into a
small LLM and invoked by that LLM like a Bash tool.

## Boundary and pinned sources

Guest Linux, its scheduler, filesystems, ELF execution and ARM64 user-mode CPU
remain Wasm computation. Host code transports external input/output, clock and
entropy values, owns suspended Wasm continuations, and reports termination. It
must not execute guest opcodes, syscalls, ARM64 instructions or shell commands
on behalf of the neural guest. The built-in initramfs is ordinary weight-backed
data. The optional read-only WASI file map is empty in this profile.

The contract is the implementation at unkernel commit
`8c60aa603a3e57e385b2abc7217702faf9a6cf81`, principally
[kernel.ts](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/js/core/kernel.ts),
[wasi.ts](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/js/core/wasi.ts)
and the [Wasm architecture patch](https://github.com/pithings/unkernel/blob/8c60aa603a3e57e385b2abc7217702faf9a6cf81/kernel/patches/linux/wasm-add-the-Wasm-WebAssembly-architecture.patch).
This document describes that small host implementation, not every behavior of
the general WASI specification. Its 139 JavaScript/TypeScript source-tree files
are checked against pinned Git blob hashes by the trace tool before import.

The module imports unshared `env.memory` plus exactly these 17 functions. The
index is the original Wasm function index. `W` means `wasi_snapshot_preview1`;
`U` means `unkernel`. Pointers in WASI calls are memory32 `i32` values; the
architecture-specific calls retain `i64` pointers/identities. All memory
structures are little endian.

| Index | Namespace/function | Exact Wasm parameter types | Result |
| ---: | --- | --- | --- |
| 0 | U.wasm_switch_to | i64, i64, i32, i32 | i64 |
| 1 | U.wasm_snapshot_point | i32, i64, i64, i64 | i32 |
| 2 | W.random_get | i32, i32 | i32 |
| 3 | U.wasm_dump_stacktrace | i64, i64 | none |
| 4 | W.clock_time_get | i32, i64, i32 | i32 |
| 5 | W.proc_exit | i32 | none |
| 6 | W.fd_write | i32, i32, i32, i32 | i32 |
| 7 | W.fd_read | i32, i32, i32, i32 | i32 |
| 8 | W.poll_oneoff | i32, i32, i32, i32 | i32 |
| 9 | W.sched_yield | none | i32 |
| 10 | W.args_sizes_get | i32, i32 | i32 |
| 11 | W.args_get | i32, i32 | i32 |
| 12 | W.fd_prestat_get | i32, i32 | i32 |
| 13 | W.path_open | i32, i32, i32, i32, i32, i64, i64, i32, i32 | i32 |
| 14 | W.fd_close | i32 | i32 |
| 15 | W.fd_filestat_get | i32, i32 | i32 |
| 16 | U.wasm_driver_console_size | none | i32 |

Unsupported imports must fail explicitly. The trace supplies only imports
declared by the verified module; no optional-device `-ENODEV` fallback is used.
Memory is fixed at 16 MiB in this measured profile. The module itself declares
a 179-page minimum and 65,536-page maximum; fixed allocation is a host profile
choice already exercised by conventional boot.

## Console, arguments, entropy and time

WASI results use `SUCCESS=0`, `AGAIN=6`, `BADF=8`, `INVAL=28`, `NOENT=44`,
`NOTDIR=54` and `ROFS=69` where described below. Invalid pointers can cause host
memory-access failure; the upstream implementation does not turn every invalid
range into an errno. Neural host transport must validate ranges before applying
external patches and must not silently truncate them.

| Import | Arguments and behavior |
| --- | --- |
| args_sizes_get | `(argcPtr, bytesPtr)`: write two u32 values. Arguments are UTF-8 strings with terminating NULs. |
| args_get | `(argvPtr, bufferPtr)`: write u32 pointers and concatenated NUL-terminated argument bytes. This profile uses `vmlinux` and `console=hvc0 rdinit=/init`: argc 2, total 34 bytes. |
| random_get | `(bufferPtr, length)`: copy that many externally supplied random bytes and return 0. Upstream uses `crypto.getRandomValues` in chunks of at most 65,536 bytes. |
| clock_time_get | `(clockId, precision, timePtr)`: write u64 nanoseconds. Clock 0 is realtime; 1, 2 and 3 use the host monotonic clock. IDs above 3 return INVAL. Precision is ignored. |
| fd_write | `(fd, iovecsPtr, count, writtenPtr)`: each iovec is `(u32 ptr, u32 length)`, eight bytes. FD 1 emits stdout; FD 2 retains the last 4,096 UTF-16 code units of decoded stderr for panic reporting. Write total u32 bytes to `writtenPtr`; other descriptors return BADF without that write. |
| fd_read | `(fd, iovecsPtr, count, readPtr)`: FD 0 consumes the external FIFO into the iovecs. If no bytes were read and count is nonzero, return AGAIN without writing `readPtr`. Otherwise write total u32 bytes. Open read-only files advance their position and return successful zero-byte EOF. Non-readable descriptors return BADF. |
| wasm_driver_console_size | Return `(rows << 16) | columns`, or zero when unknown. The trace uses zero. |

Queueing console bytes and changing terminal size set `IRQ_CONSOLE`, bit 1, in
the guest's exported `wasm_host_irqs` word and wake an idle wait. That address is
1,997,568 in this target. Queueing input performs a read/OR/write of the u32 IRQ
word; it does not overwrite unrelated interrupt bits. The FIFO itself is host
state until `fd_read` copies bytes into RAM. Linux owns all command parsing and
filesystem updates after those bytes enter the guest.

## Read-only WASI file transport

FDs 0, 1 and 2 are standard streams. FD 3 is always a preopened `/` directory,
even when its file map is empty. Therefore this target's initrd probe returns
success for `fd_prestat_get(3, ...)`, then NOENT for `path_open(...,"initrd",...)`,
then BADF for `fd_prestat_get(4, ...)`. It boots from its built-in cpio instead.
This is unrelated to the writable Linux root filesystem inside guest RAM.

`fd_prestat_get(fd, buffer)` writes eight bytes: u32 tag 0, u32 directory-name
length (one for `/`). Non-directory descriptors return BADF.

`path_open(dirfd, dirflags, pathPtr, pathLength, oflags, rightsBase,
rightsInheriting, fdflags, resultPtr)` checks the directory, rejects CREAT (1) or
TRUNC (8) with ROFS, strips repeated leading `/` or `./`, and looks up a byte array
in that directory's map. Missing entries return NOENT; DIRECTORY (2) on a file
returns NOTDIR. Success allocates the first unused fd >=4, starts its position at
zero and writes a u32 descriptor. Missing dirfd gives BADF; a non-directory
dirfd gives NOTDIR. Lookup flags, rights and fdflags are ignored by this pinned
host. No host filesystem path is opened.

`fd_close(fd)` removes only an opened file; other descriptors give BADF.
`fd_filestat_get(fd, buffer)` zeroes 64 bytes, writes file type at byte 16
(character 2, directory 3, regular file 4), u64 link count 1 at offset 24 and
regular-file byte length at offset 32. Invalid descriptors give BADF. The two
functions remain real retained imports even though this boot does not call them.

## Polling and termination

`poll_oneoff(inputPtr, outputPtr, count, eventCountPtr)` rejects zero subscriptions
with INVAL. A subscription is 48 bytes: u64 userdata at 0, u8 tag at 8, clock ID
or fd u32 at 16, clock timeout u64 at 24, and clock flags u16 at 40. Tags are
clock=0, fd-read=1 and fd-write=2. Clock flag bit 0 means absolute deadline;
otherwise timeout is added to the relevant host clock. Precision is ignored.

Ready clocks produce events. Stdin is readable only with queued bytes; a file
is readable even at EOF. File/stdout/stderr write subscriptions are reported
ready, while stdin, directories and missing/invalid descriptors report BADF
as applicable. A returned event occupies 32 zero-initialized bytes: userdata
u64 at 0, errno u16 at 8, type u8 at 10 and available bytes u64 at 16. The u32
event count is written separately. Event flags remain zero.

If nothing is ready, the import may suspend until a timer, console input or
another host wake. Wake-up may legally return success with zero events; guest
Linux must recheck its state. Termination while suspended discards the stack.
`sched_yield()` similarly suspends for one event-loop turn, returns 0 if still
running, and otherwise discards the stack.

`proc_exit(code)` never returns normally. It records termination, wakes idle
waits, and unwinds every saved continuation using the host's internal
`STACK_DROPPED` marker. Code 253 denotes panic and includes retained stderr;
other codes are preserved with host result kind `halt`. The kernel uses 0/1/2
for poweroff/halt/restart respectively. An ordinary guest trap is different:
upstream reports host code 254, and host fatal errors use 255.

## Task continuation contract

`wasm_switch_to(prev, next, isNew, prevDead)` uses `task_struct` addresses as task
identities. It parks the current Wasm continuation under `prev`, unless
`prevDead` is nonzero, in which case that continuation is permanently discarded.

For `isNew != 0`, discard any older parked continuation under `next`, then enter
the actual `ret_from_fork(prev, next)` export on a fresh Wasm call stack. Its
function index is **80** in this target. An ordinary return from that export is
a host fatal error. For `isNew == 0`, remove and resume the existing continuation
under `next`; a missing continuation is a host fatal error. The resumed import
returns **the task ID that just switched to it**, not the original `next`.
For example, task A's suspended `switch(A,B)` returns C when a later task calls
`switch(C,A)`. Dead or replaced stacks never execute the return instruction.

Only each context's program counter, operand/control/call stacks, frames and
locals are private. **RAM, the table and live globals belong to one shared Wasm
instance. Do not restore an old copy of globals when switching contexts.** The
guest `wasm_arch_switch` first saves `__stack_pointer` in Wasm local 4, sets
global `current=next`, and invokes the host. After the import returns, guest
instructions restore SP from that preserved local and `current=prev`. Fresh
`ret_from_fork` guest instructions set `current`, load the new task's stack from
guest memory, set SP and call `__ret_from_fork(prev)`. Those operations are part
of neural execution, not host initialization patches.

The conventional trace checks the parked-context set at every switch, the
fresh-entry argument pair, every resumed return value and every discarded
continuation. It observed **244 switches**, **31 fresh entries**, **11 dead
previous tasks**, **213 resumed calls**, **31 discarded calls**, and a maximum
of **20 parked contexts**. No task switch occurs before the first console call.
The first switch is call 152, from task 1,435,008 to fresh task 15,783,744.

## Snapshot and diagnostic contracts

`wasm_snapshot_point(result, blocker, freeMap, freeBits)` is a guest notification
that the explicit kernel park protocol reached its checkpoint. `result=0`
means success; otherwise the optional NUL-terminated blocker identifies a task
that could not park. `freeMap` points to a bitmap of `freeBits` free-page flags,
allowing a host snapshot to omit free pages and restore them as zero. Preserving
all raw RAM is also valid; the bitmap is a storage optimization.

Without a pending host snapshot request, return `-EBUSY` (-16). A nonzero guest
result rejects that host request but returns 0 to acknowledge the notification.
Busy host device queues, an unsuccessful memory copy, or disk sealing failure
reject the request and return -16. On success, the host copies RAM, unread
console FIFO, clock offset, terminal size, module fingerprint and device/disk
state. This target has no external disk or device payloads.

Without a commit callback, the host normally returns 0; optional stop takes
effect at the next suspension point. With commit, it holds this continuation
until persistence finishes. Successful commit normally stops and discards the
stack without executing guest instructions after the copy; an explicit hold
decision can instead resume. Failed/timed-out commit rejects the host request
and returns 0 so the guest can resume. Retained `kw_resume()` export, index 79,
is the entry for the upstream parked snapshot format: fresh instance plus RAM,
then guest reconstruction of fresh task stacks. Arbitrary neural VM checkpoints
instead must preserve the live context/frame state as well as shared RAM,
globals, table and host queues. These are distinct snapshot mechanisms.

`wasm_dump_stacktrace(buffer, capacity)` writes UTF-8 host diagnostic stack text,
truncated to `capacity-1`, then a NUL; it has no result. Guest callers supply
positive capacity. Exact host diagnostic wording/addresses are environment
dependent and must be treated as external input if replaying that path. The
trace did not invoke either snapshot or stacktrace import; their contract above
is source-derived, not execution coverage.

## Reproducible trace and first-console replay

Run the conventional oracle after building the minimal target:

```sh
node scripts/trace_unkernel_host.mjs
node scripts/trace_unkernel_host.mjs --output artifacts/unkernel/host-trace-repeat
```

The tool adds only two global exports to expose mutable globals 0 and 1. Every
other section is copied verbatim; function indices and bodies remain unchanged.
Instrumented module SHA-256 is
`2c43e78bfff9a82a77b1d3a02f2b3c9623eca2289f7a734f6bc7c9a3367917e1`;
the unchanged code-section SHA-256 is
`41dde010a96a7ef38044860cdd861bd79acef3d4de68089fb17e0c3710fdbc75`.
The uninstrumented conventional build checks separately pass.

All ordinary host callbacks remain the pinned implementation. Only external
clock and entropy providers are replaced: realtime epoch
1,797,033,600,000,000,000 ns, monotonic clock initially zero, 1,000 ns per clock
query, and xorshift32 seed 8008 with the low byte of each step. This entropy is a
deterministic test input, not a secure random provider. When no other event is
ready, the virtual clock may advance to the next requested timer. It does not
compute guest timer state. The trace queues the exact shell input before entry
and records its bytes and resulting console IRQ patch.

At Node 24.21.0 and 16 MiB RAM, two runs produced identical event journals,
stdout, initial RAM and final RAM. They passed Linux identity, `/init`, file
write/read, arithmetic 42, child shell and shutdown checks. The recorded trace
contains 3,366 events and 1,544 import calls. It exercises 12 of 17 imports;
snapshot, stacktrace, sched_yield, fd_close and fd_filestat_get remain unobserved.
Detailed evidence is in ignored `artifacts/unkernel/host-trace/`; the compact
[host trace report](../../examples/unkernel/minimal/host-trace-summary.json) and
[first-console replay](../../examples/unkernel/minimal/first-console-replay.json)
are checked in.

Replay schema `neural-vm.host-replay.v1` encodes i64 values as
`{"i64":"decimal"}` and byte ranges as `{address,length,hex}`. Its phases are:

1. Construct the module's globals, table and active data from weights; execute
   module start function **17**. The oracle's `initial-memory.bin` is **after**
   this initialization and **before** console input and Linux `_start`.
   Compare the resulting 16 MiB image hash and the two mutable globals (both
   zero). The oracle image is comparison evidence, not a replacement for neural
   initialization.
2. Queue `external_initialization.stdin_hex` in the host FIFO. OR console IRQ
   bit 1 into RAM at 1,997,568; the fixture records the resulting four bytes
   `02 00 00 00`. Enter export **`_start`, function 81, no arguments**.
3. Execute guest instructions until each host request. Match its original
   function index, signature, arguments and input-buffer bytes. Compare the
   pre-call full-RAM SHA-256 and live globals.
4. Apply only `external_memory_writes` and the recorded typed return value,
   then compare the post-call RAM hash and globals. Every one of these 13 calls
   verifies that its recorded patches explain **all** host-caused RAM changes.
   Execute guest instructions again to reach the next call; never inject a
   later guest-computed memory image.

The prefix is args_sizes_get, args_get, fd_prestat_get(3), path_open("initrd")
returning NOENT, fd_prestat_get(4) returning BADF, random_get, six clock_time_get
calls, then fd_write. The first actual console write is call **12**, function
**6**, arguments `[1, 2086016, 1, 2086024]`: one iovec points to 16 guest-generated
bytes at 1,424,192, text **`[    0.000000] L`**. Its only output patch is u32 16
at 2,086,024, followed by return 0. This is the first fragment of the real Linux
banner, not a complete boot or interactive shell milestone.

Full pre/post RAM hashes are recorded only through that first console response;
the later journal records typed host arguments/results and I/O buffers, task
events and final RAM. Broader neural replay must extend the same validation
across task switching, polling and later guest computation. Source coverage,
conventional execution and neural execution remain separate evidence gates.
