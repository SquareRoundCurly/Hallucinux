# Goal 008: minimal host transport for neural Linux

Status (2026-12-12): **all 17 retained imports implemented; 26 host-runtime tests
passed**, including exact reproduction of the 13 recorded first-console host
responses and external memory patches. The combined host-runtime, task and
host-call pipeline suite passed **63 tests** in 3.91 seconds with one Torch
thread. Ruff checks passed. These are host/component and tiny-program neural
results; they do not claim that the real kernel has booted through weights.

Implementation: [kernel_unkernel_host.py](../../src/neural_vm/kernel_unkernel_host.py).
Tests: [test_kernel_unkernel_host.py](../../tests/test_kernel_unkernel_host.py).
The contract comes from the [pinned 17-import ABI](008-host-abi.md), with switching
provided by [the neural continuation manager](008-task-continuations.md). The
final experiment remains a small LLM containing the persistent neural Linux
workspace and trained to invoke it like a Bash tool.

## Separation from guest computation

`UnkernelHost` implements arguments, console FIFO/output, terminal dimensions,
clock/entropy values, read-only WASI file transport, polling, snapshot
transactions, diagnostics and termination. `UnkernelRuntime` binds these
providers to `KernelTasks` at explicit host-request boundaries. Every model
import name and signature is checked; an unknown function fails instead of
receiving a stub.

No subprocess, conventional Wasm engine, Linux kernel, shell, ARM64 emulator or
reference interpreter is used on this path. Guest scheduling, task setup,
stack-pointer restoration, filesystem state, program execution and command
parsing remain neural instructions. `wasm_switch_to` delegates to the task
manager; the host never executes guest task-entry routines.

Host memory readout is confined to ABI arguments and pointed-to I/O buffers.
Byte and packed32 RAM layouts are supported, decoding only requested ranges.
Iovec/subscription parsing and copying external bytes are transport operations.
Responses are staged against a copy of host state. The neural boundary accepts
the result and byte patches before FIFO consumption, file positions, clock or
entropy progress and output are committed. Invalid buffers therefore cannot
partially consume input or advance a file position.

All 17 import implementations are retained: args_sizes_get, args_get, random_get,
clock_time_get, fd_write, fd_read, fd_prestat_get, path_open, fd_close,
fd_filestat_get, poll_oneoff, sched_yield, proc_exit, wasm_driver_console_size,
wasm_dump_stacktrace, wasm_snapshot_point and wasm_switch_to.

## External environment and event delivery

Default argv is `vmlinux`, `console=hvc0 rdinit=/init`. Standard streams use
FDs 0/1/2; FD 3 preopens `/` with an **empty** read-only file map. The optional
external `initrd` probe therefore returns NOENT while Linux uses the initramfs
already encoded in its data weights. Configured file byte arrays get real
descriptor positions and EOF behavior; the adapter never opens host filesystem
paths. Creation/truncation returns ROFS; other unsupported file capabilities
return the documented WASI errors.

The reproducible clock starts at monotonic zero, realtime epoch
1,797,033,600,000,000,000 ns, advancing 1,000 ns per query. IDs 1/2/3 share
monotonic time. Entropy is xorshift32 seed 8008, one low byte per step. This is
deterministic test input, not secure entropy. Provider configuration and current
state survive checkpoints. Poll timers can advance virtual time when no other
event is ready, or the embedding can disable advancement and supply external
time. Uptime has an explicit unsigned 64-bit bound.

Nonempty console input queues bytes and console IRQ bit 1. Changed nonzero u16
terminal dimensions set the same IRQ. Empty input causes no wake. Output stays
queued until `take_stdout()` returns and clears it. Stderr retains the last
4,096 UTF-16 code units, matching the pinned JavaScript behavior even at a
surrogate boundary, for panic diagnostics.

Use the runtime's serialized `send_input`, `set_console_size`, `advance_time`
and `take_stdout` methods for concurrent external producers. Its lock prevents
an event being lost during a staged response. Direct mutation of the independent
`UnkernelHost` object is suitable for single-threaded ABI tests and bypasses
that runtime serialization.

`poll_oneoff` parses actual 48-byte subscriptions and writes 32-byte events.
It observes stdin without consuming it, reports EOF/readiness and BADF descriptor
events, and handles relative/absolute deadlines. A pending wait retains its
parsed deadlines; retries do not restart relative timers. An explicit wake may
return zero ready events. `sched_yield` resolves its result at an embedding
boundary and yields control before additional guest instructions execute.

Queued IRQ bits are ORed into the current u32 exported `wasm_host_irqs` word,
preserving unrelated bits. The address must match the model's export. Writes
occur only at stopped host requests or between completed calls, never during a
running step. `flush_external_inputs()` supports initial delivery after module
initialization and before `_start`; task switching accepts the same explicit
IRQ patches while retaining shared RAM semantics.

The adapter intentionally tightens permissive invalid-input corners upstream:

- Unsupported poll clocks, subscription tags or clock flag bits return INVAL.
  The pinned JavaScript otherwise treats nonzero clock IDs as monotonic,
  unknown tags as BADF events and ignores extra flag bits.
- Every fd_read destination iovec must fit declared RAM, including zero-length
  and EOF requests. Out-of-range ABI buffers raise an explicit boundary error
  before consuming input. A zero-length range exactly at memory end is valid.
- Invalid pointers and unsupported model imports fail explicitly, without
  truncation or unavailable-device stubs.

These distinctions leave recorded valid kernel requests unchanged. Directed
tests cover the stricter cases and prove host-state atomicity.

## Snapshot, commit and stop behavior

`request_snapshot()` requires `kw_resume` and the IRQ word, then queues snapshot
bit 8 and optional drop-caches bit 11. Guest Linux must perform its park protocol
and invoke the actual snapshot-point import.

Without a pending request, the import returns -EBUSY (-16). Guest parking failure
rejects the host request but returns 0 to acknowledge it. At a successful point,
the adapter preserves a full raw neural workspace image. It validates the
free-page bitmap but retains every RAM byte, avoiding omitted-page compression.
A failed image copy returns -16. This profile has no external disk or device
queues, so no replacement disk-sealing implementation is invoked.

Without commit, the host resumes with 0. Requested stop takes effect at the next
suspension before another task runs. With commit, the import remains suspended
and the embedding receives the consistent image as `last_snapshot`.
`complete_snapshot(committed=False)` or virtual-clock timeout resumes with 0
and records failure. Successful commit normally stops without executing guest
instructions after the copy. A configured hold can wait for an explicit
`continue` or `stop` decision. The adapter never assumes successful external
persistence or publishes a checkpoint to another service.

`proc_exit` records its actual code, distinguishes panic code 253 with retained
stderr, discards parked tasks and never resumes the import. Neural traps and
resource faults terminate without fallback. `wasm_dump_stacktrace` copies
bounded external host diagnostic text and a NUL; its default is the Python host
stack, or tests can supply fixed text. It performs no guest unwinding.

## Complete source-free workspace snapshots

`runtime.save(path)` / `UnkernelRuntime.load(model, path, runner=...)` preserve
active/parked tasks, shared globals/RAM, argv/files/descriptors/positions, unread
stdin, undelivered stdout, stderr, clock/entropy state, terminal size, queued
IRQs, poll deadlines, snapshot/commit/hold state and termination. A frozen
snapshot capture is separate from events received later during a hold; captures
cannot recursively contain older captures. The model fingerprint binds all
neural contexts. The execution runner is supplied on restore, never serialized.

The format is `neural-vm-unkernel-workspace-v1`. Host bytes use tagged hex
primitives so `torch.load(weights_only=True)` remains restricted; loading needs
no additional Python constructor allowlist. Validation checks descriptors and
positions, standard streams, poll structures, IRQ bits, transaction flags and
active request binding, alongside task-state tensor checks.

This raw neural workspace format includes suspended frames. It differs from
the upstream SDK's RAM-only parked format restored via `kw_resume`. The imported
snapshot ABI's visible hold/resume/stop behavior is preserved while our runtime
saves the extra neural state it needs. `take_stdout()` acknowledges queued
output once; arbitrary external services still own transactional delivery.

## Evidence and remaining gate

The first-console fixture supplies observed guest input buffers to a host-only
test. All 13 results and byte-patch lists match: NOENT initrd probe, 32 entropy
bytes, six timestamps and acknowledgement of `[    0.000000] L`. This reproduces
host transport, not a neural run using injected recorded guest RAM.

A separate actual neural test compiles a tiny Wasm program with two tasks and
real switch/poll/fd_read/fd_write imports. It saves while B waits for stdin with
A parked, restores weights and complete host state with compilers, Wasmtime and
the reference interpreter forbidden, receives and writes a byte, discards B,
and resumes A to read that shared byte. Byte and packed RAM both pass; drained
output is not replayed. A supplied budgeted runner is used for continuation
execution and is absent from the checkpoint.

The remaining gate is to reach the real minimal kernel's imports and task
transitions through neural weights, compare RAM and console with the independent
trace, then continue through actual init/shell execution. Host coverage alone
does not complete Goal 008.
