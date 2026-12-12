# Goal 006: Persistent neural workspace sessions

- **Created:** 2026-12-11
- **Status:** Complete; all acceptance checks verified locally on 2026-12-12.
- **Prerequisite:** [Goal 005](005-wasm-linear-memory.md), complete.

## Objective

Turn our saved Wasm model into a reusable stateful workspace. Keep its frozen
program weights and retain its full 64 KiB live memory tensor across invocations.
Demonstrate commands whose results depend on previous commands, then save the
session and continue with the same model in a new process.

The first checkpoint is an accumulator: add `5`, add `7`, save and reload, add
`3`; the successive results must be `5`, `12`, `15`. The larger demonstration
parses `write`, `append` and `read` commands inside the guest and emits stored
bytes through the existing stdout ABI. Build on CPU FP64 PyTorch without training.

## Session contract

- One session owns one mutable 65,536-byte guest memory, represented by the same
  recurrent FP64 bit tensor used in Goal 005. The frozen initializer is copied
  only when creating or explicitly resetting a session.
- Every invocation starts with fresh PC, stack, locals, halt/error flags and
  output events. Arguments initialize the entry function's parameter locals.
  Retain the preceding invocation's memory tensor directly, without decoding and
  re-encoding it between calls.
- Host input overlays are explicit byte transport at the invocation boundary.
  Validate the entire input request before changing memory. Outside those
  requested ranges, only neural guest instructions may change live memory.
- A guest trap ends the call. Earlier writes and stdout remain visible, and the
  next call can use the retained memory with a fresh invocation state.
- Instruction-budget exhaustion aborts the current call with `step_limit` and
  retains completed writes and output. A later call begins at the entry point;
  it does not resume the abandoned instruction stream. A zero budget executes
  no guest instructions but still applies valid boundary input overlays.
- Reset restores the model's original memory image. Separate sessions sharing
  one frozen model must have independent mutable memory.
- Keep `run-wasm` and its Python API as fresh-instance execution for compatibility.
  Add explicit session APIs and CLI commands rather than changing that contract.

## Snapshot contract

Save session memory separately from model weights. A versioned compact snapshot
contains the full guest page and identifies the exact frozen model and execution
metadata it belongs to. Loading requires an already loaded compatible model and
must reject a different model, unsupported format, truncation or corrupt memory.
Snapshots are taken between calls, including after a trap or an aborted call;
they do not store an active call stack or an unfinished instruction stream.

Snapshot loading and ordinary invocation must require neither source Wasm,
compilers nor conventional execution engines. Validate before replacing state,
and write snapshots atomically to avoid damaging a previous save on failure.

## Guest command interface

Use a single exported entry taking `(pointer, byte_length)` with a reserved input
buffer. The host supplies bytes unchanged; the neural guest matches command
names, checks lengths, copies bytes, maintains its stored length, and prints
requested data. Document the exact reserved ranges, capacity, return values and
error cases with the completed fixture.

- `write <bytes>` replaces the stored buffer.
- `append <bytes>` extends the stored buffer.
- `read` emits the stored bytes through `env.putchar`.
- Treat payloads as length-delimited bytes, including embedded NUL or newline.
- Reject malformed requests and capacity overflow before changing stored data.
  Boundary input transport may still have changed the designated command buffer.
- Keep the existing single memory page, one compiled entry, inlined direct calls
  and existing instruction/stack/local bounds.

## Tasks and acceptance

### A. Retain invocation state correctly

- [x] Implement the session API with raw memory recurrence between calls.
- [x] Demonstrate the accumulator sequence `5`, `12`, save/reload, `15`.
- [x] Verify explicit reset, instance isolation, argument/local/stack/output reset,
  invalid-input atomicity, traps and step-limit behavior.
- [x] Preserve the existing fresh-run API and all prior tests.

### B. Execute a guest command interface

- [x] Commit readable WAT and actual Wasm binaries for accumulator and workspace.
- [x] Execute `write`, `append` and `read` through the saved model with variable
  runtime commands, including binary payloads, empty data and rejected inputs.
- [x] Check capacity boundaries and overflow against independent execution.
- [x] Expose reproducible Python and CLI workflows for multiple calls and reset.

### C. Save and continue

- [x] Implement versioned snapshots bound to the exact model and metadata.
- [x] Verify continuation equivalence, reset after restore, separate instances,
  incompatible models, malformed snapshots and failed writes.
- [x] Run saved weights and session state in a separate process after source
  removal; disable compilers and both oracles on the runtime path in tests.

### D. Verify and record evidence

- [x] Compare complete core state and all memory bytes against the independent
  integer reference during neural execution; retain raw model output tensors.
- [x] Compare invocation returns, stdout, traps and all memory bytes against a
  single persistent Wasmtime instance per command sequence.
- [x] Include reproducible seeded command sequences and snapshot continuation;
  distinguish native-oracle comparisons from reference-only step-budget checks.
- [x] Test that verification detects corruption outside touched memory ranges.
- [x] Record model and snapshot sizes, invocation/instruction counts, observed
  throughput, precision, process memory, and finite coverage limitations.
- [x] Run the regression suite and required lint/format/whitespace checks.
- [x] Complete an experiment document with reproduction commands and evidence.

## Out of scope

A filesystem, shell grammar, process scheduler, WASI, Linux, mutable Wasm globals,
general C/compiler compatibility, dynamic calls, memory growth, live instruction
suspension, parallel invocation on the same session, GPU acceleration and LLM
grafting remain later work. This milestone establishes a stateful guest command
buffer and reliable session persistence. It makes no interactive-speed promise.

## Evidence and status

Goal activated on 2026-12-11 and completed on 2026-12-12. The accumulator passed
`5`, `12`, save/reload, `15`. The workspace parses `write`, `append`, `read` and
`clear` in guest instructions, retains memory between calls and restores it from
an independently saved session. The neural runtime needs no source or compiler.

| Acceptance evidence | Observed result |
| --- | --- |
| Compiled/reloaded real Wasm models | 3 |
| Sequential invocations / total neural calls | 50 / 55 |
| Snapshot continuation comparisons | 5 |
| Persistent Wasmtime comparisons | 48 |
| Resets / instance-isolation checks | 3 / 50 |
| Seeded commands | 16, seed 6006 |
| Exact core-and-full-page instruction comparisons | 3,443 |
| State, memory or runtime disagreements | 0 |
| Snapshot size | 65,692 bytes, separate from model weights |
| Workspace model checkpoint | 7,004,107 bytes; 702,844 stored coefficients; zero trainable |
| Live memory tensor | 4 MiB FP64, representing all 65,536 guest bytes |
| Observed model throughput | 195 lowered instructions/s, CPU FP64, one thread |
| Full verification / peak process RSS | 21.281 seconds / 431,190,016 bytes |
| Regression suite | All 516 tests passed in 52.44 seconds, including the previous 436 |
| Development checks | Ruff lint/format and Git whitespace checks passed |

The two sequence invocations excluded from native comparisons are an aborted
call and its immediate continuation. They use the independent integer reference
until reset because native fuel and lowered instruction counts differ. Neural
capacity coverage uses an explicitly initialized 1,023-byte buffer and a guest
append to 1,024; ordinary sequences create their own shorter buffers. Separate
conventional tests exercise full-capacity copies and reads.

Snapshots are bound to ordered model topology, tensor values and execution
metadata. Tests reject corruption and mismatched models, preserve an earlier
snapshot on failed save, detect untouched-byte verification errors, and exercise
raw recurrence and source/compiler/oracle-independent execution. Separate-process
CLI tests recover persisted binary output after the source file is removed.

[Experiment 006](../experiments/006-persistent-workspace-sessions.md) records the
architecture, guest ABI, lifecycle, reproduction commands, exact evidence and
limitations. Generated checkpoints, snapshots and the acceptance report remain
under ignored `artifacts/`.
