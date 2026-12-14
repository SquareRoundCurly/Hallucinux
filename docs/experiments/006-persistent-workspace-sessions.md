# Experiment 006: Persistent neural workspace sessions

- **Goal:** [006](../goals/006-persistent-workspace-sessions.md)
- **Status:** Complete; acceptance experiment and all regression checks passed.
- **Acceptance run:** 2026-12-12, CPU FP64, one thread, batch one.

## What this experiment changes

Goal 005 provided a complete mutable Wasm page during one invocation, then reset
it on the next run. This experiment retains the page between entry-function
invocations and saves it separately from the immutable model. The same saved
program can therefore respond to commands using data written by earlier calls.

`WasmSession` wraps the existing memory-enabled `WasmCPU`. Each call creates a new
core tensor containing arguments, zeroed stack and nonparameter locals, initial
PC, and cleared halt/error/output fields. The preceding call's raw memory tensor
is paired with that core. The runner feeds its raw tuple outputs back into the
model, then retains the final memory tensor. Final byte decoding is observational;
its output does not replace live memory.

Host input overlays write only explicitly supplied ranges before execution.
Arguments, budget and every overlay are validated before any overlay is applied.
The guest still calculates every address, selects every load, performs every
store and decides every branch through the existing frozen neural circuitry.
The host runs no command parser, guest arithmetic or conventional interpreter.

## Call lifecycle

| Outcome | Persistent memory | Next call |
| --- | --- | --- |
| Normal return | Retain all writes | Fresh invocation with retained page |
| Guest trap | Retain writes before the trap | Fresh invocation with retained page |
| Instruction budget exhausted | Retain writes before interruption | Fresh invocation; abandoned core is discarded |
| Invalid arguments, budget or overlays | Unchanged | Correct the request and retry |
| Explicit reset | Restore frozen initializer | Fresh invocation with original page |

Valid overlays are applied even with a zero instruction budget. Output is returned
per call and is not accumulated by the host. A snapshot stores memory only; it
cannot resume an interrupted loop. A partial write loop may have changed bytes
before it was interrupted. In particular, workspace payload copying updates its
logical length at the end, so an aborted copy can leave partially changed storage.

Each session owns an independent memory tensor. Separate instances can share
the frozen model; same-session overlapping operations are rejected. The runner
still sets CPU threads to one during execution. Parallel threaded execution and
cross-process concurrent writers to the same snapshot are outside this contract.

## Guest programs and ABI

`session_accumulator.wasm` exports `main(delta: i32) -> i32`. It loads the word at
address zero, adds the runtime argument modulo 2^32, stores it back, and returns
the result. This uses 12 lowered instructions and two locals including its argument.

`workspace.wasm` exports `main(pointer: i32, byte_length: i32) -> i32`. Its own
guest instructions parse the following exact, case-sensitive byte sequences:

| Command | Behavior | Result |
| --- | --- | --- |
| `write ` followed by bytes | Replace the logical buffer | New byte length |
| `append ` followed by bytes | Extend the logical buffer | New byte length |
| `read` | Emit every stored byte through `env.putchar` | Current byte length |
| `clear` | Set the logical length to zero | Zero |

Only `read` emits stdout, and it adds no newline. Payloads may contain NUL,
newlines, invalid UTF-8 or shell-looking text; they are bytes, not a second
command language. Empty payloads are valid. Shorter writes and clear retain the
unused storage tail; their length determines what a later read emits.

| Guest memory range | Purpose |
| --- | --- |
| `[0, 4)` | Little-endian u32 stored length |
| `[1024, 2048)` | Command input window |
| `[4096, 5120)` | Persistent 1,024-byte storage |

The supplied pointer and length must fit the input window without wrapping.
An empty range at 2048 is valid transport but produces a malformed-command result.
The command prefix consumes input space: one write can carry at most 1,018 bytes;
one append can carry at most 1,017. Multiple calls can fill all 1,024 storage bytes.

Errors return `-1` for malformed/unknown commands, `-2` for an invalid input range,
`-3` for storage capacity overflow, and `-4` for a stored length exceeding 1,024.
They emit no output and preserve stored data. Earlier host input overlays still
remain in the command window. These are ordinary guest return codes, not VM
traps; CLI exit status reports VM execution status and therefore remains zero.
Inspect `return_value` for command errors. The guest fits in 191 lowered
instructions and nine locals, with no new ISA operations or increased limits.

## API and reproduction

Compile the fixtures once:

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/session_accumulator.wasm \
  --checkpoint artifacts/sessions/session_accumulator.pt
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/workspace.wasm \
  --checkpoint artifacts/sessions/workspace.pt
```

Repeated Python invocations retain the raw memory tensor:

```python
from neural_vm.wasm_neural import load_model
from neural_vm.wasm_session import WasmSession, load_session, save_session

model = load_model("artifacts/sessions/session_accumulator.pt")
session = WasmSession(model)
assert session.call([5])["return_value"] == 5
assert session.call([7])["return_value"] == 12
save_session(session, "artifacts/sessions/accumulator.session")
restored = load_session(model, "artifacts/sessions/accumulator.session")
assert restored.call([3])["return_value"] == 15
session.reset()
assert session.call([3])["return_value"] == 3
```

The workspace API passes opaque bytes to the guest:

```python
workspace = WasmSession(load_model("artifacts/sessions/workspace.pt"))
for command in (b"write hello", b"append  world", b"read"):
    report = workspace.call([1024, len(command)], memory_inputs=[(1024, command)])
assert bytes(report["stdout_bytes"]) == b"hello world"
```

For separate processes use `session-call --checkpoint MODEL --session STATE`
with `--args`, `--memory-input`, `--command` or `--command-file`. The command
options use the workspace fixture's pointer/length ABI and cannot be combined
with manual arguments or overlays. They transport bytes without parsing commands.
`--stdout` emits raw output; `--report` saves JSON; `--memory-output` saves the
full final page. `session-reset` creates or replaces a session with the model's
original image. The [lab manual](../lab-manual.md#keep-a-persistent-workspace) contains
a complete multi-process command sequence.

Use a higher budget such as `--max-steps 100000` for large payloads; the default
10,000 lowered instructions can interrupt a valid long copy or read loop.

## Snapshot representation and validation

Snapshots are exactly **65,692 bytes**: a version marker, a SHA-256 identity of the model, a SHA-256
checksum of the memory image, and all 65,536 memory bytes. They do not duplicate
the model weights. The live representation remains a 4 MiB FP64 bit tensor;
snapshot loading expands bytes only at that external boundary.

The model identity covers ordered module topology, frozen tensor names, shapes,
layouts, coefficients, sparse coordinates and execution metadata, including
repeated references to shared layers. It is independent of checkpoint ZIP
filenames and remains stable after model save/reload. Sessions check that identity
before calls, resets and saves. Loading rejects incompatible weights, malformed
headers, unsupported versions, truncation, trailing data and checksum mismatches.
Model loading uses the existing tensor-only checkpoint path.

Saving writes and flushes a temporary file in the destination directory, then
atomically replaces the requested snapshot. A failed replacement leaves the
previous snapshot intact. Snapshot save/load does not invoke compilers, the
reference interpreter or Wasmtime.

## Verification and measurements

The full acceptance run passed with zero state, memory or runtime disagreements.
The verifier calls the actual session API with observational pre/post hooks. They
compare every core bit and all 65,536 memory bytes after each instruction, and
check raw output-tensor identity on recurrence. Hooks never replace model output.
The reference begins each call with its own preceding memory. A single Wasmtime
instance likewise retains its own page across ordinary calls and guest traps.

| Acceptance evidence | Observed result |
| --- | --- |
| Real Wasm modules compiled and reloaded | 3 |
| Command-sequence invocations | 50 |
| Actual neural call executions | 55, including five duplicate restored continuations |
| Persistent Wasmtime comparisons | 48 |
| Snapshot continuation comparisons | 5 |
| Explicit resets / isolation checks | 3 / 50 |
| Seeded commands | 16, seed 6006 |
| Complete instruction-state comparisons | 3,443 |
| State, memory and runtime disagreements | 0 |
| Accumulator results | 5, 12, save/reload, 15 |
| Workspace snapshot size | 65,692 bytes |
| Workspace checkpoint size | 7,004,107 bytes, approximately 6.68 MiB |
| Stored model coefficients / trainable | 702,844 / 0 |
| Live memory tensor | 4 MiB FP64, representing the full 64 KiB guest page |
| Model-forward time | 17.655 seconds |
| Observed throughput | 195 lowered instructions/s |
| Complete verification time | 21.281 seconds |
| Peak process RSS | 431,190,016 bytes, including oracles and verification |

The three modules are the accumulator, workspace, and earlier memory-bounds
fixture. The latter tests writes followed by traps, next-call recovery, and a
five-instruction budget ending just after a completed store. The budgeted call
and its next invocation are checked against the integer reference only; Wasmtime
fuel counts different instructions. The verifier drops that native instance
until explicit reset and never copies neural/reference memory into it. These
are the two sequence invocations excluded from the 48 native comparisons.

The neural capacity-boundary case explicitly initializes 1,023 stored bytes
through identical host overlays, appends the final byte through the guest, and
checks rejection of another append. Ordinary neural sequences create and modify
their own shorter buffers. Separate conventional guest tests additionally write
1,018 bytes, append six, and read the complete 1,024-byte buffer. The full neural
capacity setup must not be described as a neural 1,024-byte copy benchmark.

Tests deliberately corrupt an untouched final-page byte, a saved initializer
and native final memory to confirm the verifier detects those disagreements.
Session tests cover invalid-input atomicity, source/compiler/oracle-disabled
execution, malformed and incompatible snapshots, failed atomic saves, changed
model topology, raw recurrence and reset. CLI tests use separate processes after
source deletion and recover both stdout and saved state.

Throughput covers model forward calls only, excluding reference steps, equality
checks, model fingerprints, snapshot I/O and report construction. This workload
differs from Goal 005, so the measured change is not an established speedup.
The unchanged core still has 1,564 state bits. The dense-equivalent coefficient
count is 922,426,903, but sparse storage is used; those dense matrices are not
allocated. JSON evidence and generated model/snapshot files live under ignored
`artifacts/`.

The complete regression suite passed **516 tests in 52.44 seconds**, preserving
all 436 previous tests. The 43 warnings are PyTorch's informational sparse-tensor
validation notices during tensor-only checkpoint loading. Ruff lint/format and
Git whitespace checks also passed.

```bash
./scripts/uv run --locked neural-vm verify-sessions \
  --artifacts artifacts/sessions --report artifacts/session-verification.json
./scripts/uv run --locked pytest -q
./scripts/uv run --locked ruff check .
./scripts/uv run --locked ruff format --check .
```

## Limits

This is a fixed-page stateful byte-buffer workspace. It has no filesystem, shell
expansion, process model, WASI, mutable Wasm globals or Linux runtime. Program
weights are still analytically constructed, not trained, and no LLM is attached.
Snapshots represent idle session memory rather than resumable execution stacks.
Finite differential tests establish the recorded cases, not a proof over all
possible programs, byte strings or command histories.
