# Goal 008: Compile minimal unkernel into model weights

- **Created:** 2026-12-12
- **Status:** Complete on 2026-12-13 for the pinned 16 MiB target. [Linux boot, shell, persistence and shutdown](../experiments/008-linux-workspace.md) verified from frozen weights.
- **Prerequisite:** [Goal 007](007-unkernel-feasibility.md), complete.

## End of the experiment

The final objective is to graft the neural Linux VM into a small language model
and train the LLM to invoke that embedded VM as a persistent Bash-like workspace.
Its learned behavior must choose commands, supply inputs, read results and use
retained workspace state over multiple reasoning/execution cycles. The kernel
computation must remain in neural execution rather than a separate conventional
Linux process. Grafting and training follow this longer kernel-compilation goal.

## Current objective

Compile an entire, explicitly pinned minimal unkernel Linux Wasm module into our
own executable frozen neural weights. Preserve actual supported Wasm semantics
through every retained function, global, table, initializer and memory operation.
Loading and execution must need neither source Wasm nor a host opcode interpreter.
Unsupported operations cannot fall back to Wasmtime, JavaScript Wasm, native
kernel code or a conventional userspace emulator.

Use the simplest practical unkernel configuration that preserves a real Linux
kernel and a route to the base shell. The published UP artifact from Goal 007 is
the starting audit/baseline, not an obligation to retain all its dormant JIT code
and optional devices. Record any rebuilt/reduced artifact's source configuration,
compiler/toolchain, binary identity and independent conventional behavior.

Compiling metadata or embedding an opaque Wasm byte array is insufficient: the
saved artifact must contain the circuitry and program weights that execute it.
Mutable RAM, globals and task contexts are runtime state, not trainable program
weights. Host responsibilities are limited to tensor orchestration, state and
I/O transport, resource budgeting, and documented external inputs/devices.

## Work packages and acceptance

### A. Typed integer and function foundations

- [x] Exact i32/i64 arithmetic, comparisons, bitwise operations, masked shifts,
  rotates, bit counts, conversions, division/remainder and their traps.
- [x] Represent all 64 bits exactly; never store an arbitrary i64 value in one
  FP64 scalar, whose integer precision is insufficient.
- [x] Typed locals/operands, mutable globals and actual call/return frames,
  including nested calls and bounded recursion. Store each function once.
- [x] Define resource-limit outcomes separately from Wasm semantic traps.
- [x] Persist globals and memory across calls and snapshots with correct reset.
- [x] Compile multi-function real Wasm programs and verify the 64-bit accumulator
  `2**32`, `+7`, save/reload, `+3`, including values beyond `2**53`.

### B. Minimal kernel target and complete module semantics

- [x] Select and reproduce a minimal single-CPU kernel configuration with JIT
  compiled out and unnecessary devices/features disabled where feasible.
- [x] Audit every retained function and initializer; maintain a concrete coverage
  report with no silently ignored instruction or section.
- [x] Implement imported memory, data/element initialization, start functions,
  function tables, indirect-call checks and any remaining retained value types.
- [x] Implement every retained arithmetic, floating-point, bulk-memory and other
  operation or document its removal through an independently verified build.
- [x] Support the complete retained module's code, globals, locals and state
  sizes through explicit architecture/configuration rather than hidden fallback.

### C. Integrated neural execution and serialization

- [x] Integrate scalable frozen program lookup and compact exact memory with
  correct effective addresses, bounds, byte lanes and load extension.
- [x] Preserve raw neural state across instructions and calls. No decoded guest
  opcode or address may route host arithmetic, loads/stores or instruction logic.
- [x] Encode program/function metadata, initializers and execution semantics in
  the model's frozen tensors; save and restore without either compiler.
- [x] Add persistent/suspendable execution contexts for the kernel's task-switch
  ABI; the existing idle-memory-only session snapshots are not sufficient.
- [x] Measure full-model size, live state, peak memory and actual instruction
  throughput. Component-only speedups are not full-kernel performance evidence.

### D. Host ABI and differential execution

- [x] Define minimal console, clock, entropy, exit and task-suspension contracts,
  plus any imports that the retained build needs for initialization and shell.
- [x] Keep guest syscall/kernel/userspace-emulator computation in the model.
  Host device/input transport must not substitute for guest execution.
- [x] Establish a deterministic conventional trace from module initialization to
  first console output, with explicit external input replay where needed.
- [x] Compare complete state on small programs and bounded kernel traces;
  compare console output, faults and host-request events independently.
- [x] Test saved-model execution with source/compiler/oracle paths unavailable.

### E. Full-module and boot gates

- [x] Produce a loadable model for the entire pinned minimal module with complete
  retained-code coverage, including code not exercised in a short trace.
- [x] Execute its initialization and entry through neural weights, matching the
  conventional trace through actual kernel console output. A compiled file alone
  does not establish that the encoded kernel works.
- [x] Progress to the base shell and persistent commands with measured resource
  and execution budgets. Record the exact furthest verified execution point;
  never equate a timeout, isolated routine or host boot with neural Linux boot.
- [x] Publish reproduction commands, conformance results, regression results,
  architecture/resource measurements and the remaining graft/training work.

This is deliberately longer than the previous milestones. A completed work
package remains progress within Goal 008; it does not replace the objective or
justify marking the entire goal complete. Any practical limits must be measured
and reported while continuing independent work on the remaining requirements.

## Verification discipline

Keep the earlier experiments and checkpoints functional. Add independent typed
integer/reference state before relying on neural results, then test exact circuit
outputs across boundaries, signed overflow, division faults and seeded values.
Use real compiled Wasm for call/global integration and the actual selected kernel
for full-module acceptance. Conventional engines remain development oracles.
Do not claim complete Wasm support when only a target profile is implemented.

## Verified progress and current work

The first scalar neural backend is implemented in `kernel_neural.py`. It stores
every function once, uses frozen affine/ReLU control circuitry and factorized
program lookup, and retains exact bit words, operand stacks, locals, globals and
real call frames in raw tensors. The construction API expects validated typed
IR from `kernel_compiler.py`; it is not another Wasm validator. Per-instruction
comparison against the separate reference covers nested and recursive calls,
branch cleanup, i64 operations, type tags, traps and resource limits.

Verified on 2026-12-12:

- 74 word-circuit tests: 66 operation/width combinations and 8,482 exact cases,
  checked against independent Python arithmetic and Wasmtime.
- 18 recurrent-divider tests: 3,360 end-result cases, 1,312 independent Wasmtime
  cases and 104 complete intermediate-state comparisons. This compact divider
  is a component; the scalar CPU still uses unrolled division circuitry.
- 149 typed compiler/reference tests, including fixed full-page memory32,
  scalar/packed accesses, bulk copy/fill, data initialization and explicit start.
  Memory and start support at this stage is frontend/reference evidence.
- 35 neural comparison tests, checking state after every instruction, including
  divergent batched recursion. A negative-i32 constant encoding bug found by
  these tests was fixed before recording the passing result.
- 12 model/session tests: builder-free frozen-weight restoration, persistent
  globals, saved suspended recursive frames, stdout without replay, model
  identity checks, reset, traps and invalid snapshot rejection.

The first full project regression checkpoint passed **949 tests in 252.48 s**.
Subsequent targeted runs additionally verified 29 neural table/indirect-call
tests, 22 integrated neural-memory tests and 10 packed-memory tests.
Model/session checkpoints need no source Wasm or oracle to resume. Memory,
immutable tables, indirect calls and branch tables now have neural integration;
imported functions now suspend at explicit typed host boundaries, and retained
floating-point circuitry is integrated. Kernel task contexts support suspension and resumption.
The later full-module run uses these components together.

The completed minimal source build is tracked in
[the target report](../experiments/008-minimal-kernel-target.md). The no-JIT ARM64
emulator and deterministic built-in BusyBox initramfs produced a 3,721,341-byte
Wasm module, SHA-256
`feeb0670470be3362e9643f74dfcb6eb8236a6f0925fa12347afd1f659db63ca`.
It retains 4,864 defined functions, 860,213 instructions and 17 function imports.
Conventional boot/workspace tests passed at 48, 24 and 16 MiB guest RAM. The
16 MiB result is the lowest tested bound, not a proof of minimum memory or
arbitrary workload headroom.

Its unchanged 13-instruction Wasm memory initializer has executed through saved
neural weights at 16 MiB, with every byte compared after every instruction
against the independent reference, and final memory also checked with Wasmtime.
Both the actual data image and a nonzero sentinel image passed. See the
[initialization probe report](../experiments/008-initialization-probe.md).
This explicitly isolated one function; it is not full-module compilation,
Linux entry or kernel console output. Even with JIT compiled out, retained
floating-point semantics remain required.


The [complete-module compilation report](../experiments/008-full-module.md)
records all 4,864 defined functions and 17 imports retained in a 182,173,703-byte
checkpoint, with zero trainable parameters. Its frozen execution circuits,
program/function tables and initial data restore without source Wasm or a semantic
builder. The full-module reference has independently verified 1,436,463 guest
transitions through the first console fragment. Neural execution matched that
boundary. The [host ABI report](../experiments/008-host-abi.md) records all 17
imports and the independently repeated deterministic trace. Fourteen neural host
integration tests verify typed requests, raw memory input, source-free suspended
restore and atomic invalid-input handling. Separate integer expert integration
adds exact per-instruction state comparisons and saved-weight restoration.

The compact v3 model also ran on the laptop GPU. CPU and CUDA both matched the
entire initialized memory image and executed 100 entry transitions. Early warmed
throughput was approximately 14 CPU and 40 GPU transitions/second. The fused
CPU runner subsequently reached first console output. See the
[task continuation tests](../experiments/008-task-continuations.md) for the
multi-context snapshot checks.

The explicit accumulator gate also passed: `4294967296`, then `+7` gives
`4294967303`, followed by saved model/session restoration and `+3` gives
`4294967306`. An independent Wasmtime instance produced the same sequence.
The persisted-global regression includes this case and values above `2**53`.


## Earlier GPU checkpoint

The bounded GPU replay
report and its raw session snapshot are saved under
`artifacts/unkernel/host-replay/neural-cuda-16000{,-session.pt}` (report suffix
`.json`).

Completed supporting work includes all 17 minimal host imports, genuine task
continuations and model-bound I/O/workspace snapshots. Their focused integration
suite passed 63 tests. Optional device transport passed exact CPU/GPU host-call
and raw-state comparisons. Grouped memory scheduling passed 14 component/export
tests; outer arithmetic gates passed 15 targeted tests. A later regression
run passed 1,349 tests before the additional execution optimizations and audits.

The full-graph GPU compilation experiment was stopped after 701.73 seconds of
compilation and roughly 2,167 observed CUDA cache kernels, before a compiled
transition completed. Deliberately segmented tensor compilation verified all
initializer states and bounded entry exactly, with a measured 57.19 versus 43.18
transitions/second during potentially contended execution. Dynamo's recompilation
limit caused some continuation work to run the unchanged eager tensor graph;
that limitation prevents claiming the entire intended core remained compiled.
There was no host Wasm/opcode interpreter fallback.

The initial GPU replay reached **16,000 guest transitions plus two external response
transitions**, stopped normally at the configured budget. The first two real
imports, `args_sizes_get` and `args_get`, matched the independently recorded
signatures, arguments, full pre/post 16 MiB RAM hashes and mutable globals.
Source Wasm was not opened, and no oracle RAM image or reference computation was
used to execute the model. The raw state remains running at global PC 694710 with
three frames. This initial run produced no console bytes.
The run took 487.13 seconds including cold initialization; entry throughput was
about 44.8 transitions/second. This verifies the observed boundaries, not an
independent comparison of every intermediate transition.

### Pause checkpoint on 2026-12-13

The [resumed replay](../experiments/008-replay-resume.md) and a fresh
[live run](../experiments/008-live-driver.md) reached the same first 16 console
bytes at 1,436,463 neural transitions. The live run took 37.05 seconds on the
fused CPU backend. All 13 host calls and 28 RAM hashes matched the independent
trace through that boundary.

The live continuation used its full 8,000,000 additional steps in 151.29 seconds.
The saved workspace `artifacts/unkernel/driver/boot1.pt` loaded successfully at
9,436,463 cumulative transitions, 234 host calls, eight parked tasks and PC 27485.
The guest was running when the budget expired. All 1,925 console bytes matched
the conventional output prefix through `VFS: Finished mounting rootfs on nullfs`.
The sequence of all 234 import names matched the reference, including 24
task switches. Beyond the first write the comparison covers console bytes and
import names only for that initial run.

### Resumed neural boot

The [whole-state audit](../experiments/008-state-audit.md) matched the independent
IR executor at 306 points through 16,000 transitions, including every initial
state change through step 269 and both sides of each import. The saved GPU
state agreed at the final comparison.

Retracing the first 8,000,000-step continuation produced identical workspace
metadata and all 10,587,018 saved tensor elements. The offline verifier compares
the resulting chain of live traces with the [independently instrumented
kernel](../experiments/008-transition-counts.md). The first 730 host calls
matched through step 50,371,381, including 118 task switches, the exact 152
input bytes and all 1,462 observations of RAM and mutable globals. Linux
printed `Run /init as init process` at step 23,537,626.

The init script printed its marker at 194,142,255. The first shell prompt
matched the independent trace at 218,584,917 guest transitions, with all
1,034 host calls and 2,070 RAM and mutable-global observations checked.
The [runner notes](../experiments/008-fused-cpu.md) describe the conditional
execution and its numerical checks. Recompiling the pinned kernel with the
original per-expert schedule reproduced the entire 215,311,153-byte model
and its provenance sidecar byte for byte.

All 1,403 tests passed across 64 test files in 28 groups (seven concurrent
processes, one Torch thread each, 260.89 seconds elapsed). Ruff lint and
format checks passed. The offline wheel build included the C++17 tensor
kernel and both headers.

### Full-run acceptance on 2026-12-13

The [scripted workload](../experiments/008-linux-workspace.md) executed
`uname`, directory creation, file write and read, arithmetic, a child shell and
power-off from the saved model. The offline verifier reported
`shutdown_verified` at 284,026,934 transitions. All 1,544 host interactions,
244 switches, 3,090 RAM hashes and mutable-global sets, all 3,375 console
bytes and the final memory digest matched independent execution. The guest
exited with code zero. Driver time across the traced segments was 23.12 minutes.

An input-free boot reached a clean prompt in 11.23 minutes. A separate process
restored the saved shell, changed directory, assigned a variable and wrote
a random marker to a guest file. A third process recovered all three values.
The same query against the original prompt recovered none of them. The
[evidence](../../examples/unkernel/minimal/neural-evidence.json) preserves
the raw responses and the cost of each continuation.

These checks cover this pinned workload and sampled internal states. General
Wasm conformance, arbitrary Linux workloads and a learned language interface
remain separate questions. The next experiment is the
[small language model graft and training](../experiments/008-linux-workspace.md#what-remains-for-the-language-model).
