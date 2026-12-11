# Goal 005: Wasm linear memory, arrays and strings

- **Created:** 2026-12-11
- **Status:** Complete; all acceptance checks verified locally on 2026-12-11.
- **Prerequisite:** [Goal 004](004-wasm-functions-stdout.md), complete.

## Objective

Extend our real-Wasm-to-neural-weights pipeline with bounded linear memory so
guest programs can read and modify arrays, copy buffers, and print strings stored
in memory. Address calculation, bounds checks, loads and stores must execute
through the neural model. Keep the existing arithmetic, functions and stdout.

The completion target is a saved model that receives runtime arguments and input
bytes, operates on a complete Wasm memory page, returns a result, and emits stdout
while matching independent execution. Build this ourselves in CPU FP64 PyTorch.

## Initial compatibility contract

### Memory declaration and lifetime

- Support one defined, unshared wasm32 memory with minimum and maximum both one
  page: `(memory 1 1)`. It contains the full **65,536 bytes**.
- Preserve the existing profile for modules that declare no memory. Validate all
  memory references and reject unsupported memory declarations explicitly.
- Allow exporting memory for inspection and differential verification.
- Initialize the page to zero, then apply active data segments in declaration
  order. Support constant i32 offsets and both implicit/explicit memory-zero
  encodings; reject passive segments and unsupported initializer expressions.
- Overlapping data segments follow declaration order. An out-of-bounds active
  segment is an initialization failure, distinguished from malformed binary
  input and from an instruction-time memory trap.
- Fresh execution creates a fresh instance image. Memory persists through all
  guest calls and loop iterations in that execution. Cross-command workspace
  persistence is a later milestone; checkpoint reload must reproduce fresh state.

### Operations and exact behavior

Support:

```text
i32.load       i32.store
i32.load8_s    i32.load8_u    i32.store8
i32.load16_s   i32.load16_u   i32.store16
memory.size    memory.grow
```

- Use little-endian byte order, signed/unsigned load extension, and truncation
  to the low bits for narrow stores.
- Accept valid unaligned accesses; validate alignment annotations according to
  access width. Alignment annotations do not require addresses to be aligned.
- Interpret the base address as unsigned i32 and add the immediate offset without
  32-bit wrapping. Check the entire accessed range, including the final byte.
- A failing load/store traps. A trapped store must not partially modify memory;
  bytes and stdout produced by earlier completed instructions remain visible.
- `memory.size` returns one page. Under the declared fixed maximum,
  `memory.grow 0` returns one, and positive growth returns i32 `-1`, leaving the
  page unchanged. This goal does not implement successful positive growth.

These are a restricted profile of the standard [Wasm memory execution
semantics](https://webassembly.github.io/spec/core/exec/instructions.html#memory-instructions),
not a smaller byte array presented as a standard-sized Wasm memory.

## Neural architecture and host boundary

Keep mutable memory in recurrent tensors. The first implementation task is to
prototype and measure neural address selection and write gating over the full
page. Prefer a separate memory tensor/module over expanding every byte through
all existing scalar residual layers; choose the final representation using
correctness and local CPU measurements.

The model must compute effective addresses, select read values, construct writes,
check bounds and select trap behavior through its documented tensor circuitry.
Converting a neural address to a Python integer and indexing a host byte array
to perform the guest access does not satisfy this goal. No Wasmtime, reference
interpreter or hidden opcode dispatcher may supply guest results.

Host code may assemble initial inputs, transport tensor state, enforce an
instruction budget and decode final memory/output for inspection. Runtime buffer
data may be loaded into a documented range before execution, identically in all
verification paths. This initialization must not repair or replace live memory
between instructions.

Save the program weights and a frozen initializer representation of its static
data image in the checkpoint. Document initialization separately from mutable
memory. Loading must need neither source Wasm nor either compiler, and input
buffers must remain variable runtime data rather than recompilation parameters.

## Tasks and acceptance

### A. Specify and measure the memory component

- [x] Define tensor layout, addressing, byte lanes, fault ordering and state/reset
  behavior before treating execution results as evidence.
- [x] Implement a full-page neural read/write prototype and independent integer
  reference. Measure construction time, peak memory and step time locally.
- [x] Preserve the full-page semantic contract when choosing the architecture;
  smaller diagnostic cases alone do not complete the goal.

### B. Extend the real Wasm pipeline

- [x] Parse/validate memory declarations, exports, active data segments, memory
  immediates and all supported instructions.
- [x] Lower memory operations and initialization into the saved model's execution
  and initialization representations.
- [x] Implement neural loads, stores, range checks, size queries and fixed-maximum
  growth behavior, including deterministic traps.
- [x] Expose runtime input buffers and memory readout through documented Python
  APIs and reproducible CLI commands.

### C. Demonstrate useful guest programs

- [x] Sum an i32 array initialized from data segments and from runtime input bytes.
- [x] Modify array elements using runtime indices; later loads must observe writes.
- [x] Copy a buffer using a guest loop; test overlapping addresses against the
  exact loop's behavior rather than assuming `memcpy` or `memmove` semantics.
- [x] Load, modify and print a string through guest byte loads and the existing
  `env.putchar` import. Include binary bytes and a documented string boundary.
- [x] Use guest helper functions around memory accesses and test multiple runtime
  inputs with the same saved checkpoint.

### D. Verify and record evidence

- [x] Check address zero, end-of-page boundaries, all access widths, signed loads,
  truncation, unaligned accesses, repeated writes and overlapping byte lanes.
- [x] Test large offsets and address-addition overflow without accidental wrap,
  initialization failures, invalid alignment, missing memory, and trapped-store
  preservation. Verify `memory.size` and zero/positive growth requests.
- [x] Exercise at least 256 deterministic seeded access cases and at least 1,000
  executed guest memory operations across the end-to-end program suite, recording
  seeds and actual counts. These are finite checks, not exhaustive proofs.
- [x] Compare complete core state and **every memory byte** with our independent
  reference after each neural step; a digest alone is insufficient.
- [x] Compare final memory, return values, stdout and trap/initialization outcomes
  with Wasmtime running the original binaries.
- [x] Test source-free, compiler-free checkpoint loading and execution with the
  reference interpreter and Wasmtime disabled on the neural runtime path.
- [x] Report model/initializer sizes, state memory, process RSS, precision,
  construction time and throughput with clear instruction and batching units.
- [x] Keep all 277 existing tests passing and add targeted memory regressions.
- [x] Record reproducible commands, results, limitations and a completed experiment
  document before marking this goal complete.

## Out of scope

Multiple/imported/shared memories, memory64, successful positive growth,
bulk-memory instructions, atomics, globals, an allocator/libc, WASI, filesystem
or process support, general C/compiler-output compatibility, recursion, Linux
and pretrained-model integration remain later work. Existing resource limits may
only change when required and justified by this memory implementation.

## Evidence and status

The full-page memory component, Wasm integration, runtime input buffers and
checkpoint initialization are implemented and verified. The guest string example
loads and changes its data segment, then prints `Hello` through neural byte loads.
The array, mutation and forward-copy programs also match independent execution.

| Acceptance evidence | Observed result |
| --- | --- |
| Actual Wasm modules / runtime invocations | 8 / 290 |
| Seeded accesses | 256, seed 5005, plus explicit boundary cases |
| Successful guest loads/stores | 2,488, exceeding the 1,000-operation target |
| Complete instruction-state comparisons | 9,334; every core bit and all 65,536 memory bytes checked |
| State, memory or Wasmtime disagreements | 0 |
| Initialization checks | Four valid full-page images; three matching initialization failures |
| Saved models | Eight compiled/reloaded checkpoints, reused across runtime inputs |
| Source/compiler independence | Disabled-compilers/oracles test and separate-process source-deletion test passed |
| Reset and input buffers | Fresh image restored for each run; input overlays vary without recompilation |
| Memory representation | 4 MiB FP64 recurrent tensor representing the full 64 KiB guest page |
| Representative model | 702,844 stored coefficients including the frozen initializer; zero trainable |
| Representative checkpoint | Approximately 6.68 MiB |
| Observed full-model throughput | 169 lowered instructions/s, CPU FP64, one thread, batch one |
| Regression suite | All 436 tests passed in 33.71 seconds, including the previous 277 |
| Development checks | Ruff lint/format and Git whitespace checks passed |

The full comparison took 63.793 seconds, including reference execution and checks;
model calls accounted for 55.188 seconds. Peak process RSS was 398,327,808 bytes,
including PyTorch, Wasmtime and verification allocations. The component-only
prototype benchmark and full-model results are recorded separately.

Reproduce the acceptance experiment:

```bash
./scripts/uv run --locked neural-vm verify-memory \
  --artifacts artifacts/memory --report artifacts/memory-verification.json
./scripts/uv run --locked pytest -q
```

[Experiment 005](../experiments/005-wasm-linear-memory.md) documents the architecture,
state contract, host boundary, commands, measurements and limitations. Generated
checkpoints and JSON evidence remain under ignored `artifacts/`.
