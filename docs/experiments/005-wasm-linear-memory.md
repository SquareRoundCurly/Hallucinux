# Experiment 005: full-page neural Wasm memory

- **Date:** 2026-12-11
- **Goal:** [Goal 005](../goals/005-wasm-linear-memory.md)
- **Status:** Complete; full differential verification and all regressions passed.

## Supported memory contract

The Wasm profile now accepts one defined unshared wasm32 memory with limits
`(memory 1 1)`: all 65,536 bytes are accessible. Zero initialization and ordered
active data segments produce the instance image. Both implicit and explicit
memory-zero active encodings are supported, with constant i32 offsets. A memory
export is allowed for independent inspection.

Supported instructions are `i32.load`, `i32.load8_s`, `i32.load8_u`,
`i32.load16_s`, `i32.load16_u`, `i32.store`, `i32.store8`, `i32.store16`,
`memory.size` and `memory.grow`. Loads assemble bytes in little-endian order and
extend signed narrow values correctly. Narrow stores use only the low bits.
Unaligned accesses are valid; excessive alignment annotations fail validation.

The effective address is the unsigned i32 base plus the unsigned immediate offset.
It does not wrap at 32 bits. The entire access must fit in the page before any
byte can be changed. A trapping store leaves all memory unchanged; earlier
completed stores and stdout events remain observable.

`memory.size` returns one. `memory.grow 0` returns one; positive requests return
i32 `-1`, preserving memory under the fixed declared maximum. Larger, imported,
shared or multiple memories, missing maximum limits, memory64, passive data,
bulk-memory operations and atomics are rejected. The profile follows the
[Wasm memory semantics](https://webassembly.github.io/spec/core/exec/instructions.html#memory-instructions)
within these explicit bounds.

Initialization failures have a distinct `WasmInstantiationError` type. They occur
after module validation and before execution. CLI errors identify this phase as
`initialization`, while malformed/unsupported modules report `validation`.
An empty segment at address 65,536 is valid; an empty segment beyond it fails.

## State and neural computation

A memory model receives and returns `(core, memory)`:

| Tensor | Shape for one execution | Representation |
| --- | --- | --- |
| Core | `1 x 1564` | Existing PC, stack, locals, halt/error and output bits |
| Memory | `1 x 65536 x 8` | One byte per row, eight least-significant-first bits |

Both tensors use CPU FP64. The mutable page occupies **4 MiB** as bit tensors,
although it represents 64 KiB of guest bytes. Its size stays fixed during execution.
The existing operand/local/program limits remain 16 words, 32 words and 1,024
lowered instructions. The new core has 32 opcode encodings, including ten memory
operations, and a 64-bit fetched representation (opcode one-hot plus immediate).

The model's instruction attention still fetches program logic from frozen weights.
Memory access is a separate neural module:

1. A fixed affine/ReLU control circuit selects the base and value from the operand
   stack. It adds the instruction offset and byte-lane offsets in 34 bits, so
   neither i32 overflow nor a multi-byte access can wrap into valid memory.
2. The circuit checks every required lane and produces load/store enables and a
   bounds-fault bit. Halted or underflowing states cannot write memory.
3. Each eight-bit half-address is compared with all 256 possible byte values by
   a frozen affine/ReLU decoder. Combining the high and low results selects one
   of all 65,536 memory locations for each of four lanes.
4. Batched matrix products read the selected bytes. A fixed circuit assembles
   or sign-extends the result. Write gates clear and replace only selected byte
   lanes, and only after the whole-access bounds check succeeds.
5. The core transition applies stack changes, PC advancement or trap state.
   Both raw tensors feed directly into the next model call.

For address bits `x` and a decoder constant `a`, the equality unit computes:

```text
relu(dot(x, 2*a - 1) + 1 - popcount(a))
```

On binary inputs this is exactly one for a match and zero otherwise. The decoder
weights are shared between the high and low halves. The host never converts an
address tensor to an integer or selects a guest byte through a Python lookup.
The inference path has no opcode-dependent host dispatch.

Loads replace the top stack word. Stores pop address and value and clear both
vacated slots. `memory.size` pushes one; `memory.grow` replaces its operand with
its result. Fault priority is invalid opcode, stack underflow, stack overflow,
invalid local, explicit unreachable, then memory bounds. A fault preserves
persistent core data and memory while setting halt/error and clearing the
transient stdout event, consistent with the earlier backend convention.

## Initialization, checkpoints and runtime data

Compilation resolves data segments into a complete initial image and encodes it
as a frozen FP64 parameter tensor in the checkpoint. This is separate from live
memory. Loading restores all compiled matrices and the initializer without
source Wasm, graph construction, or a reference interpreter.

Each public `run_wasm` invocation creates a fresh instance image, applies optional
runtime input ranges once, and starts execution. Data persists through all guest
functions and loop iterations in that run. Reusing the model does not mutate its
initializer. Persistent memory across separate host invocations remains future
work. Older no-memory v1 checkpoints continue to load; new checkpoints use v2.

Host initialization and final memory decoding are boundary codecs. They do not
supply live guest read/write results. The checkpoint loader and normal runner do
not use Wasmtime; it remains a development-only assembler and independent oracle.

## Try the examples

Load a string from static data, change its first byte, and print it in a guest loop:

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/memory_string.wasm \
  --checkpoint artifacts/memory/string.pt
./scripts/uv run --locked neural-vm run-wasm \
  --checkpoint artifacts/memory/string.pt --args 0 72 --stdout
```

This prints `Hello` followed by a newline. The guest uses a NUL-terminated byte
loop; an absent terminator eventually encounters the page boundary and traps.
Binary bytes are transported unchanged through `env.putchar`.

Sum an initialized array:

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/memory_sum.wasm \
  --checkpoint artifacts/memory/sum.pt
./scripts/uv run --locked neural-vm run-wasm \
  --checkpoint artifacts/memory/sum.pt --args 16 4
```

The return value is 10. To use different data, pass `--memory-input OFFSET:PATH`
with a file of bytes, then supply the address/count as function arguments. The
flag is repeatable and later ranges overwrite earlier input ranges. Input ranges
must fit in the page. A zero-length range exactly at the end is valid.

`--memory-output PATH` writes all 65,536 final bytes, including memory preserved
after a guest trap. `--report PATH` saves the JSON execution report. The Python
API accepts `memory_inputs=[(offset, bytes), ...]` and `return_memory=True`; the
latter includes exact final bytes as `memory_hex`. The ordinary report includes
a memory hash for convenient identification, not as the correctness criterion.

| Fixture | Capability |
| --- | --- |
| `memory_access` | All load/store widths, signed extension and overlapping lanes |
| `memory_sum` | Array traversal through a helper function, static/runtime bytes |
| `memory_mutate` | Runtime indexing, read-modify-write and later observation |
| `memory_copy` | Forward byte loop, including source/destination overlap |
| `memory_string` | Static/runtime string, byte mutation, helper and stdout |
| `memory_bounds` | Valid store followed by a trapping load, or a trapped store |
| `memory_offsets` | Large offsets and address overflow without wrapping |
| `memory_size` | Fixed maximum, zero/positive growth and size query |

The copy example follows its forward loop's precise overlapping behavior; it
does not claim `memcpy` or `memmove` semantics. All fixtures have readable WAT and
actual binary counterparts. Rebuild them with `scripts/assemble_wasm_examples.py`.

## Verification and measurement

```bash
./scripts/uv run --locked neural-vm verify-memory \
  --artifacts artifacts/memory --report artifacts/memory-verification.json
./scripts/uv run --locked pytest -q
```

The full verifier uses 256 seeded address/value cases (seed 5005), boundary cases,
and the array/buffer/string examples. It compiles and reloads one model per module
and reuses it across runtime inputs. The neural initializer is compared with the
independent compiler image before execution, detecting corrupt saved data.

After **every** neural instruction, the verifier compares all core bits and all
65,536 bytes against the integer reference. Expected memory encodings may be
cached when immutable reference bytes are unchanged, but each full equality scan
still runs. Final memory, return values, stdout and traps are independently
compared with Wasmtime executing the original binaries. Separate initialization
cases compare valid full-page images and failure phase. Hashes in reports do not
replace these comparisons. Deliberate-corruption tests verify these checks fail.

The standalone prototype command is:

```bash
./scripts/uv run --locked python scripts/benchmark_wasm_memory.py
```

Its recorded 128 alternating full-width loads/stores at address 65,532 took
0.462 seconds, approximately **277 memory-component steps/s** on one CPU thread
in FP64. Construction took 0.012 seconds. The component has 16,087 stored
coefficients, 15,151 nonzero, with zero trainable parameters. Its control circuit
uses 44 layers and residual width 4,642. Process peak RSS was 331,636,736 bytes.
This is component-only timing, excluding the full CPU and Wasm program.

The full experiment passed on 2026-12-11 using Python 3.14.4, PyTorch 2.15.0+cpu
and Wasmtime 51.0.0. Detailed evidence is in `artifacts/memory-verification.json`.

| Check | Observed result |
| --- | --- |
| Actual Wasm modules / runtime invocations | 8 / 290 |
| Seeded access cases | 256, seed 5005, plus explicit boundaries |
| Complete instruction transitions | 9,334 |
| Guest load/store attempts | 2,494 |
| Successful guest loads/stores | 2,488; six bounds-trapping attempts |
| State, memory or independent-runtime disagreements | 0 |
| Memory compared per state | Every one of the 65,536 bytes, including initialization |
| Independent initialization checks | Four complete valid images and three matching failures |
| Full-model inference time | 55.188 seconds |
| Observed throughput | 169 lowered instructions/s, CPU FP64, one thread, batch one |
| End-to-end verification time | 63.793 seconds |
| Process peak RSS | 398,327,808 bytes, including both runtimes and verifier allocations |

| Fixture | Compared steps | Successful guest loads/stores |
| --- | ---: | ---: |
| memory_access | 7,598 | 2,358 |
| memory_sum | 218 | 10 |
| memory_mutate | 51 | 9 |
| memory_copy | 904 | 72 |
| memory_string | 480 | 32 |
| memory_bounds | 41 | 7 |
| memory_offsets | 9 | 0 |
| memory_size | 33 | 0 |

Size/growth queries are checked but are not counted as guest loads/stores. Each
module was compiled once, saved, reloaded once, and reused across its runtime
inputs. Full-model timing includes the memory circuitry on every instruction,
including ordinary arithmetic and control steps. It excludes conventional
oracles, state comparisons, compilation, checkpoint I/O and output transport.
These are lowered backend instruction rates, not native Wasm instruction rates.

The memory-string model stores **702,844 coefficients**, including **524,288
frozen initializer coefficients**. There are 106,136 nonzero coefficients and no
trainable parameters. Its core transition has residual width 21,578 and 70 layers,
in addition to the memory component. Its verifier checkpoint is **7,006,519 bytes**,
approximately **6.68 MiB**. The logical dense coefficient count is 922,426,903;
sparse storage avoids allocating those dense matrices. Initialization weights,
live recurrent memory and temporary inference tensors are separate allocations.

Saved-model runtime tests disable both compilers and conventional engines, use
different input buffers on one model, verify reset behavior, and delete source
Wasm before running the CLI in a separate process. Checkpoint shape validation
and nonbinary initializer rejection are covered. An actual older no-memory v1
checkpoint also reloaded and produced its original `r=42` output.

All results are finite empirical evidence within the documented profile; they
do not establish full WebAssembly conformance or exhaustive memory correctness.

The complete regression suite passed **436 tests in 33.71 seconds**. Ruff lint/format
and Git whitespace checks passed. PyTorch emitted 30 instances of its informational
sparse invariant-validation warning in checkpoint tests; validation remains enabled.
