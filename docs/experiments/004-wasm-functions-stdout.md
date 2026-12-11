# Experiment 004: real Wasm arithmetic, functions and stdout

- **Date:** 2026-12-11
- **Goal:** [Goal 004](../goals/004-wasm-functions-stdout.md)
- **Status:** Complete; end-to-end differential verification and all regressions passed.

## Scope and compatibility

This experiment takes actual WebAssembly binaries, parses and validates a
restricted i32 profile, lowers it into our own bounded machine, and compiles that
machine's program into frozen neural weights. A saved model accepts only recurrent
state. The previous byte-CPU experiments remain available separately.

The supported instructions are `i32.const`, `i32.add`, `i32.sub`, `i32.mul`,
`i32.eqz`, `i32.eq`, `i32.ne`, `i32.lt_s`, `i32.lt_u`, `i32.and`, `i32.or`,
`i32.xor`, `local.get`, `local.set`, `local.tee`, `drop`, `nop`, `unreachable`,
`block`, `loop`, `if`, `else`, `end`, `br`, `br_if`, `return`, and direct `call`.
Functions take i32 parameters and return zero or one i32 value. Blocks and
conditionals may have no result or one i32 result; block parameters and indexed
block signatures are outside this profile.

The frontend accepts type, function import, function declaration, function export,
code, and custom sections. It checks lengths, order, indices, integer encodings,
UTF-8 names, operand-stack typing and control labels. Validation checks every
function, including unselected exports and statically unreachable instructions.
The compiler rejects unsupported features explicitly. Memory, globals, tables,
floating point, additional imports, start functions, recursion, indirect calls and
WASI are not supported.

This is a supported subset of real Wasm semantics, rather than a byte ISA with
similar opcode names. Our implementation follows the [WebAssembly instruction
semantics](https://webassembly.github.io/spec/core/syntax/instructions.html) and
[binary module format](https://webassembly.github.io/spec/core/binary/modules.html).
It does not claim complete WebAssembly conformance.

## Function calls and control flow

The compiler inlines direct nonrecursive calls. At a call site it transfers
arguments from the operand stack into the callee's local slots and initializes
declared locals to zero. Nested active functions receive disjoint local ranges;
sequential calls may reuse those ranges. The initialization instructions execute
on every dynamic call, including calls inside loops.

Static label resolution produces backend jumps. Runtime conditions and jump
decisions are still evaluated by the neural circuit. Branches and early returns
discard extra operands while preserving the target's result and all caller
operands. A reserved local slot is used when cleanup must preserve a return value.

Inlining avoids a runtime call-stack implementation at this stage. It also grows
the program when a helper has many call sites. Backend and frontend limits are
enforced during compilation; general recursion and dynamic calls require a later
design.

## Stdout contract

The only import is:

```text
env.putchar : (i32) -> ()
```

Calling it emits the low eight bits of the argument as a single byte. This is a
custom byte-output ABI, not libc `putchar` or WASI `fd_write`. It has no return
value. The neural machine computes the output event and byte; the host only
collects or writes that byte. Events emitted before a trap remain visible.

The `stdout.wasm` example computes the product of two runtime arguments, prints
`r=`, converts the product to two decimal digits in guest code using subtraction,
comparisons, loops and helper calls, emits a newline, and returns the product.
Its two-digit formatting helper is intended for products in `0..99`.

```bash
./scripts/uv run --locked neural-vm compile-wasm examples/wasm/stdout.wasm \
  --checkpoint artifacts/wasm/stdout.pt
./scripts/uv run --locked neural-vm run-wasm \
  --checkpoint artifacts/wasm/stdout.pt --args 6 7 --stdout
```

Expected terminal output:

```text
r=42
```

Omit `--stdout` to receive JSON containing the signed return value, unsigned return
bits, stdout byte list, a UTF-8 preview, execution status and timing. `--stdout`
writes exact bytes, including non-UTF-8 bytes; the JSON preview uses replacement
characters for invalid UTF-8. `--report PATH` saves the JSON report in either mode.
Parameters accept decimal or `0x` notation, signed i32 values or unsigned i32 bit
patterns. `--max-steps` bounds execution and reports `step_limit` separately from
a guest trap. Return code zero means successful completion; a trap, step limit
or invalid input produces a nonzero return code.

## Neural architecture and state

The backend has 22 opcode encodings: invalid, constant, ten binary operators,
zero test, three local operators, drop, two branches, byte output, halt and trap.
The program counter addresses up to 1,024 instruction columns. Each column in a
frozen attention value projection contains a 22-way opcode vector and 32 immediate
bits. Folded address attention has one head, ten address dimensions and scale 32.
The nearest wrong address has a logit lower by 64. Snap circuits turn the fetched
near-binary values into exact instruction bits.

The transition uses affine/ReLU circuits for operand selection, arithmetic,
locals, branching, output and faults. The i32 adder combines carry information in
a parallel-prefix network. Multiplication forms shifted partial products and
adds them in a balanced tree, retaining the low 32 bits. No integer arithmetic
shortcut, lookup table of answers or conventional Wasm engine runs in the model.

| State field | Bits / capacity |
| --- | --- |
| Program counter | 10 bits; 1,024 lowered instructions |
| Stack pointer | 5 bits; valid depth 0 through 16 |
| Operand stack | 16 words of 32 bits |
| Local slots | 32 words of 32 bits across inlined active functions |
| Halt flag | 1 bit |
| Error code | 3 bits |
| Stdout event | 8 value bits and 1 valid bit |
| Total recurrent state | 1,564 bits |

All arithmetic wraps modulo `2^32`; signed comparisons interpret the same bits
as two's-complement values. Popped stack slots are cleared. Fault priority is
invalid instruction, stack underflow, stack overflow, invalid local index, then
`unreachable`. Faults preserve persistent data while setting halt/error. Halted
states are absorbing except that transient stdout flags and values clear.

The frontend additionally limits binary size to 1 MiB, vectors to 1,024 items,
source instructions and expanded source nodes to 10,000 each, structured-control
nesting to 64, direct-call nesting to 64, and combined inlined control/call nesting
to 128. These limits are implementation
bounds, not requirements imposed by the Wasm specification.

## Saved model and host boundary

`compile-wasm` performs all parsing, validation, lowering and weight construction
before saving a checkpoint. The checkpoint contains frozen attention and residual
tensors, dimensions, and an entry signature. It contains no source Wasm or
separate bytecode array. `run-wasm` loads these tensors directly, initializes
arguments in local slots, and feeds raw tensor output back as the next input.

The runtime does not decode and re-encode state between instructions. It decodes
only output events and the final state. Loading does not invoke either compiler.
Tests disable compiler construction, the integer oracle and Wasmtime during
saved-model execution. Another test deletes the source module before executing
the checkpoint in a separate process.

Python and PyTorch remain necessary for inference. Mutable state resides in
activations, not in weights. The model is a purpose-built recurrent transformer-
style CPU, not a pretrained language model or a Linux environment.

## Fixtures and independent verification

Readable `.wat` sources and corresponding `.wasm` binaries live under
`examples/wasm/`. Rebuild the binaries with:

```bash
./scripts/uv run --locked python scripts/assemble_wasm_examples.py
```

[Wasmtime's Python bindings](https://bytecodealliance.github.io/wasmtime-py/) are
a development dependency used for WAT assembly and independent execution. They
are not a production frontend or neural runtime dependency.

| Fixture | Capability |
| --- | --- |
| `arithmetic` | Two runtime parameters, multiply/add/XOR and wrapping values |
| `functions` | Nested calls, parameters, locals, results and caller-stack preservation |
| `sum` | Function call, countdown loop and summation |
| `stdout` | Computed decimal output through nested functions and a loop |
| `branches` | Signed comparison, result-valued conditional and early return |
| `traps` | Stdout followed by an explicit trap or a normal return |
| `echo` | Void return and byte output, including truncation and non-UTF-8 bytes |

Run the complete experiment:

```bash
./scripts/uv run --locked neural-vm verify-wasm \
  --artifacts artifacts/wasm --report artifacts/wasm-verification.json
./scripts/uv run --locked pytest -q
```

The verifier compiles and reloads one model per fixture, then reuses that model
across its inputs. Every neural state bit is compared with our independent
integer backend. Returns, stdout bytes and trap outcomes are separately compared
with Wasmtime executing the original binary. Neither oracle feeds the next
neural state. Tests also cover malformed modules, unsupported features and
deliberate corruption of model behavior.

## Evidence

The recorded end-to-end run passed on 2026-12-11, using Python 3.14.4, PyTorch
2.15.0+cpu and Wasmtime 51.0.0. One saved/reloaded model per module was reused for
all of its runtime arguments. The full report is `artifacts/wasm-verification.json`.

| Check | Result |
| --- | --- |
| Actual binary modules | 7 |
| Invocations | 57; boundary cases and arithmetic seed 4004 |
| Complete neural state transitions compared | 1,334 |
| Maximum state-bit error | 0 |
| Wasmtime return/stdout/trap disagreements | 0 |
| Saved/reloaded models | 7 |
| Computed stdout demonstration | `6 * 7` returns 42 and emits `r=42\n` |
| Sampled neural binary arithmetic cases | 2,560 across ten operators, including wrapping/signed boundaries |
| Neural instruction-address coverage | All 1,024 addresses |
| Model-call time | 2.165 seconds |
| Observed throughput | 616 lowered instructions/second, CPU FP64, one thread, batch one |
| End-to-end verification time | 2.945 seconds |
| Peak process RSS | 339,333,120 bytes, including both runtimes and verification overhead |

| Module | Lowered instructions | Local slots | Compared transitions | Checkpoint bytes |
| --- | ---: | ---: | ---: | ---: |
| arithmetic | 8 | 2 | 224 | 2,310,004 |
| functions | 18 | 5 | 126 | 2,309,643 |
| sum | 19 | 3 | 578 | 2,302,293 |
| stdout | 44 | 6 | 309 | 2,307,152 |
| branches | 18 | 2 | 69 | 2,309,282 |
| traps | 9 | 1 | 13 | 2,303,015 |
| echo | 3 | 1 | 15 | 2,302,654 |

Each model stores **149,509 coefficients**, with zero trainable parameters. For
the stdout program, 88,354 coefficients are nonzero. Its residual width is 20,865,
with 70 feed-forward layers, and its checkpoint is approximately 2.20 MiB.
The logical dense coefficient count is 835,895,977, but those matrices are sparse:
that count is not allocated weight storage. Sparse tensors also store indices;
dense attention matrices store zeros as well as nonzeros.

Timing measures model calls only, excluding oracles, comparison, compilation,
serialization and output handling. These are lowered backend instructions, not
one-to-one Wasm instruction counts: inlining, local initialization and branch
cleanup change the count. The numbers are a local observation, not a sustained
performance guarantee, and are not directly comparable to Goal 003's batched
8-bit measurement.

Compiler-focused tests cover malformed binaries, unsupported imports/features,
typed control flow, branch-value cleanup, early returns, caller-stack preservation,
local initialization inside repeated calls, recursion and resource bounds.
Runtime tests confirm that disabling compilers and conventional engines does not
prevent saved-model execution, and that deleting the source module does not
prevent the separate-process CLI from printing the correct bytes.

The complete regression suite passed **277 tests in 24.33 seconds**. Ruff lint,
format and Git whitespace checks passed. PyTorch emitted 21 instances of its
informational sparse-tensor invariant-validation warning in checkpoint tests;
those validation checks remain enabled.

Boundary and seeded 32-bit tests are finite evidence, not exhaustive arithmetic
coverage or proof of conformance for every supported Wasm program.
