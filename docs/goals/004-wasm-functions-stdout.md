# Goal 004: real Wasm arithmetic, functions and stdout

- **Created:** 2026-12-11
- **Status:** Complete; all acceptance checks verified locally on 2026-12-11.
- **Prerequisite:** [Goal 003](003-program-specialization.md), complete.

## Revised objective

Build our own pipeline from actual WebAssembly binaries to a saved neural model
that performs simple i32 arithmetic, calls functions and emits stdout bytes.
This expands the earlier pure-function proposal into a small usable execution
environment. Continue until all three capabilities work together and are verified.

## Initial compatibility contract

- Actual `.wasm` binary modules; our own bounded parser, validator and lowering.
- i32 constants, wrapping addition/subtraction/multiplication, equality and
  signed/unsigned less-than, bitwise operations, locals and operand-stack drop.
- Structured blocks, conditionals, loops, branches and early return.
- Direct nonrecursive functions with i32 parameters and zero or one i32 result.
  Compile-time inlining supplies function semantics; recursion and indirect calls
  are rejected. Local variables are reset on each dynamic call.
- One optional host import: `env.putchar : (i32) -> ()`. The neural machine emits
  the low eight bits as a stdout event; the host only collects/transports bytes.
- A documented bounded backend: 16 operand words, 32 local words after inlining,
  at most 1,024 lowered instructions, CPU FP64, analytically constructed weights.
- Unsupported module features are rejected explicitly, including linear memory,
  globals, tables, floating point, WASI and additional imports.

Wasm assembly and a conventional runtime may be development-only dependencies
for fixture generation and independent validation. They must not execute guest
instructions for the neural runtime or supply its next state. No Percepta code.

## Acceptance

- [x] Implement and test the i32 neural arithmetic/control/local-state backend.
- [x] Parse and validate supported real Wasm binaries and reject malformed or
  unsupported modules with clear diagnostics.
- [x] Lower parameters, returns, nested direct calls and structured control flow
  correctly, preserving caller values and local initialization.
- [x] Demonstrate arithmetic, conditionals, bounded loops, nested functions and
  computed stdout together from real `.wasm` fixtures.
- [x] Compare return values, stdout bytes and traps with an independent Wasm runtime.
- [x] Compare complete recurrent neural states against our own integer oracle.
- [x] Save and reload a model without source Wasm or invocation of either compiler;
  then run it with state/input data alone.
- [x] Provide compile/run/verify CLI commands and documented examples.
- [x] Record model dimensions, coefficients, artifact size, precision, execution
  counts, throughput, supported limits, tests and reproducible evidence.
- [x] Keep prior experiments and regression checks passing.

## Evidence

The saved stdout model computes `6 * 7`, converts the result to decimal in guest
functions, prints `r=42\n`, and returns 42. A separate-process test deletes the
source `.wasm` before execution. Another test disables compilers, the reference
interpreter and Wasmtime while the saved model runs successfully.

| Acceptance evidence | Observed result |
| --- | --- |
| Actual Wasm binaries | 7 modules, 57 invocations |
| Neural traces | 1,334 complete state transitions, zero state-bit differences |
| Independent runtime | Zero disagreements in returns, stdout bytes or traps against Wasmtime 51.0.0 |
| i32 arithmetic | 2,560 sampled binary-operation cases, including boundary values and carry/overflow cases |
| Saved models | One checkpoint per module, reused for all its runtime inputs |
| Model state / coefficients | 1,564 state bits; 149,509 stored coefficients; zero trainable |
| Stdout checkpoint | 2,307,152 bytes, approximately 2.20 MiB |
| Observed throughput | 616 lowered instructions/s, CPU FP64, one thread, batch one |
| Regression suite | 277 tests passed in 24.33 seconds |
| Development checks | Ruff lint/format and Git whitespace checks passed |

The suite includes 84 frontend tests, typed branch/return cleanup, repeated-call
local initialization, malformed/unsupported input rejection, resource bounds,
neural faults, checkpoint independence and deliberate corruption detection.
PyTorch's informational sparse invariant-validation warning remains enabled.

Reproduce the full experiment:

```bash
./scripts/uv run --locked neural-vm verify-wasm \
  --artifacts artifacts/wasm --report artifacts/wasm-verification.json
./scripts/uv run --locked pytest -q
```

The complete compatibility profile, architecture, examples, limits and measurements
are in [Experiment 004](../experiments/004-wasm-functions-stdout.md).

## Completion boundary

The target is `actual .wasm -> our compiler -> saved weights -> arithmetic,
function results and stdout`. General C/library compatibility, memory, full WASI,
recursion, Linux and LLM integration remain later milestones. This goal does not
require a particular public kernel or exhaustive testing of all 32-bit operands.
