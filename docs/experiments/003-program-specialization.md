# Experiment 003: a program stored in neural weights

- **Date:** 2026-12-11
- **Goal:** [Program specialization](../goals/003-program-specialization.md)
- **Status:** Complete; all 256 byte inputs verified with zero state-bit divergences.

## The experiment

The original CPU accepts a state tensor and a program-token matrix. The specialized
CPU accepts only the state tensor. A compiler converts the fixed program into a
frozen attention value projection, then discards the instruction list. Arithmetic,
memory updates, branching and fault semantics use the existing residual network.

The same saved model computes `N * (N + 1) / 2 mod 256` for every byte input `N`.
It executes a summation loop; neither the formula nor a table of answers appears in
its inference path. The formula is an independent verification check.

This is partial evaluation of instruction fetch, not removal of unused instruction
semantics or a claim of weight compression. It uses no training and no external
implementation. The CPU remains a bounded recurrent transformer-style machine,
with softmax attention and affine/ReLU residual layers, not a pretrained LLM.

## Program and input contract

`input_sum_program()` constructs one 24-instruction program with no input argument.
The caller initializes `memory[1] = N`; the guest program clears `memory[0]`, then
repeatedly adds the countdown to the accumulator and decrements it until zero.
The program outputs the accumulator and halts with an empty stack.

| Field | Contract |
| --- | --- |
| Initial PC and stack pointer | Zero |
| Initial memory cell 1 | `N`, in `0..255` |
| Initial memory cell 0 | Cleared by the guest program |
| Final memory cell 0 | Sum modulo 256 |
| Final memory cell 1 | Zero |
| Output | Exactly one byte, equal to final memory cell 0 |
| Instruction count | `17 * N + 10`, including output and halt |
| State and limits | Same 282-bit state, 16-byte stack and 16-byte memory as Goal 002 |

The loop starts at instruction 3, branches to instruction 20 when the countdown is
zero, and halts at instruction 23. Nothing in the model changes between different
values of `N`. The earlier `sum_program(n)` example remains available but embeds
`N` in runtime bytecode; it is deliberately not the specialization input program.

## How the program becomes weights

Let `p` be the eight binary PC bits, and `a_j` the eight bits of address `j`.
The universal fetch scores each of the 256 addresses as:

```text
score[j] = 32 * dot(2*p - 1, 2*a_j - 1)
```

All address keys are fixed. Folding the query/key maps gives an affine layer:

```text
W_address[j] = 64 * (2*a_j - 1)
b_address[j] = -32 * sum(2*a_j - 1)
scores = linear(p, W_address, b_address)
attention = softmax(scores)
instruction = linear(attention, W_program)
```

`W_program` is a frozen `21 x 256` parameter matrix. Each column contains a
13-element opcode one-hot vector and eight immediate bits. Unoccupied addresses
encode `INVALID`. The compiler also maps unsupported opcode bytes to `INVALID`,
matching the universal encoder. These columns are neural output weights, not a
separate bytecode array selected by a Python lookup.

```mermaid
flowchart LR
    S[Recurrent state] --> A[PC affine scores]
    A --> P[Softmax over addresses]
    P --> W[Program-specific value weights]
    W --> T[Fixed residual transition network]
    S --> T
    T --> N[Next recurrent state]
    N --> S
```

The matching address has score 256, and the nearest mismatching address is lower
by 64. The existing transition network snaps fetched near-binary values to exact
bits before executing them. Folded scores agree exactly with the universal fetch.
Changing matrix orientation can cause tiny FP64 differences in unsnapped attention
tails; tests allow FP64 rounding there and require exact equality of every final
state bit. Raw recurrent state is never rounded, decoded or repaired between steps.

Program specialization adds stored weight coefficients because it moves the guest
program into a dense projection. It retains the full generic CPU transition network.
There is no assumed size or speed advantage over the original CPU.

## Standalone checkpoint and runtime

`compile_program(program)` returns a `SpecializedCPU` whose forward interface is
`model(state)`. `save_specialized()` writes a versioned tensor checkpoint containing
the three attention parameters, already compiled residual-layer tensors, the
readout, and generic dimension metadata. It contains no source instruction list,
input-specific answer, or separately supplied program-token matrix.

`load_specialized()` uses `torch.load(..., weights_only=True)` and reconstructs the
module directly from those saved tensors. It checks shapes, layouts, FP64 dtype
and finite values. Loading does not invoke the program compiler or circuit graph
builder. Generic Python model classes and PyTorch are still needed to run it; this
is a model checkpoint, not a standalone native executable.

The ordinary runner initializes one state, feeds raw tensor outputs back to the
model, checks halt/step limits, and reads output events. It does not interpret guest
instructions. Tests disable the reference interpreter, program construction and
circuit construction during loaded execution. Another test compiles and executes
in separate processes. A causality test changes a saved program weight and verifies
that the resulting computation changes.

## Reproduce

Compile once and supply different runtime inputs:

```bash
./scripts/uv run --locked neural-vm compile-sum --checkpoint artifacts/sum.pt
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 10
./scripts/uv run --locked neural-vm run-specialized --checkpoint artifacts/sum.pt --n 255
```

The expected outputs are 55 and 128 respectively. `run-specialized` initializes
memory using this summation convention; the Python runner can execute other
compiled programs with their own initial `State`.

Run the complete experiment and regressions:

```bash
./scripts/uv run --locked neural-vm verify-specialization \
  --checkpoint artifacts/sum.pt --report artifacts/specialization.json
./scripts/uv run --locked pytest -q
```

Verification compiles once, saves once, reloads once, and reuses that model for all
256 inputs. Both neural models feed back their own raw outputs. The independent
integer interpreter supplies comparison states only. Every state bit is checked
after every active instruction, including output and halt, before completed rows
are removed from a batch. All 256 cases require 557,440 transitions per model;
the longest case takes 4,345 instructions.

The verifier uses one CPU thread and batches of at most eight independent states.
Its throughput measures model calls only, excluding the oracle, comparisons and
checkpoint I/O. It runs the universal model first and specialized model second
within each iteration. This measures batched throughput, not the latency of a
single workspace, and is not directly comparable to Goal 002's single-state run.
Peak process RSS includes both models, PyTorch and verification overhead.

## Evidence and limits

The complete verification passed on 2026-12-11 using Python 3.14.4 and PyTorch
2.15.0+cpu, on the same laptop environment as Goal 002, with explicit CPU FP64.

| Measurement | Specialized model | Universal model |
| --- | ---: | ---: |
| Full-state transitions checked | 557,440 | 557,440 |
| Maximum state-bit error | 0 | 0 |
| Logical dense coefficient count | 11,221,027 | 11,216,452 |
| Stored coefficient count | 17,270 | 12,695 |
| Nonzero coefficient count | 11,536 | 9,082 |
| Trainable coefficients | 0 | 0 |
| Runtime program tokens | 0 | 256 |
| Model-call time | 60.576 s | 62.321 s |
| Observed batched throughput | 9,202 instructions/s | 8,945 instructions/s |

Sparse matrices store their nonzero values and indices; logical dense counts do
not describe the allocated weight footprint. Dense parameters also store zeros.
The specialized program projection contains 5,376 coefficients. Both models retain
a residual width of 2,450, 40 feed-forward layers, and a 282-bit recurrent state.

The saved checkpoint was **308,377 bytes**, about **301 KiB**, including all
transition tensors. Construction took 0.0087 seconds, saving 0.0032 seconds, and
loading 0.0078 seconds. Total verification took 136.323 seconds. Peak process RSS
was 302,616,576 bytes; this includes both models, PyTorch and verifier allocations.
The modest timing difference between models is one interleaved observation and
does not establish a repeatable speedup.

The recorded checkpoint SHA-256 was
`9b7d5efb3f02fc1486b8936ceb9da95d0edb1f0a6dd9d8dbe463284295284afd`.
This identifies the local artifact; serializer metadata can vary on regeneration.
The checkpoint and detailed JSON report remain under ignored `artifacts/` as
`sum.pt` and `specialization.json`.

All **128 regression tests** passed in 9.46 seconds. Ruff lint/format and Git
whitespace checks passed. PyTorch emitted ten instances of its informational
sparse-tensor invariant-validation warning during checkpoint tests; validation
was left enabled.

Passing every byte input establishes this program's behavior over that input
domain. It is not an exhaustive proof over all machine states or possible programs.
The compiler also receives independent tests with other programs, invalid/padded
addresses, changed program weights, and checkpoint reloads. Full Wasm semantics,
Wasm binary loading, Linux, and LLM integration remain later work.
