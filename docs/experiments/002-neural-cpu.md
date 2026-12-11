# Experiment 002: a bounded CPU constructed in transformer-style weights

- **Created:** 2026-12-11
- **Goal:** [Weight-encoded CPU, checkpoints B–D](../goals/002-weight-encoded-cpu.md)
- **Status:** Initial implementation verified on 2026-12-11; measured results and finite-domain limits are recorded below.

## What this experiment builds

The model is a custom **bounded recurrent transformer-style CPU**. One inference pass fetches an instruction through softmax cross-attention and computes the next complete machine state through fixed affine/ReLU residual layers. The raw output state becomes the next input state.

Its parameters are constructed analytically and remain fixed. Program instructions are input data; changing the program does not change model weights. There is no optimizer, training dataset, or pretrained language model in this experiment.

This establishes a deliberately small execution target. It is not a stock GPT architecture, a language model that understands shell commands, a complete WebAssembly implementation, or Linux. Its stack-machine design is WASM-like, but its bytecode and finite limits are our own.

## Machine contract

| Resource | Definition |
| --- | --- |
| Values | Unsigned 8-bit integers, `0..255` |
| Arithmetic | Addition and subtraction wrap modulo 256 |
| Program | 1–256 instructions; one instruction per address |
| Instruction | Opcode byte plus an operand byte; the operand is used by `PUSH`, `JMP`, and `JZ` |
| Program counter | 8 bits; ordinary increment wraps from 255 to 0 |
| Operand stack | 16 bytes, with a pointer in `0..16` |
| Memory | 16 byte-addressed cells, initialized to zero |
| Output | At most one byte event per instruction |
| Initial state | Zeroed PC, stack pointer, stack, memory, error, and output; not halted |
| Execution budget | Enforced by the host runner; exhaustion is distinct from a guest fault |

Unused program addresses embed as `INVALID`. Fetching beyond the supplied program therefore faults. An unrecognized opcode byte also embeds as `INVALID`. Invalid program lengths or non-byte operands are rejected by the input codec before execution.

Stack examples below put the top at the right. Every pop clears the vacated physical stack slot. This means tests can compare the entire state, including unused slots, instead of only the active stack prefix.

### Instructions

| Code | Instruction | Stack and machine effect |
| --- | --- | --- |
| 0 | `INVALID` | Halt with an invalid-opcode fault |
| 1 | `PUSH x` | `[...] -> [..., x]` |
| 2 | `ADD` | `[..., a, b] -> [..., (a + b) mod 256]` |
| 3 | `SUB` | `[..., a, b] -> [..., (a - b) mod 256]` |
| 4 | `EQZ` | Replace top with `1` when it is zero, otherwise `0` |
| 5 | `DUP` | Duplicate the top value |
| 6 | `DROP` | Pop the top value |
| 7 | `LOAD` | Replace top address with the byte stored at that address |
| 8 | `STORE` | `[..., address, value] -> [...]`; write `memory[address] = value` |
| 9 | `JMP target` | Set PC to the operand byte |
| 10 | `JZ target` | Pop a condition; jump when it is zero, otherwise increment PC |
| 11 | `OUT` | Pop a byte and emit one output event |
| 12 | `HALT` | Halt without advancing PC |

Every successful instruction other than a taken jump or `HALT` advances PC by one modulo 256. Address operands for `LOAD` and `STORE` come from the stack and must be in `0..15`.

### Faults and terminal behavior

| Error code | Meaning |
| --- | --- |
| 0 | No fault |
| 1 | Invalid or absent instruction |
| 2 | Stack underflow |
| 3 | Stack overflow |
| 4 | Invalid memory address |

Fault precedence is invalid opcode, underflow, overflow, then invalid address. A fault preserves PC, stack pointer, stack contents, and memory, while setting the error and halted flag. For example, `STORE` with only one stack value is an underflow even if that value exceeds the address range.

A halted machine preserves its persistent state on later steps. The output value and validity flag are transient: both clear on every step that does not execute `OUT`, including faults and steps of an already halted machine. A valid output of byte zero is distinguished from no output by the validity flag.

## Representation

All scalar values use least-significant-bit-first encoding. The recurrent state has shape `(batch, 282)` in FP64, with binary coordinates:

| Coordinates | Width | Content |
| --- | --- | --- |
| `0:8` | 8 | PC |
| `8:13` | 5 | Stack pointer |
| `13:141` | 128 | 16 stack bytes |
| `141:269` | 128 | 16 memory bytes |
| `269` | 1 | Halted flag |
| `270:273` | 3 | Error code |
| `273:281` | 8 | Output byte |
| `281` | 1 | Output-valid flag |

The input state must satisfy the machine contract: bytes in range, a stack pointer at most 16, valid error codes, and binary coordinates. This is a finite-domain construction; arbitrary real-valued state vectors are outside its specified behavior.

The program is a fixed `(256, 29)` matrix. Each token contains eight address bits, a 13-coordinate one-hot opcode, and eight immediate bits. All state items in a batch execute against the same program matrix.

## How one neural instruction step works

```mermaid
flowchart LR
    P[Program tokens] --> A[Softmax instruction attention]
    S[282-bit recurrent state] --> A
    A --> F[Fixed affine/ReLU residual layers]
    S --> F
    F --> N[Next machine state]
    N -->|raw tensor feedback| S
    N --> O[Output and diagnostic readout]
```

### 1. Attention fetches the instruction

A single cross-attention head projects PC bits and address bits from `{0, 1}` into `{-1, +1}`. For PC `p` and program address `a`, the dot product is:

```text
dot(query(p), key(a)) = 8 - 2 × HammingDistance(p, a)
score(p, a) = 32 × dot(query(p), key(a))
```

The matching address has score 256. Its nearest competitors differ by at least 64 score units. Standard softmax attention then reads the opcode and immediate values from all program tokens, heavily favoring the match. The model performs this selection; host code does not index the program by the guest PC during neural execution.

Softmax is not an exact hard lookup in real arithmetic. Before using fetched values as logic bits, the residual circuit applies the fixed plateau function:

```text
snap(x) = ReLU(2x - 0.5) - ReLU(2x - 1.5)
```

It returns zero for `x <= 0.25` and one for `x >= 0.75`. With exact binary address inputs, the 64-point score gap gives an off-target softmax mass bounded by `255 × exp(-64)`, comfortably inside these plateaus. This explains the choice of attention scale and restoration circuit; tests must still establish observed FP64 behavior.

### 2. Fixed gates compute the transition

The construction code describes Boolean and arithmetic wires, including these ReLU gates for binary inputs:

```text
NOT(x) = ReLU(1 - x)
AND(x, y) = ReLU(x + y - 1)
OR(x, y) = ReLU(x + y) - ReLU(x + y - 1)
```

Equality gates select the current stack depth and valid memory address. Weighted multiplexers retrieve the top two stack values and the addressed memory byte. Carry circuits compute additions and subtraction; gates compute jump decisions, stack-pointer changes, writes, output events, and fault precedence.

These are construction-time descriptions. The circuit compiler schedules wires by dependency depth and emits frozen incoming weights, biases, and outgoing weights for residual feed-forward layers:

```text
hidden = ReLU(W_in × residual + bias)
residual_next = residual + W_out × hidden
```

Each wire is written into a previously unused residual coordinate, leaving earlier wires available to subsequent layers. A final fixed linear projection extracts the 282 next-state coordinates. The wire graph is not consulted at inference time; inference evaluates sparse matrix products and activations.

### 3. Feed the raw state back

The runner supplies the model's raw next-state tensor as the input for the next instruction. It can decode a copy to display output or compare against the reference, but decoded integers do not supply the next transition.

Memory's latest contents live directly in the recurrent state. A neural `STORE` updates those slots, and a later neural `LOAD` selects from the updated state. This design does not retain an ever-growing execution history or use attention to search historical writes. The bounded state representation is an intentional first-step simplification.

## Model size

The following values were obtained from `NeuralCPU().statistics()` on 2026-12-11. Recheck them if the construction changes:

| Measure | Value |
| --- | --- |
| Attention heads | 1 |
| Query/key head dimension | 8 |
| Attention scale | 32 |
| Residual width | 2,450 |
| Residual feed-forward layers per instruction | 40 |
| Stored scalar coefficients | 12,695 |
| Nonzero scalar coefficients | 9,082 |
| Logical coefficients if all matrices were dense | 11,216,452 |
| Trainable coefficients | 0 |
| Numerical precision | FP64 |

Stored coefficients include dense zero entries and dense biases; sparse matrices store only their represented entries. These counts exclude sparse indices, tensor metadata, program tokens, recurrent state, and runtime working memory. They are not a measurement of peak process memory or serialized model-file size.

## Host/model boundary

Host code may assemble and validate bytecode, encode state, run attention/matrix operations, feed state tensors back, enforce an instruction limit, and display decoded results. The fixed opcode embedding is input syntax, not instruction execution.

Guest arithmetic, branches, stack updates, address selection, memory reads/writes, faults, and halting are computed by the model's attention and fixed weight matrices. The ordinary interpreter is an independent test oracle; it must not provide the next state to neural execution.

## Programs and verification

The summation program stores a countdown in memory cell 1 and an accumulator in cell 0. It adds `N, N-1, ... , 1`, stores the final byte, outputs it, and halts. Its specified result is `N × (N + 1) / 2 mod 256`. The scalar `N` is supplied in program tokens, with identical CPU weights across inputs.

Run the example and full verification with:

```bash
./scripts/uv run --locked neural-vm run-sum --n 10
./scripts/uv run --locked neural-vm verify-cpu --report artifacts/cpu.json
```

The full verification compares complete states after every instruction, not only outputs. The CLI runs the exhaustive adder check, summation inputs, 100 seeded bounded programs, and a 10,000-instruction run. Separate unit tests exercise targeted instruction/fault boundaries and the underlying components.

The long-run program increments memory cell 0 modulo 256 on a seven-instruction loop. It repeatedly executes stack operations, `LOAD`, `ADD`, `STORE`, and `JMP`; the host budget stops it. It is intentionally more informative than executing an unchanged jump instruction 10,000 times.

### Recorded run

The full command above completed successfully on 2026-12-11 and wrote `artifacts/cpu.json`. The report is a generated local artifact; this table preserves its principal findings in versioned documentation.

| Check or measurement | Observed result |
| --- | --- |
| Standalone adder | All 65,536 operand pairs correct, including carry; maximum bit error 0 |
| Separately compiled CPU `ADD`/`SUB` | All 65,536 operand pairs per opcode correct at PC 0 / stack depth 2; 131,072 complete-state checks with zero bit error |
| Regression suite | 96 tests passed, including instruction boundaries, raw recurrence, weight serialization, and projection ablation |
| Summation inputs | `N = 0, 1, 2, 10, 23, 127, 255`, all correct |
| Generated programs | 100 structured bounded programs, seeds `0..99`, all correct |
| Generated-program instruction steps | 7,777 |
| Long run | 10,000 active instruction steps without divergence; final memory cell 0 was 148 |
| Total CPU instruction steps compared | 24,974 |
| Raw state-bit divergences | 0 |
| CPU inference time | 8.852 seconds |
| CPU inference throughput | Approximately 2,821 VM instructions/second |
| Total verification time | 9.589 seconds |
| Process peak RSS | 298,799,104 bytes, approximately 285 MiB |
| Execution settings | CPU, FP64, one PyTorch thread |
| Runtime versions | Python 3.14.4; PyTorch 2.15.0+cpu |

These are measurements from one run, not throughput guarantees. Inference time covers model calls; total verification time also includes construction, encoding, reference comparisons, and the adder check. Peak RSS is the process high-water mark, including PyTorch, adder evaluation, and allocator caches. It is not model-only memory.

Live machine state remains 282 binary coordinates stored as FP64 values, and the program remains 256 fixed tokens. Inference performs the same bounded work per instruction and does not append a KV history. Longer execution increases total work, but does not inherently increase the live state or attention context. A caller that retains every decoded trace state will separately accumulate diagnostic memory. The reported RSS is one observation, not a memory-scaling benchmark.

The 65,536-pair adder result is exhaustive over its declared operand domain. The CPU results cover the recorded examples and bounded generated cases; they are not exhaustive over all possible CPU states or all possible programs.

The compiled CPU arithmetic audit is separate from the standalone adder because the CPU compiler constructs its own arithmetic layers. Reproduce the optional slow audit with:

```bash
./scripts/uv run --locked python scripts/verify_cpu_arithmetic.py
```

This compares every coordinate of the next state with independent integer formulas for all operand pairs at PC 0 and stack depth 2; it does not call `reference.step`. The saved script passed in approximately 60.57 seconds with batch size 128 and one CPU thread (ADD: 30.20 seconds; SUB: 30.36 seconds). Other state configurations are covered by targeted and seeded tests, not by this exhaustive operand sweep.

## Limits and next research questions

- Memory, stack, and address widths are fixed by the construction. Scaling them changes the model.
- One inference pass computes a full state transition; the model does not generate a byte-by-byte execution transcript.
- Recurrent state keeps live memory bounded, while retained diagnostic traces can still grow with execution length.
- Standard softmax attention scans 256 fixed program tokens per step; this experiment does not implement geometric lookup acceleration.
- FP64 is the precision tested here. Reduced precision, perturbed weights, or nonbinary states need separate evaluation.
- Passing a finite test suite does not establish a general theorem about arbitrary transformers or unbounded programs.
- Program specialization, a filesystem/shell, Linux execution, and integration into a pretrained LLM remain separate later milestones.

## Implementation map

- [Neural CPU](../../src/neural_vm/neural_cpu.py): attention and transition-weight construction.
- [Circuit compiler](../../src/neural_vm/circuit.py): fixed affine/ReLU residual layers.
- [Boundary encoding](../../src/neural_vm/encoding.py): program/state representations.
- [Reference interpreter](../../src/neural_vm/reference.py): independent integer semantics.
- [Example programs](../../src/neural_vm/programs.py): summation, seeded generators, and long-run loop.
