# Goal 002: build and understand a weight-encoded CPU

- **Created:** 2026-12-11
- **Status:** Complete; all four checkpoints verified locally on 2026-12-11.
- **Long-term context:** [Initial idea](<../initial idea.md>)

## Objective

Build a small, purpose-built transformer whose weights encode the instruction semantics of a bounded WASM-like stack CPU. Supply programs and input data to the model, execute them through model inference, and verify state transitions and results against an independent conventional interpreter.

We will build the implementation ourselves to learn how arithmetic, attention-based state access, and execution control fit together. Percepta's research is background material; its compiler, transformer, interpreter, and optimized runtime are not project dependencies or code to copy.

The first checkpoint is an exhaustively verified 8-bit adder constructed from weights. It is an arithmetic component, not yet a transformer or a running CPU.

## Agreed constraints

- Use Python and PyTorch, initially on the CPU with explicit FP64 tensors.
- Construct weights analytically; no gradient training is required for this goal.
- Start with 8-bit values, a bounded operand stack, a small memory, and handwritten bytecode.
- Use standard attention initially and retain an inspectable Python execution path.
- Define all machine limits, encodings, arithmetic behavior, and error semantics before treating a test result as evidence of correctness.
- Keep the conventional reference interpreter separate from model execution.

The CPU is WASM-like because it is a stack machine. It does not initially implement the WebAssembly binary format, full instruction set, validation rules, or WASI.

## Checkpoint A: arithmetic encoded in weights

### Contract

For every pair of unsigned operands `a, b` in `0..255`, produce:

```text
sum_byte = (a + b) mod 256
carry_out = floor((a + b) / 256)
```

`sum_byte` is in `0..255`; `carry_out` is either `0` or `1`. Input and output bit ordering and tensor shapes must be documented. The carry output makes overflow explicit even if the later CPU discards it for modulo arithmetic.

### Work

- [x] Explain the bit representation and the arithmetic/logic construction.
- [x] Construct the network's parameters explicitly and keep them fixed during evaluation.
- [x] Implement inference using neural primitives such as affine transformations and activations.
- [x] Keep ordinary integer addition in the independent test oracle, not as the network's answer-producing path.
- [x] Exhaustively evaluate all **65,536 operand pairs**.
- [x] Report exact decoded-output agreement, numerical error or decision margins where relevant, parameter count, and evaluation time.

**Acceptance:** every operand pair has the correct byte and carry. Results are derived by the constructed circuit rather than a precomputed table of answers or an integer-addition shortcut.

## Checkpoint B: one instruction executed by a transformer

- [x] Specify the initial instruction subset and the machine-state representation.
- [x] Implement the independent reference state transition.
- [x] Construct a transformer that selects and executes an instruction from supplied program/state information.
- [x] Show the roles of attention, arithmetic, and conditional selection through an inspectable example.
- [x] Compare complete predicted state transitions with the reference, including boundaries and invalid operations.

The implemented machine uses 8-bit arithmetic, a 16-entry byte stack, 16 bytes of memory, and an 8-bit program counter. Its 12 executable opcodes cover constants, arithmetic, stack operations, memory loads/stores, zero comparison, branches, output, and halt. The exact encoding and fault rules are documented in the [CPU specification](../experiments/002-neural-cpu.md).

**Acceptance:** the transformer computes the documented next state for each supported instruction, and tests establish agreement within the declared finite state domain. Attention participates in the execution design; a feed-forward adder alone does not satisfy this checkpoint.

## Checkpoint C: repeated execution and a running CPU

- [x] Define how the evolving state is represented and accessed across execution steps.
- [x] Implement instruction fetch, stack access, latest memory-write retrieval, branching, and halting.
- [x] Run arithmetic, conditional, loop, and memory programs through model inference.
- [x] Include a program that computes `1 + 2 + ... + N`, stores the result, and outputs it under documented 8-bit overflow semantics.
- [x] Define deterministic behavior for stack errors, invalid addresses/instructions, and execution-budget exhaustion.
- [x] Record model dimensions, parameter count, tokens or inference steps per instruction, throughput, memory use, and precision.

**Acceptance:** complete multi-instruction runs agree with the reference in both output and machine state. Programs and inputs remain runtime data; program specialization into weights is a subsequent milestone.

## Checkpoint D: differential validation and longer execution

- [x] Pass targeted examples for arithmetic, branches, loops, stack behavior, and repeated or aliased memory writes.
- [x] Pass at least **100 generated, bounded programs** with varied inputs and recorded seeds.
- [x] Complete at least one run of **10,000 VM instructions** without divergence.
- [x] Compare execution traces and final state, not only visible output.
- [x] Report failure cases, supported limits, and memory/runtime scaling.
- [x] Provide one documented command that builds the weights, runs the checks, and reports the results.

The 10,000-instruction run remains the agreed later acceptance target for the CPU milestone. It is not a requirement for the first adder experiment or a claim that ordinary attention will make long traces inexpensive.

## What counts as computation inside the model

Host code may encode inputs, run tensor operations, maintain inference caches, apply a documented generic decoding rule, enforce an execution limit, and display results. It must not choose the guest branch, execute the guest arithmetic, resolve memory semantics, or provide the reference next state in place of the model's computation.

Weights encode the execution rules. Mutable stack, memory, program counter, and output state reside in runtime representations such as activations or token history. Their exact representation is part of the design and must be documented rather than hidden in host-side instruction dispatch.

## Out of scope

- Full WebAssembly compatibility or compiling C programs.
- A custom C++ inference engine or geometric attention cache.
- Training a model to imitate execution traces.
- Baking a particular application or kernel into weights.
- A Unix shell, Linux boot, or a filesystem workspace.
- Grafting the CPU into a pretrained language model.

These remain later stages toward a weight-based Linux VM that a small language model can invoke like a stateful Bash workspace.

## Evidence and status

The implementation is our own bounded recurrent transformer-style CPU. Cross-attention fetches the instruction and fixed affine/ReLU residual layers compute the complete next state. Raw neural state is fed back between instructions. Mutable memory occupies fixed recurrent slots; this is not an append-only token-history executor or a pretrained LLM.

| Acceptance evidence | Observed result |
| --- | --- |
| Standalone adder | All 65,536 operand pairs, including carry; zero raw-bit error |
| Separately compiled CPU arithmetic | Exhaustive `ADD` and `SUB` at PC 0 / stack depth 2: 131,072 operand pairs, zero complete-state mismatches |
| Instruction coverage | Every opcode and stack depth, all 256 fetch addresses, memory boundaries, faults, halting, and 512 seeded states |
| Summation | Seven inputs including 0 and 255; correct modulo-256 result stored and output |
| Generated programs | 100 structured bounded programs, seeds 0–99 |
| Long execution | 10,000 active instructions with arithmetic, memory writes, and branching |
| Total long-form differential checks | 24,974 instruction transitions with zero state-bit divergences |
| Regression suite | 96 tests passed; one informational PyTorch sparse-checkpoint validation warning |
| Model | 12,695 stored coefficients, 9,082 nonzero, no trainable parameters; 282-bit recurrent state |
| Observed throughput | Approximately 2,821 instructions/second, CPU FP64, one thread |
| Development checks | Ruff lint/format and Git whitespace checks passed |

Reproduce the main verification:

```bash
./scripts/uv run --locked neural-vm verify-cpu --report artifacts/cpu.json
./scripts/uv run --locked pytest -q
./scripts/uv run --locked neural-vm run-sum --n 10
```

An optional slower audit checks the CPU's separately compiled arithmetic against integer formulas without calling the reference interpreter:

```bash
./scripts/uv run --locked python scripts/verify_cpu_arithmetic.py
```

It passed all 65,536 operand pairs for each of `ADD` and `SUB` in approximately 60.57 seconds (FP64 CPU, one thread, batches of 128). It is deliberately separate from the fast regression suite.

The full derivations, architecture, machine contract, measurements, host/model boundary, and limitations are in [Experiment 001](../experiments/001-adder.md) and [Experiment 002](../experiments/002-neural-cpu.md). Generated JSON is saved under ignored `artifacts/`; the key observations are preserved in these documents.

The CPU tests are bounded empirical evidence, not an exhaustive proof over all machine states or programs. Runtime state and attention context have fixed size in this design; the recorded process RSS includes PyTorch and verification overhead, not just model memory. Program specialization, Unix/Linux, and pretrained-model integration remain outside this goal.

## References

- [Percepta: Can LLMs be computers?](https://www.percepta.ai/blog/can-llms-be-computers) — research inspiration.
- [Percepta: Constructing an LLM-computer](https://www.percepta.ai/blog/constructing-llm-computer) — background on analytic weight construction.
- [Original UNKERNEL-NANO demonstration](https://x.com/rblalock/status/2131368522387235267) — long-term motivation; not independently reproduced here.
- [Initial research discussion and broader roadmap](<../initial idea.md>)
