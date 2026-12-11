# Goal 002: build and understand a weight-encoded CPU

- **Created:** 2026-12-11
- **Status:** Planned; implementation follows [Goal 001](001-project-setup.md).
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

- [ ] Explain the bit representation and the arithmetic/logic construction.
- [ ] Construct the network's parameters explicitly and keep them fixed during evaluation.
- [ ] Implement inference using neural primitives such as affine transformations and activations.
- [ ] Keep ordinary integer addition in the independent test oracle, not as the network's answer-producing path.
- [ ] Exhaustively evaluate all **65,536 operand pairs**.
- [ ] Report exact decoded-output agreement, numerical error or decision margins where relevant, parameter count, and evaluation time.

**Acceptance:** every operand pair has the correct byte and carry. Results are derived by the constructed circuit rather than a precomputed table of answers or an integer-addition shortcut.

## Checkpoint B: one instruction executed by a transformer

- [ ] Specify the initial instruction subset and the machine-state representation.
- [ ] Implement the independent reference state transition.
- [ ] Construct a transformer that selects and executes an instruction from supplied program/state information.
- [ ] Show the roles of attention, arithmetic, and conditional selection through an inspectable example.
- [ ] Compare complete predicted state transitions with the reference, including boundaries and invalid operations.

The initial instruction subset should cover constants, arithmetic, stack/local access, memory loads and stores, comparisons, branches, output, and halt as needed by the first programs. Exact opcode names, operand encodings, stack depth, memory size, and program-counter width remain design decisions. A 16-entry stack and 16-byte memory are possible starting sizes, not fixed requirements.

**Acceptance:** the transformer computes the documented next state for each supported instruction, and tests establish agreement within the declared finite state domain. Attention participates in the execution design; a feed-forward adder alone does not satisfy this checkpoint.

## Checkpoint C: repeated execution and a running CPU

- [ ] Define how the evolving state is represented and accessed across execution steps.
- [ ] Implement instruction fetch, stack access, latest memory-write retrieval, branching, and halting.
- [ ] Run arithmetic, conditional, loop, and memory programs through model inference.
- [ ] Include a program that computes `1 + 2 + ... + N`, stores the result, and outputs it under documented 8-bit overflow semantics.
- [ ] Define deterministic behavior for stack errors, invalid addresses/instructions, and execution-budget exhaustion.
- [ ] Record model dimensions, parameter count, tokens or inference steps per instruction, throughput, memory use, and precision.

**Acceptance:** complete multi-instruction runs agree with the reference in both output and machine state. Programs and inputs remain runtime data; program specialization into weights is a subsequent milestone.

## Checkpoint D: differential validation and longer execution

- [ ] Pass targeted examples for arithmetic, branches, loops, stack behavior, and repeated or aliased memory writes.
- [ ] Pass at least **100 generated, bounded programs** with varied inputs and recorded seeds.
- [ ] Complete at least one run of **10,000 VM instructions** without divergence.
- [ ] Compare execution traces and final state, not only visible output.
- [ ] Report failure cases, supported limits, and memory/runtime scaling.
- [ ] Provide one documented command that builds the weights, runs the checks, and reports the results.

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

No CPU or arithmetic implementation is claimed by this goal document. Add checkpoint results, exact commands, model/encoding descriptions, and numerical findings as experiments are completed.

## References

- [Percepta: Can LLMs be computers?](https://www.percepta.ai/blog/can-llms-be-computers) — research inspiration.
- [Percepta: Constructing an LLM-computer](https://www.percepta.ai/blog/constructing-llm-computer) — background on analytic weight construction.
- [Original UNKERNEL-NANO demonstration](https://x.com/rblalock/status/2131368522387235267) — long-term motivation; not independently reproduced here.
- [Initial research discussion and broader roadmap](<../initial idea.md>)
